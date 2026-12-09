#!/usr/bin/env python3
"""
LongPPL (ICLR 2025: "What is Wrong with Perplexity for Long-context Language Modeling?")
evaluator for llama-server. Zero external dependencies (Python 3 stdlib only).

How it works:
  1. Teacher-forced 1-token-at-a-time decode scoring (so decode-only sparse hooks like IMI/Quest/IVF
     are actually invoked on every scored token, rather than dense prefill).
  2. Run `score` on:
       - dense_long  : full prefix context (e.g. 64K or 128K) on Dense server
       - dense_short : truncated local prefix (e.g. W=1024) on Dense server
       - imi / quest / ivf : full prefix context on each sparse server
  3. Run `analyze` to compute:
       - Long-Short Difference: LSD(t) = NLL_short(t) - NLL_long(t)
       - Key tokens (Fang et al., ICLR 2025): LSD(t) > --lsd-thresh AND NLL_long(t) < --long-thresh
       - Standard PPL (all tokens) vs. LongPPL (key tokens only) + delta vs. Dense.

IMPORTANT:
  Start llama-server with LLAMA_LOGITS_TOPK=0 (full logits) when running LongPPL so exact logprobs
  are available for every ground-truth token (not truncated to top-64).

Examples:
  # 1. Score dense full-context (128K prefix + 1024 decode tokens)
  python3 eval/longppl.py score --url http://127.0.0.1:8080 --text /path/to/book.txt \
      --prefix 131072 --eval-tokens 1024 --variant dense_long \
      --out eval/results/longppl_dense_long_128k.jsonl

  # 2. Score dense short-context (last 1024 tokens only, same eval tokens)
  python3 eval/longppl.py score --url http://127.0.0.1:8080 --text /path/to/book.txt \
      --prefix 131072 --short-window 1024 --eval-tokens 1024 --variant dense_short \
      --out eval/results/longppl_dense_short_128k.jsonl

  # 3. Score IMI / Quest / IVF on the exact same tokens
  python3 eval/longppl.py score --url http://127.0.0.1:8080 --text /path/to/book.txt \
      --prefix 131072 --eval-tokens 1024 --variant imi-m1730 \
      --out eval/results/longppl_imi_128k.jsonl

  # 4. Compute LongPPL comparison table
  python3 eval/longppl.py analyze \
      --dense-long eval/results/longppl_dense_long_128k.jsonl \
      --dense-short eval/results/longppl_dense_short_128k.jsonl \
      --candidates eval/results/longppl_imi_128k.jsonl eval/results/longppl_quest_128k.jsonl eval/results/longppl_ivf_128k.jsonl
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.request


def http_post(url: str, payload: dict, timeout: int = 1800) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tokenize(base_url: str, text: str, max_tokens: int = 0) -> list:
    """Tokenize text in 128 KB chunks to avoid HTTP payload limits."""
    chunk_size = 131072
    tokens = []
    for pos in range(0, len(text), chunk_size):
        chunk = text[pos : pos + chunk_size]
        res = http_post(
            f"{base_url.rstrip('/')}/tokenize",
            {"content": chunk, "add_special": (pos == 0)},
            timeout=300,
        )
        tokens.extend(res["tokens"])
        if max_tokens > 0 and len(tokens) >= max_tokens:
            break
    return tokens


def score_step_logprob(base_url: str, prompt_tokens: list, target_token: int) -> tuple:
    """
    Advance KV cache by 1 token via /completion (cache_prompt=true) and extract the exact
    log-probability of `target_token`.
    Uses llama-server's /v1/completions echo+logprobs path (max_tokens=0) so the last token
    is evaluated in a single 1-token decode step while returning exact ground-truth logprob.
    """
    payload = {
        "prompt": prompt_tokens + [target_token],
        "max_tokens": 0,
        "echo": True,
        "logprobs": 1,
        "temperature": 0.0,
        "cache_prompt": True,
    }
    res = http_post(f"{base_url.rstrip('/')}/v1/completions", payload, timeout=1800)
    lp_obj = res["choices"][0].get("logprobs") or {}
    tok_lps = lp_obj.get("token_logprobs")
    if tok_lps and tok_lps[-1] is not None:
        return float(tok_lps[-1]), True
    # Fallback: check if server returned native completion_probabilities
    raise RuntimeError(
        "Server did not return token_logprobs[-1]. Ensure llama-server supports echo+logprobs "
        "and was started with LLAMA_LOGITS_TOPK=0."
    )


def cmd_score(args):
    with open(args.text, "r", encoding="utf-8", errors="ignore") as f:
        raw_text = f.read()

    print(f"[longppl] Tokenizing {args.text} ({len(raw_text):,} chars)...")
    needed = args.prefix + args.eval_tokens
    tokens = tokenize(args.url, raw_text, max_tokens=needed + 256)
    if len(tokens) < needed:
        raise SystemExit(f"Text has {len(tokens)} tokens, need at least {needed} (prefix + eval_tokens).")
    tokens = tokens[:needed]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # Determine prefix slice: full [0 : prefix] or truncated [prefix - short_window : prefix]
    if args.short_window > 0:
        start_idx = max(0, args.prefix - args.short_window)
    else:
        start_idx = 0

    base_prefix = tokens[start_idx : args.prefix]
    eval_slice = tokens[args.prefix : args.prefix + args.eval_tokens]

    print(
        f"[longppl] variant={args.variant} prefix_len={len(base_prefix)} "
        f"(global_pos={args.prefix}) eval_tokens={len(eval_slice)} out={args.out}"
    )

    # Warm prefill once so KV cache holds base_prefix before 1-token decode loop
    t_pref = time.time()
    http_post(
        f"{args.url.rstrip('/')}/v1/completions",
        {
            "prompt": base_prefix,
            "max_tokens": 0,
            "echo": False,
            "temperature": 0.0,
            "cache_prompt": True,
        },
        timeout=3600,
    )
    pref_s = time.time() - t_pref
    print(f"[longppl] Prefill done in {pref_s:.2f}s ({len(base_prefix)/max(pref_s, 1e-6):.1f} tok/s)")

    running_prefix = list(base_prefix)
    nlls = []
    t_dec0 = time.time()

    with open(args.out, "w", encoding="utf-8") as fout:
        for i, tgt in enumerate(eval_slice):
            # In short-window mode, keep sliding window capped at short_window
            if args.short_window > 0 and len(running_prefix) > args.short_window:
                running_prefix = running_prefix[-args.short_window :]

            lp, _ = score_step_logprob(args.url, running_prefix, tgt)
            nll = -lp
            nlls.append(nll)
            rec = {
                "variant": args.variant,
                "idx": i,
                "global_pos": args.prefix + i,
                "token_id": tgt,
                "logprob": round(lp, 6),
                "nll": round(nll, 6),
                "prefix_len": len(running_prefix),
            }
            fout.write(json.dumps(rec) + "\n")
            running_prefix.append(tgt)

            if (i + 1) % 64 == 0 or (i + 1) == len(eval_slice):
                fout.flush()
                dt = time.time() - t_dec0
                ppl_so_far = math.exp(sum(nlls) / len(nlls))
                print(
                    f"  [{i+1:4d}/{len(eval_slice)}] std_ppl={ppl_so_far:.4f}  "
                    f"speed={(i+1)/max(dt, 1e-6):.1f} tok/s"
                )

    std_ppl = math.exp(sum(nlls) / len(nlls))
    print(f"[longppl] Done: variant={args.variant} std_ppl={std_ppl:.4f} ({len(nlls)} tokens)")


def load_nlls(path: str) -> tuple:
    variant = os.path.basename(path)
    nlls = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            variant = r.get("variant", variant)
            nlls[r["idx"]] = r["nll"]
    return variant, nlls


def cmd_analyze(args):
    _, long_nll = load_nlls(args.dense_long)
    _, short_nll = load_nlls(args.dense_short)
    common_idxs = sorted(set(long_nll.keys()) & set(short_nll.keys()))
    if not common_idxs:
        raise SystemExit("No overlapping token indices between --dense-long and --dense-short.")

    # Fang et al. (ICLR 2025): key tokens have high Long-Short Difference (LSD > lsd_thresh)
    # and are actually predictable given long context (NLL_long < long_thresh).
    key_idxs = [
        i
        for i in common_idxs
        if (short_nll[i] - long_nll[i]) > args.lsd_thresh and long_nll[i] < args.long_thresh
    ]
    print(
        f"[longppl] Total tokens: {len(common_idxs)} | Key tokens (LSD>{args.lsd_thresh}, "
        f"NLL_long<{args.long_thresh}): {len(key_idxs)} ({100.0*len(key_idxs)/len(common_idxs):.1f}%)\n"
    )
    if not key_idxs:
        raise SystemExit("0 key tokens selected. Lower --lsd-thresh or check your input files.")

    files = [args.dense_long, args.dense_short] + (args.candidates or [])
    base_std = math.exp(sum(long_nll[i] for i in common_idxs) / len(common_idxs))
    base_long = math.exp(sum(long_nll[i] for i in key_idxs) / len(key_idxs))

    print(
        f"{'Variant':>18s} | {'Std PPL':>9s} | {'vs Dense':>9s} | "
        f"{'LongPPL':>9s} | {'vs Dense':>9s} | {'Key dNLL':>9s}"
    )
    print("-" * 78)
    for path in files:
        variant, nlls = load_nlls(path)
        idxs_all = [i for i in common_idxs if i in nlls]
        idxs_key = [i for i in key_idxs if i in nlls]
        std_ppl = math.exp(sum(nlls[i] for i in idxs_all) / len(idxs_all))
        long_ppl = math.exp(sum(nlls[i] for i in idxs_key) / len(idxs_key))
        std_pct = 100.0 * (std_ppl - base_std) / base_std
        long_pct = 100.0 * (long_ppl - base_long) / base_long
        key_dnll = sum(nlls[i] - long_nll[i] for i in idxs_key) / len(idxs_key)
        print(
            f"{variant:>18s} | {std_ppl:9.4f} | {std_pct:+8.2f}% | "
            f"{long_ppl:9.4f} | {long_pct:+8.2f}% | {key_dnll:+9.4f}"
        )


def main():
    ap = argparse.ArgumentParser(description="LongPPL (ICLR 2025) evaluator for llama-server")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("score", help="Run teacher-forced 1-token decode scoring")
    sp.add_argument("--url", default="http://127.0.0.1:8080")
    sp.add_argument("--text", required=True, help="Path to long UTF-8 text document")
    sp.add_argument("--prefix", type=int, default=131072, help="Prefix length before scored region")
    sp.add_argument("--short-window", type=int, default=0, help="If >0, truncate prefix to last W tokens (for dense_short)")
    sp.add_argument("--eval-tokens", type=int, default=1024, help="Number of tokens to score one-by-one")
    sp.add_argument("--variant", required=True, help="Label (e.g. dense_long, dense_short, imi-m1730)")
    sp.add_argument("--out", required=True, help="Output JSONL path")

    an = sub.add_parser("analyze", help="Compute LongPPL from scored JSONL files")
    an.add_argument("--dense-long", required=True)
    an.add_argument("--dense-short", required=True)
    an.add_argument("--candidates", nargs="*", default=[])
    an.add_argument("--lsd-thresh", type=float, default=2.0, help="LSD threshold in nats (default 2.0)")
    an.add_argument("--long-thresh", type=float, default=2.0, help="Max NLL_long in nats (default 2.0)")

    args = ap.parse_args()
    if args.cmd == "score":
        cmd_score(args)
    else:
        cmd_analyze(args)


if __name__ == "__main__":
    main()
