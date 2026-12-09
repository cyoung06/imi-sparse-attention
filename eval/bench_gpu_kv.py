#!/usr/bin/env python3
"""
GPU-resident KV decode benchmark for llama-server.
Explicitly separates Prefill vs. Decode timings and reports workload ratios
(prompt_len, gen_len, batch_size) for Dense / IMI / Quest / IVF comparisons.

Zero external dependencies (Python 3 stdlib only).

Example:
  python3 eval/bench_gpu_kv.py --url http://127.0.0.1:8080 --variant imi-m1730 \
      --ctx 131072 --gen 512 --batch 4 --out eval/results/bench_gpu_kv.jsonl

  python3 eval/bench_gpu_kv.py --summarize eval/results/bench_gpu_kv.jsonl
"""

import argparse
import json
import os
import random
import statistics as st
import threading
import time
import urllib.request

SENTENCES = [
    "In distributed systems, consensus requires careful handling of partial failures and network partitions.",
    "Compilers translate high-level abstractions into machine instructions while preserving program semantics.",
    "Modern memory hierarchies rely on spatial and temporal locality to hide DRAM access latency.",
    "Statistical models generalize best when their inductive bias aligns with the underlying data distribution.",
    "Ocean currents redistribute thermal energy from equatorial regions toward higher latitudes over centuries.",
    "Numerical solvers balance step size against truncation error when integrating stiff differential equations.",
    "Astronomical interferometry combines signals from separated telescopes to improve angular resolution.",
    "Urban transit networks optimize transfer timing, headway stability, and station throughput.",
]


def http_post(url: str, payload: dict, timeout: int = 3600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def calibrate_tok_per_sent(base_url: str) -> float:
    try:
        res = http_post(f"{base_url.rstrip('/')}/tokenize", {"content": " ".join(SENTENCES)}, timeout=60)
        return max(1.0, len(res["tokens"]) / len(SENTENCES))
    except Exception:
        return 18.0


def make_prompt(seq_id: int, target_ctx: int, tok_per_sent: float) -> str:
    rng = random.Random(10007 + seq_id * 7919)
    n_sents = max(16, int((target_ctx - 128) / tok_per_sent))
    # Unique prefix per sequence so llama-server's prompt cache does NOT merge sequences
    body = " ".join(SENTENCES[rng.randrange(len(SENTENCES))] for _ in range(n_sents))
    return (
        f"[Session {seq_id} — unique context]\n{body}\n\n"
        f"Write a detailed, continuous technical essay summarizing the themes above without stopping early."
    )


def run_one_stream(base_url: str, model: str, prompt: str, gen_tokens: int, out_list: list, idx: int):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": gen_tokens,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    t_first = None
    timings = {}
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ch = json.loads(line[5:])
            if "timings" in ch and ch["timings"]:
                timings = ch["timings"]
            for c in ch.get("choices", []):
                delta = c.get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and t_first is None:
                    t_first = time.time()
                n_chunks += 1
    t1 = time.time()
    t_first = t_first or t1
    prompt_n = timings.get("prompt_n", 0)
    pred_n = timings.get("predicted_n", n_chunks)
    pref_ms = timings.get("prompt_ms", (t_first - t0) * 1000.0)
    dec_ms = timings.get("predicted_ms", max(1e-3, (t1 - t_first) * 1000.0))
    out_list[idx] = {
        "prompt_n": prompt_n,
        "pred_n": pred_n,
        "ttft_s": t_first - t0,
        "dec_s": max(1e-6, t1 - t_first),
        "e2e_s": t1 - t0,
        "srv_pref_ms": pref_ms,
        "srv_dec_ms": dec_ms,
        "t_first": t_first,
        "t_end": t1,
    }


def summarize(path: str):
    print(
        f"{'Variant':>14s} | {'Ctx':>7s} | {'B':>2s} | {'Gen':>5s} | "
        f"{'Pref tok/s':>10s} | {'Dec tok/s':>10s} | {'Dec/seq':>8s} | "
        f"{'Pref s':>7s} | {'Dec s':>7s} | {'Dec %':>6s}"
    )
    print("-" * 104)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            print(
                f"{r['variant']:>14s} | {r['ctx']:7d} | {r['batch']:2d} | {r['gen']:5d} | "
                f"{r['agg_pref_tok_s']:10.1f} | {r['agg_dec_tok_s']:10.1f} | {r['per_seq_dec_tok_s']:8.2f} | "
                f"{r['pref_s']:7.2f} | {r['dec_s']:7.2f} | {r['decode_time_pct']:5.1f}%"
            )


def main():
    ap = argparse.ArgumentParser(description="GPU-resident KV prefill/decode benchmark for llama-server")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--variant", default="imi")
    ap.add_argument("--ctx", type=int, default=131072, help="Prompt length per sequence")
    ap.add_argument("--gen", type=int, default=512, help="Generated tokens per sequence")
    ap.add_argument("--batch", type=int, default=1, help="Concurrent sequences")
    ap.add_argument("--out", default="eval/results/bench_gpu_kv.jsonl")
    ap.add_argument("--summarize", default="", help="Print formatted summary table for an existing JSONL")
    args = ap.parse_args()

    if args.summarize:
        summarize(args.summarize)
        return

    tok_per_sent = calibrate_tok_per_sent(args.url)
    prompts = [make_prompt(i, args.ctx, tok_per_sent) for i in range(args.batch)]
    results = [None] * args.batch

    t_wall0 = time.time()
    threads = [
        threading.Thread(
            target=run_one_stream,
            args=(args.url, args.model, prompts[i], args.gen, results, i),
        )
        for i in range(args.batch)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    t_wall1 = time.time()

    total_prompt = sum(r["prompt_n"] for r in results)
    total_gen = sum(r["pred_n"] for r in results)
    # Wall-clock prefill phase ends when all sequences emit their first token; decode runs until last finishes
    t_all_pref_done = max(r["t_first"] for r in results)
    pref_s = max(1e-6, t_all_pref_done - t_wall0)
    dec_s = max(1e-6, t_wall1 - t_all_pref_done)
    e2e_s = max(1e-6, t_wall1 - t_wall0)

    agg_pref = total_prompt / pref_s
    # Pure overlapped decode throughput (all sequences decoding)
    agg_dec = total_gen / max(1e-6, st.median(r["dec_s"] for r in results))
    per_seq_dec = agg_dec / args.batch
    dec_pct = 100.0 * dec_s / e2e_s

    rec = {
        "variant": args.variant,
        "ctx": args.ctx,
        "batch": args.batch,
        "gen": args.gen,
        "total_prompt_tokens": total_prompt,
        "total_gen_tokens": total_gen,
        "agg_pref_tok_s": round(agg_pref, 2),
        "agg_dec_tok_s": round(agg_dec, 2),
        "per_seq_dec_tok_s": round(per_seq_dec, 2),
        "pref_s": round(pref_s, 3),
        "dec_s": round(dec_s, 3),
        "e2e_s": round(e2e_s, 3),
        "decode_time_pct": round(dec_pct, 1),
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")

    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
