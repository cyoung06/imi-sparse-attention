#!/usr/bin/env python3
"""
Non-saturated Accuracy-Efficiency Pareto Frontier benchmark for sparse decode attention.
Evaluates OFFICIAL RMT-team/babilong (QA2, QA3, QA5 at 64K/128K/256K) and custom JSONL
(NoLiMa / HELMET) across a full sparsity sweep (Dense + 4 budgets each for IMI, Quest, IVF).

Uses single-prefill `cache_prompt: true` + runtime `--mode-file /tmp/sparse_mode` so all
13 (method, budget) configs share ONE prefill per prompt (~13x faster!).

Zero external dependencies (Python 3 stdlib only).

Mode file format (read by imi-decode.cu when LLAMA_SPARSE_MODE_FILE=/tmp/sparse_mode):
  dense
  imi:1730   | imi:870  | imi:435  | imi:200
  quest:512  | quest:256| quest:128| quest:64
  ivf:4000   | ivf:2000 | ivf:1000 | ivf:500

Examples:
  # Run 13-point Pareto sweep on official BABILong QA2 + QA3 @ 64K (20 samples each)
  python3 eval/pareto_bench.py --url http://127.0.0.1:8090 --mode-file /tmp/sparse_mode \
      --dataset babilong --tasks qa2 qa3 --ctx-tag 64k --samples 20 \
      --out eval/results/pareto_babilong_64k.jsonl

  # Print Pareto summary table
  python3 eval/pareto_bench.py --pareto eval/results/pareto_babilong_64k.jsonl
"""

import argparse
import json
import os
import re
import statistics as st
import time
import urllib.request
from collections import defaultdict

DEFAULT_CONFIGS = [
    "dense",
    "imi:1730", "imi:870", "imi:435", "imi:200",
    "quest:512", "quest:256", "quest:128", "quest:64",
    "ivf:4000", "ivf:2000", "ivf:1000", "ivf:500",
]

BABILONG_BASE = "https://huggingface.co/datasets/RMT-team/babilong/resolve/main/data"


def http_post(url: str, payload: dict, timeout: int = 3600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_babilong(task: str, ctx_tag: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    local = os.path.join(cache_dir, f"babilong_{task}_{ctx_tag}.json")
    if os.path.exists(local) and os.path.getsize(local) > 1000:
        return local
    url = f"{BABILONG_BASE}/{task}/{ctx_tag}.json"
    print(f"[pareto] Downloading official BABILong {task}/{ctx_tag}.json ...")
    urllib.request.urlretrieve(url, local)
    print(f"[pareto] Saved {local} ({os.path.getsize(local)/1e6:.2f} MB)")
    return local


def format_babilong_prompt(ctx_text: str, q: str) -> str:
    return (
        "I will give you context with the facts about positions of different persons and objects hidden in some random text and a question. "
        "You need to answer the question based only on the information from the facts. "
        "If a person got an item in the first location and moved to the second location, the item is also in the second location. "
        "First list the relevant facts briefly, then end with: Final Answer: <answer>.\n\n"
        f"<context>\n{ctx_text}\n</context>\n\n"
        f"Question: {q}\nAnswer:"
    )


def load_babilong_samples(task: str, ctx_tag: str, n_samples: int, cache_dir: str) -> list:
    path = download_babilong(task, ctx_tag, cache_dir)
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # RMT-team/babilong JSON format: {"input": [...], "question": [...], "target": [...]} or list of dicts
    samples = []
    if isinstance(raw, dict) and "input" in raw:
        n = min(n_samples, len(raw["input"]))
        for i in range(n):
            prompt = format_babilong_prompt(raw["input"][i], raw["question"][i])
            samples.append({"task": f"babilong_{task}", "sample_idx": i, "prompt": prompt, "target": str(raw["target"][i]), "max_tokens": 160})
    elif isinstance(raw, list):
        for i, item in enumerate(raw[:n_samples]):
            ctx_text = item.get("input", item.get("context", ""))
            q = item.get("question", "")
            tgt = item.get("target", item.get("answer", ""))
            prompt = format_babilong_prompt(ctx_text, q)
            samples.append({"task": f"babilong_{task}", "sample_idx": i, "prompt": prompt, "target": str(tgt), "max_tokens": 160})
    else:
        raise ValueError(f"Unexpected BABILong JSON structure in {path}")
    return samples


def load_jsonl_samples(path: str, n_samples: int) -> list:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_samples:
                break
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            samples.append({
                "task": r.get("task", os.path.basename(path)),
                "sample_idx": r.get("sample_idx", i),
                "prompt": r["prompt"],
                "target": str(r["target"]),
                "max_tokens": int(r.get("max_tokens", 32)),
            })
    return samples


def score_exact_sub(pred: str, target: str) -> float:
    # Extract the Final Answer line if present (avoids matching distractor rooms in CoT facts)
    m = re.search(r"final\s+answer\s*:\s*(.*)", pred, flags=re.IGNORECASE | re.DOTALL)
    ans = m.group(1).strip().splitlines()[0] if (m and m.group(1).strip()) else (pred.strip().splitlines()[-1] if pred.strip() else "")
    norm_p = re.sub(r"[^a-z0-9\s]", " ", ans.lower()).strip()
    norm_t = re.sub(r"[^a-z0-9\s]", " ", target.lower()).strip()
    if not norm_t:
        return 0.0
    # Word-boundary containment (standard BABILong / NoLiMa metric)
    return 1.0 if re.search(rf"\b{re.escape(norm_t)}\b", norm_p) else 0.0


def query_server(base_url: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.time()
    res = http_post(f"{base_url.rstrip('/')}/v1/chat/completions", payload)
    dt = time.time() - t0
    msg = res["choices"][0]["message"]
    timings = res.get("timings") or {}
    return {
        "response": (msg.get("content") or "").strip(),
        "elapsed_s": round(dt, 2),
        "prompt_n": timings.get("prompt_n", 0),
        "cache_n": timings.get("cache_n", 0),
        "decode_per_sec": round(timings.get("predicted_per_second", 0.0), 2),
    }


def print_pareto(path: str):
    by_cfg_task = defaultdict(lambda: defaultdict(list))
    by_cfg_dec = defaultdict(list)
    configs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            c = r["config"]
            if c not in configs:
                configs.append(c)
            by_cfg_task[c][r["task"]].append(r["score"])
            if r.get("decode_per_sec", 0) > 0:
                by_cfg_dec[c].append(r["decode_per_sec"])

    tasks = sorted({t for c in configs for t in by_cfg_task[c]})
    dense_avg = None
    header = ["Config"] + tasks + ["AVG", "vs Dense", "Med Dec tok/s"]
    print(" | ".join(f"{h:>14s}" for h in header))
    print("-" * (17 * len(header)))
    for c in configs:
        means = {t: 100.0 * st.mean(by_cfg_task[c][t]) for t in tasks if by_cfg_task[c][t]}
        avg = st.mean(means.values()) if means else 0.0
        if dense_avg is None:
            dense_avg = avg
        dec = st.median(by_cfg_dec[c]) if by_cfg_dec[c] else 0.0
        cols = [f"{c:>14s}"] + [f"{means.get(t, float('nan')):>13.2f}%" for t in tasks] + [
            f"{avg:>13.2f}%", f"{avg - dense_avg:>+13.2f}%", f"{dec:>14.1f}"
        ]
        print(" | ".join(cols))


def load_done(path: str) -> set:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done.add((r["task"], r["sample_idx"], r["config"]))
    return done


def main():
    ap = argparse.ArgumentParser(description="Non-saturated Accuracy-Efficiency Pareto benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--model", default="qwen2.5-14b-1m")
    ap.add_argument("--dataset", default="babilong", choices=["babilong", "jsonl"])
    ap.add_argument("--tasks", nargs="+", default=["qa2", "qa3"], help="BABILong tasks (qa1..qa5)")
    ap.add_argument("--ctx-tag", default="64k", help="BABILong context split (32k, 64k, 128k, 256k)")
    ap.add_argument("--jsonl", default="", help="Path to custom JSONL if --dataset jsonl")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--mode-file", default="", help="Runtime sparse mode file (enables single-prefill sweep)")
    ap.add_argument("--cache-dir", default="eval/data/babilong")
    ap.add_argument("--out", default="eval/results/pareto_babilong_64k.jsonl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pareto", default="", help="Print Pareto summary table for an existing JSONL")
    args = ap.parse_args()

    if args.pareto:
        print_pareto(args.pareto)
        return

    samples = []
    if args.dataset == "babilong":
        for t in args.tasks:
            samples.extend(load_babilong_samples(t, args.ctx_tag, args.samples, args.cache_dir))
    else:
        samples = load_jsonl_samples(args.jsonl, args.samples)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = load_done(args.out) if args.resume else set()
    print(f"[pareto] {len(samples)} samples x {len(args.configs)} configs -> {args.out}")

    with open(args.out, "a" if args.resume else "w", encoding="utf-8") as fout:
        for s in samples:
            for cfg in args.configs:
                if (s["task"], s["sample_idx"], cfg) in done:
                    continue
                if args.mode_file:
                    with open(args.mode_file, "w", encoding="utf-8") as mf:
                        mf.write(cfg + "\n")
                res = query_server(args.url, args.model, s["prompt"], s["max_tokens"])
                sc = score_exact_sub(res["response"], s["target"])
                rec = {
                    "config": cfg,
                    "task": s["task"],
                    "sample_idx": s["sample_idx"],
                    "score": sc,
                    "target": s["target"],
                    "response": res["response"][:800],
                    "prompt_n": res["prompt_n"],
                    "cache_n": res["cache_n"],
                    "decode_per_sec": res["decode_per_sec"],
                    "elapsed_s": res["elapsed_s"],
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                last_line = (res["response"].strip().splitlines()[-1] if res["response"].strip() else "")[:50]
                print(
                    f"  [{s['task']:12s} #{s['sample_idx']:02d} {cfg:10s}] "
                    f"score={sc*100:5.1f}% new={res['prompt_n']:6d} cache={res['cache_n']:6d} "
                    f"tgt={s['target']!r} ans={last_line!r}",
                    flush=True,
                )

    print("\n=== PARETO FRONTIER SUMMARY ===")
    print_pareto(args.out)


if __name__ == "__main__":
    main()
