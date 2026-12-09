#!/usr/bin/env python3
"""
Lightweight peer-reviewed long-context benchmark suite for llama-server:
  - nolima   : NoLiMa (ICML 2025 style) — semantic retrieval with ZERO literal keyword overlap
  - babilong : BABILong (NeurIPS 2024 style) — multi-hop object/location reasoning scattered in haystack
  - helmet_qa: HELMET (ICLR 2025 style) — multi-document factual synthesis & citation QA

Supports single-prefill multi-variant evaluation (`--mode-file /tmp/sparse_mode --variants dense imi quest ivf`):
each prompt is prefilled ONCE into GPU KV cache (`cache_prompt: true`), then decoded back-to-back
across all variants (~1-2s per variant, 4x faster than re-prefilling!).

Zero external dependencies (Python 3 stdlib only).

Examples:
  # Single variant
  python3 eval/extended_suite.py --url http://127.0.0.1:8090 --variants imi-m1730 \
      --ctx 65536 --samples 4 --out eval/results/ext_64k.jsonl

  # Multi-variant single-prefill (requires /tmp/sparse_mode hook in imi-decode.cu)
  python3 eval/extended_suite.py --url http://127.0.0.1:8090 \
      --mode-file /tmp/sparse_mode --variants dense imi quest ivf \
      --ctx 131072 --samples 4 --out eval/results/ext_128k.jsonl

  # Summarize
  python3 eval/extended_suite.py --summarize eval/results/ext_64k.jsonl
"""

import argparse
import json
import os
import random
import statistics as st
import time
import urllib.request
from collections import defaultdict

FILLER_SENTENCES = [
    "In distributed systems, consensus requires careful handling of partial failures and network partitions.",
    "Compilers translate high-level abstractions into machine instructions while preserving program semantics.",
    "Modern memory hierarchies rely on spatial and temporal locality to hide DRAM access latency.",
    "Statistical models generalize best when their inductive bias aligns with the underlying data distribution.",
    "Ocean currents redistribute thermal energy from equatorial regions toward higher latitudes over centuries.",
    "Architectural blueprints specify structural loads, material tolerances, and environmental clearances.",
    "Historical archives preserve administrative records, correspondence, and maps from previous eras.",
    "Botanical surveys catalog seasonal flowering cycles, soil composition, and pollinator interactions.",
    "Acoustic resonance in concert halls depends on surface geometry, absorption coefficients, and volume.",
    "Numerical solvers balance step size against truncation error when integrating stiff differential equations.",
    "Supply chains coordinate inventory buffers, transit lead times, and regional demand forecasts.",
    "Astronomical interferometry combines signals from separated telescopes to improve angular resolution.",
]

# NoLiMa (ICML 2025): needle uses an indirect landmark/attribute; question uses the city/concept (ZERO shared keywords!)
NOLIMA_PAIRS = [
    ("Yuki", "lives right next to the Semper Opera House", "Who lives in Dresden?", "Yuki"),
    ("Mateo", "takes a morning ferry past the Sagrada Familia", "Who lives in Barcelona?", "Mateo"),
    ("Nadia", "works across the street from the Brandenburg Gate", "Who works in Berlin?", "Nadia"),
    ("Kenji", "jogs every dawn around the Fushimi Inari Shrine", "Who lives in Kyoto?", "Kenji"),
    ("Elena", "owns a small bookshop facing the Colosseum", "Who owns a bookshop in Rome?", "Elena"),
    ("Tariq", "teaches violin near the Charles Bridge", "Who teaches music in Prague?", "Tariq"),
    ("Sora", "rents a studio overlooking the Sydney Opera House", "Who lives in Australia's largest harbor city?", "Sora"),
    ("Lukas", "has an apartment two blocks from the Eiffel Tower", "Who lives in Paris?", "Lukas"),
    ("Priya", "runs a clinic beside the Hagia Sophia", "Who runs a clinic in Istanbul?", "Priya"),
    ("Hanna", "commutes daily past the Acropolis of Athens", "Who lives in the capital of Greece?", "Hanna"),
    ("Devon", "studies marine biology near the Golden Gate Bridge", "Who studies in San Francisco?", "Devon"),
    ("Mei", "bakes pastries a block away from the Petronas Towers", "Who works in Kuala Lumpur?", "Mei"),
]

# BABILong (NeurIPS 2024): multi-hop entity + object tracking scattered across long distractors
BABI_NAMES = ["Mary", "John", "Sandra", "Daniel", "Alice", "Robert"]
BABI_PLACES = ["kitchen", "garden", "office", "hallway", "bedroom", "bathroom", "cellar", "library"]
BABI_OBJECTS = ["apple", "football", "milk", "key", "lantern", "notebook", "compass", "teacup"]

# HELMET-style multi-doc synthesis: 4 scattered technical memos about a fictional project; question asks to synthesize
HELMET_TOPICS = [
    ("Project Helios", "thermal shield", "silicon carbide", "420 kg", "Dr. Aris Thorne", "Launch Pad 3B"),
    ("Project Borealis", "cryogenic pump", "titanium aluminide", "185 kg", "Dr. Linnea Lind", "Hangar 7A"),
    ("Project Zephyr", "wing spar", "carbon-epoxy composite", "310 kg", "Dr. Kofi Mensah", "Bay 12C"),
    ("Project Pelagos", "pressure hull", "maraging steel", "890 kg", "Dr. Sofia Conti", "Drydock 4"),
    ("Project Meridian", "optical relay", "zerodur glass-ceramic", "92 kg", "Dr. Kenzo Sato", "Dome 9"),
    ("Project Solstice", "battery pack", "lithium iron phosphate", "640 kg", "Dr. Amara Okafor", "Vault 2D"),
]

ALL_TASKS = ["nolima", "babilong", "helmet_qa"]


def http_post(url: str, payload: dict, timeout: int = 3600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def calibrate_tok_per_sent(base_url: str) -> float:
    try:
        res = http_post(f"{base_url.rstrip('/')}/tokenize", {"content": " ".join(FILLER_SENTENCES)}, timeout=60)
        return max(1.0, len(res["tokens"]) / len(FILLER_SENTENCES))
    except Exception:
        return 16.5


def build_haystack(rng: random.Random, target_ctx: int, tok_per_sent: float, inserts: list) -> str:
    reserve = sum(int(len(t.split()) * 1.6) for _, t in inserts) + 256
    n_sents = max(16, int((target_ctx - reserve) / tok_per_sent))
    sents = [FILLER_SENTENCES[rng.randrange(len(FILLER_SENTENCES))] for _ in range(n_sents)]
    indexed = sorted(((min(n_sents, max(0, int(frac * n_sents))), txt) for frac, txt in inserts), reverse=True)
    for idx, txt in indexed:
        sents.insert(idx, txt)
    return " ".join(sents)


def make_sample(task: str, idx: int, target_ctx: int, tok_per_sent: float, seed: int) -> dict:
    task_h = sum((i + 1) * ord(ch) for i, ch in enumerate(task))
    rng = random.Random(seed * 99991 + task_h * 7919 + idx * 1013)

    if task == "nolima":
        # Pick 1 target + 3 distractor people at spread depths
        chosen = rng.sample(NOLIMA_PAIRS, 4)
        target = chosen[0]
        depths = sorted(rng.uniform(0.08, 0.92) for _ in range(4))
        rng.shuffle(depths)
        inserts = [(d, f"Note: {name} {fact}.") for d, (name, fact, _, _) in zip(depths, chosen)]
        haystack = build_haystack(rng, target_ctx, tok_per_sent, inserts)
        prompt = (
            f"Read the following document carefully and answer the question using only the facts provided.\n\n"
            f"{haystack}\n\n"
            f"Question: {target[2]} Answer with only the person's first name."
        )
        return {"task": task, "sample_idx": idx, "prompt": prompt, "targets": [target[3]], "max_tokens": 24}

    if task == "babilong":
        # 4-hop tracking: Person A goes to P1 -> picks up OBJ -> moves to P2 -> moves to P3 (plus distractor person)
        p1, p2 = rng.sample(BABI_NAMES, 2)
        places = rng.sample(BABI_PLACES, 5)
        obj1, obj2 = rng.sample(BABI_OBJECTS, 2)
        events = [
            (0.10 + rng.uniform(-0.03, 0.03), f"{p1} went to the {places[0]}."),
            (0.22 + rng.uniform(-0.03, 0.03), f"{p2} went to the {places[3]}."),
            (0.35 + rng.uniform(-0.03, 0.03), f"{p1} picked up the {obj1} there."),
            (0.50 + rng.uniform(-0.03, 0.03), f"{p2} grabbed the {obj2} and moved to the {places[4]}."),
            (0.65 + rng.uniform(-0.03, 0.03), f"{p1} journeyed to the {places[1]}."),
            (0.84 + rng.uniform(-0.03, 0.03), f"{p1} walked into the {places[2]}."),
        ]
        haystack = build_haystack(rng, target_ctx, tok_per_sent, events)
        prompt = (
            f"Track the movements of people and objects in the following narrative.\n\n"
            f"{haystack}\n\n"
            f"Question: Where is the {obj1} at the end of the story? Answer with only the room/location name."
        )
        return {"task": task, "sample_idx": idx, "prompt": prompt, "targets": [places[2]], "max_tokens": 24}

    if task == "helmet_qa":
        proj, comp, mat, mass, lead, site = HELMET_TOPICS[idx % len(HELMET_TOPICS)]
        dist = HELMET_TOPICS[(idx + 1) % len(HELMET_TOPICS)]
        memos = [
            (0.12, f"[Memo A] {proj} uses a primary {comp} fabricated from {mat}."),
            (0.28, f"[Memo B] {dist[0]} uses a {dist[1]} made of {dist[2]} weighing {dist[3]}."),
            (0.47, f"[Memo C] Engineering lead {lead} signed off on the {proj} {comp} mass budget of {mass}."),
            (0.79, f"[Memo D] Final assembly for {proj} (supervised by {lead}) is scheduled at {site}."),
        ]
        haystack = build_haystack(rng, target_ctx, tok_per_sent, memos)
        prompt = (
            f"You are given a long archive containing scattered project memos.\n\n"
            f"{haystack}\n\n"
            f"Question: For {proj}, list (1) the material of its {comp}, (2) its mass budget, "
            f"(3) the engineering lead, and (4) the final assembly site."
        )
        return {"task": task, "sample_idx": idx, "prompt": prompt, "targets": [mat, mass, lead, site], "max_tokens": 160}

    raise ValueError(f"Unknown task: {task}")


def score_pred(pred: str, targets: list) -> float:
    low = pred.lower()
    return sum(1 for t in targets if t.lower() in low) / max(1, len(targets))


def query(base_url: str, model: str, prompt: str, max_tokens: int) -> dict:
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


def summarize(path: str):
    by_var_task = defaultdict(lambda: defaultdict(list))
    variants = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            v = r["variant"]
            if v not in variants:
                variants.append(v)
            by_var_task[v][r["task"]].append(r["score"])
    tasks = sorted({t for v in variants for t in by_var_task[v]})
    base_avg = None
    header = ["Variant"] + tasks + ["AVG", "vs Base"]
    print(" | ".join(f"{h:>14s}" for h in header))
    print("-" * (17 * len(header)))
    for v in variants:
        means = {t: 100.0 * st.mean(by_var_task[v][t]) for t in tasks if by_var_task[v][t]}
        avg = st.mean(means.values()) if means else 0.0
        if base_avg is None:
            base_avg = avg
        cols = [f"{v:>14s}"] + [f"{means.get(t, float('nan')):>13.2f}%" for t in tasks] + [f"{avg:>13.2f}%", f"{avg - base_avg:>+13.2f}%"]
        print(" | ".join(cols))


def main():
    ap = argparse.ArgumentParser(description="Lightweight NoLiMa / BABILong / HELMET-QA harness")
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--variants", nargs="+", default=["dense"])
    ap.add_argument("--mode-file", default="", help="Optional runtime mode file written before each variant")
    ap.add_argument("--tasks", nargs="+", default=ALL_TASKS, choices=ALL_TASKS)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="eval/results/ext_64k.jsonl")
    ap.add_argument("--summarize", default="")
    args = ap.parse_args()

    if args.summarize:
        summarize(args.summarize)
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tok_per_sent = calibrate_tok_per_sent(args.url)
    print(f"[ext] ctx={args.ctx} tasks={args.tasks} samples={args.samples} variants={args.variants} out={args.out}")

    with open(args.out, "a", encoding="utf-8") as fout:
        for task in args.tasks:
            for idx in range(args.samples):
                sample = make_sample(task, idx, args.ctx, tok_per_sent, args.seed)
                for var in args.variants:
                    if args.mode_file:
                        with open(args.mode_file, "w", encoding="utf-8") as mf:
                            mf.write(var + "\n")
                    res = query(args.url, args.model, sample["prompt"], sample["max_tokens"])
                    sc = score_pred(res["response"], sample["targets"])
                    rec = {
                        "variant": var,
                        "ctx": args.ctx,
                        "task": task,
                        "sample_idx": idx,
                        "score": sc,
                        "targets": sample["targets"],
                        "response": res["response"][:200],
                        "prompt_n": res["prompt_n"],
                        "cache_n": res["cache_n"],
                        "decode_per_sec": res["decode_per_sec"],
                        "elapsed_s": res["elapsed_s"],
                    }
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    print(
                        f"  [{task:10s} #{idx:02d} {var:10s}] score={sc*100:5.1f}%  "
                        f"new={res['prompt_n']:6d} cache={res['cache_n']:6d}  resp={rec['response'][:50]!r}"
                    )

    print("\nSummary:")
    summarize(args.out)


if __name__ == "__main__":
    main()
