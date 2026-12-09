#!/usr/bin/env python3
"""
RULER-style long-context evaluation harness for llama-server (OpenAI-compatible API).
Zero external dependencies (Python 3 stdlib only).

Covers the core RULER task families (Hsieh et al., COLM 2024):
  - niah_single     : Single-needle passkey retrieval (sanity baseline)
  - niah_multikey   : 4 needles with different keys, query 1
  - niah_multivalue : 1 key with 4 values at spread depths, retrieve all 4
  - niah_multiquery : 4 distinct keys scattered in context, retrieve all 4
  - vt              : Multi-hop variable tracking across the full context
  - cwe             : Common Words Extraction (aggregation stress test)

Examples:
  # Run 64K RULER on dense server
  python3 eval/ruler.py --url http://127.0.0.1:8080 --variant dense --ctx 65536 --samples 10 --out eval/results/ruler_dense_64k.jsonl

  # Run 128K RULER on IMI server (resume if interrupted)
  python3 eval/ruler.py --url http://127.0.0.1:8080 --variant imi-m1730 --ctx 131072 --samples 10 --resume --out eval/results/ruler_imi_128k.jsonl

  # Compare variants side-by-side (Dense delta)
  python3 eval/ruler.py --compare eval/results/ruler_dense_128k.jsonl eval/results/ruler_imi_128k.jsonl eval/results/ruler_quest_128k.jsonl eval/results/ruler_ivf_128k.jsonl
"""

import argparse
import json
import math
import os
import random
import re
import statistics as st
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict

# Rich filler sentences (Paul Graham / technical essay style) so prompts have realistic token distributions
# rather than random tokens (which distort sparse-attention cache hit rates and routing).
FILLER_SENTENCES = [
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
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
    "Linguistic evolution reflects gradual shifts in phonology, morphology, and everyday usage.",
    "Metallurgical heat treatments alter crystal grain structure to tune hardness and ductility.",
    "Urban transit networks optimize transfer timing, headway stability, and station throughput.",
]

WORD_POOL = [
    "amber", "anchor", "anvil", "apple", "arbor", "arrow", "aspen", "atlas",
    "badge", "barge", "basil", "basin", "beacon", "beech", "berry", "birch",
    "bison", "blade", "bloom", "board", "bough", "boxer", "braid", "brass",
    "bread", "brick", "bride", "brook", "broom", "brush", "cabin", "cable",
    "cairn", "camel", "canal", "canoe", "caper", "cargo", "carol", "cedar",
    "chalk", "charm", "chart", "chest", "chime", "cider", "cigar", "clamp",
    "clasp", "cliff", "cloak", "clock", "cloud", "clover", "coach", "coast",
    "cobra", "comet", "coral", "couch", "crane", "crate", "creek", "crest",
    "crisp", "crown", "crumb", "crust", "cubic", "curry", "cypress", "dagger",
    "daisy", "delta", "depot", "derby", "diner", "diver", "dodge", "donor",
    "dowel", "draft", "drain", "drake", "drape", "drift", "drill", "drone",
    "dunes", "eagle", "easel", "ebony", "edger", "egret", "elbow", "elder",
    "ember", "enamel", "entry", "epoch", "fable", "facet", "falcon", "ferry",
    "fiber", "field", "finch", "fjord", "flame", "flank", "flask", "flint",
    "flock", "flute", "focus", "forge", "forum", "foyer", "frame", "frost",
    "fungi", "gable", "gavel", "gecko", "glade", "gleam", "glide", "globe",
    "glory", "glove", "gnome", "goose", "gorge", "gourd", "grain", "grape",
    "graph", "grasp", "grate", "gravel", "grebe", "grill", "grove", "gruel",
    "guard", "guava", "guide", "guild", "gully", "habit", "halon", "harbor",
    "hatch", "haven", "hazel", "heath", "hedge", "helix", "heron", "hinge",
    "hippo", "hitch", "hoist", "holly", "homer", "honey", "hornet", "hound",
    "hover", "humus", "husky", "hydra", "hyena", "icicle", "igloo", "image",
    "index", "ingot", "inlet", "ivory", "jackal", "jambs", "jaunt", "jelly",
    "jewel", "jockey", "joker", "joust", "judge", "juice", "jumbo", "juniper",
    "kayak", "kebab", "keels", "kelps", "ketch", "khaki", "kiosk", "knack",
    "knave", "knead", "knelt", "knife", "knoll", "koala", "krill", "label",
    "labor", "ladle", "lager", "lance", "larch", "laser", "lasso", "latch",
    "lathe", "laurel", "leach", "ledge", "leech", "lemur", "lemon", "lilac",
    "limbo", "linen", "liner", "llama", "lobby", "lodge", "lofty", "logic",
    "lotus", "louse", "lover", "lunar", "lunch", "lunge", "lupin", "lyric",
    "macaw", "macro", "magic", "magma", "maize", "major", "maker", "mango",
    "manor", "maple", "march", "marsh", "mason", "match", "mauve", "maxim",
    "mayor", "mealy", "medal", "melon", "mercy", "merge", "merit", "metal",
    "meter", "midge", "midst", "mimic", "mince", "miner", "minor", "mirth",
    "miser", "misty", "miter", "mocha", "modal", "model", "mogul", "moist",
    "molar", "money", "moose", "moral", "morel", "mossy", "motel", "motif",
    "motor", "motto", "mound", "mount", "mourn", "mouse", "mural", "myrrh",
]

ALL_TASKS = [
    "niah_single",
    "niah_multikey",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
]


def http_post(url: str, payload: dict, timeout: int = 1800) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_tokens(base_url: str, text: str) -> int:
    try:
        res = http_post(f"{base_url.rstrip('/')}/tokenize", {"content": text}, timeout=120)
        toks = res.get("tokens")
        if isinstance(toks, list):
            return len(toks)
    except Exception:
        pass
    # Fallback estimate (~1.33 tokens per word)
    return int(len(text.split()) * 1.33)


def calibrate_filler_tokens(base_url: str) -> float:
    sample = " ".join(FILLER_SENTENCES)
    n_tok = count_tokens(base_url, sample)
    return max(1.0, n_tok / len(FILLER_SENTENCES))


def build_haystack_with_inserts(
    rng: random.Random,
    target_tokens: int,
    tok_per_sent: float,
    inserts: list,  # list of (depth_frac, text)
) -> str:
    """Build a haystack of ~target_tokens with needles inserted at specified fractional depths."""
    reserve_tokens = sum(int(len(t.split()) * 1.5) for _, t in inserts) + 256
    n_sents = max(16, int((target_tokens - reserve_tokens) / tok_per_sent))
    sents = [FILLER_SENTENCES[rng.randrange(len(FILLER_SENTENCES))] for _ in range(n_sents)]

    # Insert from back to front so indices stay accurate
    indexed = []
    for frac, text in inserts:
        idx = min(n_sents, max(0, int(frac * n_sents)))
        indexed.append((idx, text))
    indexed.sort(key=lambda x: x[0], reverse=True)
    for idx, text in indexed:
        sents.insert(idx, text)
    return " ".join(sents)


def make_key(rng: random.Random) -> str:
    a, b = rng.sample(WORD_POOL[:200], 2)
    return f"{a}-{b}"


def make_val(rng: random.Random) -> str:
    return str(rng.randint(1000000, 9999999))


def generate_sample(task: str, sample_idx: int, target_ctx: int, tok_per_sent: float, seed: int) -> dict:
    task_h = sum((i + 1) * ord(ch) for i, ch in enumerate(task))
    rng = random.Random(seed * 100003 + task_h * 9973 + sample_idx * 997)

    if task == "niah_single":
        depth = rng.uniform(0.05, 0.95)
        key = make_key(rng)
        val = make_val(rng)
        needle = f"One of the special magic numbers for {key} is: {val}."
        haystack = build_haystack_with_inserts(rng, target_ctx, tok_per_sent, [(depth, needle)])
        prompt = (
            f"Some special magic numbers are hidden within the following text. "
            f"Make sure to memorize them. I will quiz you about the magic number afterwards.\n\n"
            f"{haystack}\n\n"
            f"What is the special magic number for {key} mentioned in the provided text? "
            f"Answer with only the number."
        )
        return {"task": task, "sample_idx": sample_idx, "prompt": prompt, "targets": [val], "max_tokens": 32}

    if task == "niah_multikey":
        keys = []
        while len(keys) < 4:
            k = make_key(rng)
            if k not in keys:
                keys.append(k)
        vals = [make_val(rng) for _ in range(4)]
        depths = sorted(rng.uniform(0.05, 0.95) for _ in range(4))
        inserts = [(d, f"One of the special magic numbers for {k} is: {v}.") for d, k, v in zip(depths, keys, vals)]
        q_idx = rng.randrange(4)
        haystack = build_haystack_with_inserts(rng, target_ctx, tok_per_sent, inserts)
        prompt = (
            f"Some special magic numbers are hidden within the following text. "
            f"Make sure to memorize them. I will quiz you about one of them afterwards.\n\n"
            f"{haystack}\n\n"
            f"What is the special magic number for {keys[q_idx]} mentioned in the provided text? "
            f"Answer with only the number."
        )
        return {"task": task, "sample_idx": sample_idx, "prompt": prompt, "targets": [vals[q_idx]], "max_tokens": 32}

    if task == "niah_multivalue":
        key = make_key(rng)
        vals = [make_val(rng) for _ in range(4)]
        depths = [0.10 + 0.25 * i + rng.uniform(-0.04, 0.04) for i in range(4)]
        inserts = [(d, f"One of the special magic numbers for {key} is: {v}.") for d, v in zip(depths, vals)]
        haystack = build_haystack_with_inserts(rng, target_ctx, tok_per_sent, inserts)
        prompt = (
            f"Some special magic numbers are hidden within the following text. "
            f"Make sure to memorize all of them. I will quiz you afterwards.\n\n"
            f"{haystack}\n\n"
            f"What are all the special magic numbers for {key} mentioned in the provided text? "
            f"List all 4 numbers separated by commas."
        )
        return {"task": task, "sample_idx": sample_idx, "prompt": prompt, "targets": vals, "max_tokens": 64}

    if task == "niah_multiquery":
        keys = []
        while len(keys) < 4:
            k = make_key(rng)
            if k not in keys:
                keys.append(k)
        vals = [make_val(rng) for _ in range(4)]
        depths = [0.10 + 0.25 * i + rng.uniform(-0.04, 0.04) for i in range(4)]
        inserts = [(d, f"One of the special magic numbers for {k} is: {v}.") for d, k, v in zip(depths, keys, vals)]
        haystack = build_haystack_with_inserts(rng, target_ctx, tok_per_sent, inserts)
        q_list = ", ".join(keys)
        prompt = (
            f"Some special magic numbers are hidden within the following text. "
            f"Make sure to memorize all of them. I will quiz you afterwards.\n\n"
            f"{haystack}\n\n"
            f"What are the special magic numbers for the following keys: {q_list}? "
            f"List the 4 numbers separated by commas."
        )
        return {"task": task, "sample_idx": sample_idx, "prompt": prompt, "targets": vals, "max_tokens": 64}

    if task == "vt":
        # Multi-hop Variable Tracking (5-variable chain spread across the full context)
        letters = [f"VAR_{c}{rng.randint(10, 99)}" for c in ["A", "B", "C", "D", "E"]]
        init_val = str(rng.randint(10000, 99999))
        # Also insert a distractor chain so the model must follow the real chain
        dist_letters = [f"VAR_{c}{rng.randint(10, 99)}" for c in ["X", "Y", "Z"]]
        dist_val = str(rng.randint(10000, 99999))

        stmts = [f"VAR {letters[0]} = {init_val}."]
        for i in range(1, len(letters)):
            stmts.append(f"VAR {letters[i]} = {letters[i - 1]}.")
        dist_stmts = [f"VAR {dist_letters[0]} = {dist_val}."] + [
            f"VAR {dist_letters[i]} = {dist_letters[i - 1]}." for i in range(1, len(dist_letters))
        ]

        depths = [0.08 + 0.20 * i + rng.uniform(-0.03, 0.03) for i in range(len(stmts))]
        dist_depths = [0.18 + 0.30 * i + rng.uniform(-0.03, 0.03) for i in range(len(dist_stmts))]
        inserts = list(zip(depths, stmts)) + list(zip(dist_depths, dist_stmts))
        haystack = build_haystack_with_inserts(rng, target_ctx, tok_per_sent, inserts)
        prompt = (
            f"Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
            f"{haystack}\n\n"
            f"Question: Find all variables that are assigned the value {init_val} in the text above. "
            f"List only the variable names separated by commas."
        )
        return {"task": task, "sample_idx": sample_idx, "prompt": prompt, "targets": letters, "max_tokens": 64}

    if task == "cwe":
        # Common Words Extraction: 10 common words (30x each) vs many rare words (3x each)
        pool = list(WORD_POOL)
        rng.shuffle(pool)
        common = pool[:10]
        rare = pool[10:]
        # Each numbered item "123. word" is ~9.5 tokens in Qwen (per-digit tokenization)
        est_items = max(600, int((target_ctx - 300) / 9.5))
        words = []
        for w in common:
            words.extend([w] * 30)
        # Fill remainder with rare words, each appearing at most 3 times (or slightly more if ctx is huge)
        remaining = max(0, est_items - len(words))
        rare_copies = max(3, min(10, remaining // max(1, len(rare))))
        for w in rare:
            words.extend([w] * rare_copies)
        # If still short (e.g., 128K+), generate synthetic rare words
        syn_id = 0
        while len(words) < est_items:
            words.extend([f"tok{syn_id:04d}"] * 3)
            syn_id += 1
        words = words[:est_items]
        rng.shuffle(words)
        body = " ".join(f"{i + 1}. {w}" for i, w in enumerate(words))
        prompt = (
            f"Below is a numbered list of words. In these words, some appear more often than others. "
            f"Memorize the ones that appear most often.\n\n"
            f"{body}\n\n"
            f"Question: What are the 10 most common words in the above list? "
            f"List only the 10 words separated by commas."
        )
        return {"task": task, "sample_idx": sample_idx, "prompt": prompt, "targets": common, "max_tokens": 80}

    raise ValueError(f"Unknown task: {task}")


def score_prediction(pred: str, targets: list) -> float:
    """RULER recall score: fraction of target strings present in the model output (case-insensitive)."""
    pred_low = pred.lower()
    hits = 0
    for t in targets:
        if t.lower() in pred_low:
            hits += 1
    return hits / max(1, len(targets))


def query_server(base_url: str, model: str, prompt: str, max_tokens: int, enable_thinking: bool) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    t0 = time.time()
    res = http_post(f"{base_url.rstrip('/')}/v1/chat/completions", payload, timeout=3600)
    elapsed = time.time() - t0
    msg = res["choices"][0]["message"]
    content = msg.get("content") or ""
    timings = res.get("timings") or {}
    usage = res.get("usage") or {}
    return {
        "response": content,
        "elapsed_s": elapsed,
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n", 0)),
        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n", 0)),
        "prompt_per_sec": timings.get("prompt_per_second", 0.0),
        "decode_per_sec": timings.get("predicted_per_second", 0.0),
    }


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
            done.add((r["task"], r["sample_idx"]))
    return done


def summarize_file(path: str) -> tuple:
    by_task = defaultdict(list)
    variant = os.path.basename(path)
    ctx = 0
    dec_spds = []
    pref_spds = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            variant = r.get("variant", variant)
            ctx = r.get("target_ctx", ctx)
            by_task[r["task"]].append(r["score"])
            if r.get("decode_per_sec", 0) > 0:
                dec_spds.append(r["decode_per_sec"])
            if r.get("prompt_per_sec", 0) > 0:
                pref_spds.append(r["prompt_per_sec"])
    means = {t: 100.0 * st.mean(v) for t, v in by_task.items()}
    overall = st.mean(means.values()) if means else 0.0
    dec_med = st.median(dec_spds) if dec_spds else 0.0
    pref_med = st.median(pref_spds) if pref_spds else 0.0
    return variant, ctx, means, overall, pref_med, dec_med


def compare_files(paths: list):
    rows = [summarize_file(p) for p in paths]
    tasks = sorted({t for _, _, m, _, _, _ in rows for t in m})
    base_overall = rows[0][3] if rows else 0.0

    header = ["Variant", "Ctx"] + tasks + ["AVG", "vs Base", "Pref tok/s", "Dec tok/s"]
    print(" | ".join(f"{h:>14s}" for h in header))
    print("-" * (17 * len(header)))
    for variant, ctx, means, overall, pref_med, dec_med in rows:
        delta = overall - base_overall
        cols = [
            f"{variant:>14s}",
            f"{ctx:>14d}",
        ] + [
            f"{means.get(t, float('nan')):>13.2f}%" for t in tasks
        ] + [
            f"{overall:>13.2f}%",
            f"{delta:>+13.2f}%",
            f"{pref_med:>14.1f}",
            f"{dec_med:>14.1f}",
        ]
        print(" | ".join(cols))


def main():
    ap = argparse.ArgumentParser(description="RULER evaluation harness for llama-server")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    ap.add_argument("--model", default="qwen3.8-27b", help="Model alias")
    ap.add_argument("--variant", default="imi", help="Label for this run (e.g. dense, imi-m1730, quest, ivf)")
    ap.add_argument("--ctx", type=int, default=65536, help="Target prompt context length in tokens")
    ap.add_argument("--tasks", nargs="+", default=ALL_TASKS, choices=ALL_TASKS)
    ap.add_argument("--samples", type=int, default=10, help="Samples per task")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--think", action="store_true", help="Enable thinking mode (off by default for RULER)")
    ap.add_argument("--out", default="", help="Output JSONL path")
    ap.add_argument("--resume", action="store_true", help="Skip (task, sample_idx) already in --out")
    ap.add_argument("--compare", nargs="+", help="Compare multiple result JSONL files (first is baseline)")
    args = ap.parse_args()

    if args.compare:
        compare_files(args.compare)
        return

    out_path = args.out or f"eval/results/ruler_{args.variant}_{args.ctx}.jsonl"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = load_done(out_path) if args.resume else set()

    tok_per_sent = calibrate_filler_tokens(args.url)
    print(f"[ruler] variant={args.variant} ctx={args.ctx} tasks={args.tasks} samples={args.samples} "
          f"tok/sent={tok_per_sent:.2f} out={out_path}")

    with open(out_path, "a" if args.resume else "w", encoding="utf-8") as fout:
        for task in args.tasks:
            scores = []
            for idx in range(args.samples):
                if (task, idx) in done:
                    continue
                sample = generate_sample(task, idx, args.ctx, tok_per_sent, args.seed)
                res = query_server(args.url, args.model, sample["prompt"], sample["max_tokens"], args.think)
                sc = score_prediction(res["response"], sample["targets"])
                scores.append(sc)
                rec = {
                    "variant": args.variant,
                    "target_ctx": args.ctx,
                    "task": task,
                    "sample_idx": idx,
                    "score": sc,
                    "targets": sample["targets"],
                    "response": res["response"].strip()[:300],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "prompt_per_sec": round(res["prompt_per_sec"], 2),
                    "decode_per_sec": round(res["decode_per_sec"], 2),
                    "elapsed_s": round(res["elapsed_s"], 2),
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                print(f"  [{task:15s} #{idx:02d}] score={sc*100:5.1f}%  ptok={res['prompt_tokens']:6d}  "
                      f"pref={res['prompt_per_sec']:6.1f}  dec={res['decode_per_sec']:5.1f} tok/s  "
                      f"resp={rec['response'][:60]!r}")
            if scores:
                print(f"==> {task}: {100.0 * st.mean(scores):.2f}% ({len(scores)} samples)")

    print("\nSummary:")
    compare_files([out_path])


if __name__ == "__main__":
    main()
