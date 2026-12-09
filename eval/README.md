# IMI Evaluation Suite (`eval/`)

Zero-dependency Python 3 scripts for validating **IMI** against **Dense**, **Quest**, and **IVF** on **4× RTX 3090 (96 GB VRAM)** via `llama-server`.

See [STORY.md](../STORY.md) for the full research framing and acceptance criteria.

---

## 1. Phase 1 — Quality Gate (Run First)

### A. RULER (32K / 64K / 128K)
Tests multi-needle, multi-key, multi-value, multi-query, variable tracking (`vt`), and common-words aggregation (`cwe`) with deterministic greedy decode (`temperature=0`, thinking disabled).

```bash
# Run on each server variant (dense, imi, quest, ivf) at 64K and 128K
python3 eval/ruler.py --url http://127.0.0.1:8080 --variant dense     --ctx 65536  --samples 10 --resume --out eval/results/ruler_dense_64k.jsonl
python3 eval/ruler.py --url http://127.0.0.1:8080 --variant imi-m1730 --ctx 65536  --samples 10 --resume --out eval/results/ruler_imi_64k.jsonl
python3 eval/ruler.py --url http://127.0.0.1:8080 --variant quest-512 --ctx 65536  --samples 10 --resume --out eval/results/ruler_quest_64k.jsonl
python3 eval/ruler.py --url http://127.0.0.1:8080 --variant ivf-128   --ctx 65536  --samples 10 --resume --out eval/results/ruler_ivf_64k.jsonl

# Side-by-side table (first file is baseline)
python3 eval/ruler.py --compare \
  eval/results/ruler_dense_64k.jsonl \
  eval/results/ruler_imi_64k.jsonl \
  eval/results/ruler_quest_64k.jsonl \
  eval/results/ruler_ivf_64k.jsonl
```

### B. LongPPL (ICLR 2025)
Measures perplexity strictly on **long-range key tokens** (high Long-Short Difference between full context and local window $W=1{,}024$), evaluated **1 token at a time** so decode-only sparse hooks are invoked on every scored token.

> **Important:** Start `llama-server` with `LLAMA_LOGITS_TOPK=0` when running `longppl.py` so exact ground-truth logprobs are returned.

```bash
# 1. Dense full-context + Dense short-window (W=1024) on the same text
python3 eval/longppl.py score --url http://127.0.0.1:8080 --text /path/to/long_doc.txt \
  --prefix 131072 --eval-tokens 1024 --variant dense_long \
  --out eval/results/longppl_dense_long_128k.jsonl

python3 eval/longppl.py score --url http://127.0.0.1:8080 --text /path/to/long_doc.txt \
  --prefix 131072 --short-window 1024 --eval-tokens 1024 --variant dense_short \
  --out eval/results/longppl_dense_short_128k.jsonl

# 2. Sparse variants on the exact same text & prefix
python3 eval/longppl.py score --url http://127.0.0.1:8080 --text /path/to/long_doc.txt \
  --prefix 131072 --eval-tokens 1024 --variant imi-m1730 \
  --out eval/results/longppl_imi_128k.jsonl

# 3. Compute Std PPL vs. LongPPL comparison table
python3 eval/longppl.py analyze \
  --dense-long  eval/results/longppl_dense_long_128k.jsonl \
  --dense-short eval/results/longppl_dense_short_128k.jsonl \
  --candidates  eval/results/longppl_imi_128k.jsonl \
                eval/results/longppl_quest_128k.jsonl \
                eval/results/longppl_ivf_128k.jsonl
```

---

## 2. Phase 2–3 — GPU-Resident KV Throughput Grid

Explicitly logs `(ctx, batch, gen)`, prefill tok/s, pure decode tok/s, and decode % of e2e time.

```bash
for CTX in 32768 65536 131072 262144; do
  python3 eval/bench_gpu_kv.py --url http://127.0.0.1:8080 --variant imi-m1730 \
    --ctx $CTX --gen 512 --batch 1 --out eval/results/bench_gpu_kv.jsonl
done

# Batched GPU-resident long context (fits in 96 GB VRAM on 4x 3090)
python3 eval/bench_gpu_kv.py --url http://127.0.0.1:8080 --variant imi-m1730 \
  --ctx 131072 --gen 512 --batch 4 --out eval/results/bench_gpu_kv.jsonl

python3 eval/bench_gpu_kv.py --summarize eval/results/bench_gpu_kv.jsonl
```
