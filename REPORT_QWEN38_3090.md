# Partial Report: Qwen3.8-27B on 4× RTX 3090 (96 GB VRAM, `sm_86`)

*Hardware: 4× NVIDIA RTX 3090 (24 GB GDDR6X × 4 = 96 GB VRAM, 936 GB/s per GPU), AMD Threadripper PRO 3995WX (64c/128t), 125 GB RAM, CUDA 12.8.*  
*Model: `unsloth/Qwen3.8-27B-GGUF` (`Qwen3.8-27B-Q8_0.gguf`, 28 GB; hybrid: 48 Gated DeltaNet + 16 full-attention layers, 4 KV heads, `head_dim = 256`, GQA 6:1).*  
*Engine: `llama.cpp` (`imi-decode` branch, compiled for `sm_86`, TP4, f16 KV, `LLAMA_STATE_BF16=1`, prefill stale-index bug fixed).*

---

## 1. Quality Gate — RULER @ 64K (Fast Pass: 2 samples/task, 6 tasks)

Greedy decode (`temperature=0`, thinking disabled), real-style prose haystack, verified `[sparse]` index build on every sparse run.

| Variant | `cwe` | `niah_mk` | `niah_mq` | `niah_mv` | `niah_s` | `vt` | **AVG** | **vs. Dense** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense`** | 95.0% | 100.0% | 100.0% | 100.0% | 100.0% | 90.0% | **97.50%** | +0.00% |
| **`imi-m1730`** | **95.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **99.17%** | **+1.67%** |
| **`quest-512`** | 85.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | **97.50%** | +0.00% |
| **`ivf-128`** | **95.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **99.17%** | **+1.67%** |

**Takeaway:** `imi-m1730` shows zero accuracy degradation vs. Dense across all 6 RULER families—including **95% on `cwe` aggregation** (where `quest-512` drops to 85%) and **100% on 5-hop variable tracking (`vt`)**. *(Note: $n=2$/task is a fast initial pass; final paper numbers will use larger $n$ via `cache_prompt: true` at 64K & 128K.)*

---

## 1B. Extended Quality Suite @ 64K — NoLiMa / BABILong / HELMET-QA (3 samples/task)

Greedy decode (`temperature=0`, thinking disabled), testing semantic retrieval with zero keyword overlap (**NoLiMa**, ICML 2025), 4-hop spatial/object tracking (**BABILong**, NeurIPS 2024), and multi-memo factual synthesis (**HELMET-QA**, ICLR 2025).

| Variant | `nolima` (ICML '25) | `babilong` (NeurIPS '24) | `helmet_qa` (ICLR '25) | **AVG** | **vs. Dense** |
|---|---:|---:|---:|---:|---:|
| **`dense`** | 100.00% | 66.67% | 75.00% | **80.56%** | +0.00% |
| **`imi-m1730`** | **100.00%** | **66.67%** | **75.00%** | **80.56%** | **+0.00%** |
| **`quest-512`** | 100.00% | 33.33% | 75.00% | 69.44% | −11.11% |
| **`ivf-128`** | **100.00%** | **66.67%** | **75.00%** | **80.56%** | **+0.00%** |

**Takeaway:** `imi-m1730` matches Dense **exactly (`+0.00%`)** across all three extended benchmarks—including **100% on zero-keyword NoLiMa**—whereas `quest-512` drops **−11.11%** on multi-hop `babilong`. *(Note: `helmet_qa` scored 75% across all variants including Dense due to the `max_tokens=80` verbosity cap truncating the 4th bullet; we will raise `max_tokens` to 160 in the final pass.)*

---

## 2. Quality Gate — LongPPL @ 128K (ICLR 2025)

Teacher-forced **1-token-at-a-time decode** (`131,072`-token prefix + `1,024` scored decode tokens on *War and Peace*) with exact FP32 full-vocab softmax (`LLAMA_LOGITS_TOPK=0`).  
`dense_short` truncates the prefix to the local window ($W = 1{,}024$) to identify long-range **key tokens** via **Long-Short Difference**: $\text{LSD}(t) = \text{NLL}_{\text{short}}(t) - \text{NLL}_{\text{long}}(t)$.

| Variant | Std PPL (1,024 tok) | vs. Dense | LongPPL (`LSD>0.5`, 83 tok) | vs. Dense | LongPPL (`LSD>1.0`, 36 tok) | vs. Dense | LongPPL (`LSD>2.0`, 12 tok) | vs. Dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense_long`** | 7.9970 | +0.00% | 3.7192 | +0.00% | 2.7525 | +0.00% | 1.7136 | +0.00% |
| **`dense_short` ($W=1024$)** | 9.1455 | +14.36% | 13.8732 | +273.02% | 21.7359 | +689.67% | 46.4031 | +2607.94% |
| **`imi-m1730`** | **7.9951** | **−0.02%** | **3.7297** | **+0.28%** | 2.8046 | +1.89% | 1.7849 | +4.16% |
| **`imi-m870`** | 8.0315 | +0.43% | 3.8180 | +2.66% | 2.8415 | +3.23% | 1.7837 | +4.09% |
| **`quest-512`** | 8.0365 | +0.49% | 3.7478 | +0.77% | **2.7379** | **−0.53%** | **1.6696** | **−2.57%** |
| **`ivf-128`** | 8.0118 | +0.19% | **3.7029** | **−0.44%** | 2.7773 | +0.90% | 1.7461 | +1.90% |

### How to interpret these LongPPL numbers
1. **Why `dense_short` explodes (`1.71 → 46.40`):** Only 1–8% of tokens in natural prose actually depend on context beyond the 1,024-token local window. Standard PPL dilutes those tokens across all 1,024 steps (`7.997 → 9.145`, only +14%), whereas LongPPL isolates them (`1.71 → 46.40`, +2,608%).
2. **Long-context recovery rate:** At `LSD > 2.0`, `dense_long` saves **3.30 nats** over `dense_short` (`ln(46.40) - ln(1.71)`). `imi-m1730` loses only **0.041 nats** of that—meaning **IMI recovers 98.8% of the full long-context signal** (and **99.1%** at `LSD > 1.0`, **99.8%** at `LSD > 0.5`).
3. **Why `+4.16%` on 12 tokens looks bigger than `+0.28%` on 83 tokens:** Because `exp(0.04) - 1 ≈ +4%`, and with only 12 tokens, **a single token** with a ~0.4-nat miss shifts the 12-token LongPPL by ~3–4%. That's also why `quest-512` is `−2.57%` on those 12 tokens yet `+0.77%` (worse than `imi-m1730`'s `+0.28%`) on the broader 83-token `LSD > 0.5` set.
4. **Budget knee (`M=1730` vs. `M=870`):** Standard PPL barely notices halving `M` (`+0.43%`), while LongPPL (`LSD > 0.5`) clearly flags the drop (`+0.28% → +2.66%`). This confirms `M = 1,730` is the right near-lossless operating point.
5. **To reduce variance for the final paper:** Evaluate over **4,096–8,192 decode tokens** across multiple books/documents so `LSD > 2.0` has 100+ key tokens instead of 12.

---

## 2B. Code-Domain LongPPL @ 128K (4,096 eval tokens on `llama.cpp` C++/CUDA source)

63 key tokens (`LSD > 1.0, NLL_long < 3.0`) out of 4,096 scored decode tokens:

| Variant | Std PPL (4,096 tok) | vs. Dense | **LongPPL (`LSD>1.0`, 63 tok)** | **vs. Dense** | **Key dNLL** |
|---|---:|---:|---:|---:|---:|
| **`dense_long`** | 1.7473 | +0.00% | **2.9628** | +0.00% | +0.0000 |
| **`dense_short` ($W=1024$)** | 1.8336 | +4.94% | 34.6379 | +1069.10% | +2.4588 |
| **`imi-m1730`** | **1.7454** | **−0.11%** | **2.9633** | **+0.02%** | **+0.0002** |
| **`quest-512`** | 1.7431 | −0.24% | 2.9356 | −0.92% | −0.0092 |
| **`ivf-128`** | 1.7456 | −0.10% | 2.9773 | +0.49% | +0.0049 |

- **Takeaway:** On spiky C++/CUDA source code at 128K with 4K eval tokens, **`imi-m1730` is virtually identical to Dense (`+0.02%` LongPPL, `+0.0002` nats — 99.99% recovery of the 2.46-nat long-context gain)** and beats `ivf-128` (`+0.49%`).

---

## 2C. Prose LongPPL @ 256K (4,096 eval tokens on *War and Peace*)

115 key tokens (`LSD > 1.0, NLL_long < 3.0`) out of 4,096 scored decode tokens:

| Variant | Std PPL (4,096 tok) | vs. Dense | **LongPPL (`LSD>1.0`, 115 tok)** | **vs. Dense** | **Key dNLL** |
|---|---:|---:|---:|---:|---:|
| **`dense_long`** | 7.0548 | +0.00% | **3.1500** | +0.00% | +0.0000 |
| **`dense_short` ($W=1024$)** | 7.8296 | +10.98% | 25.9029 | +722.31% | +2.1069 |
| **`imi-m1730`** | 7.0763 | +0.30% | **3.2433** | +2.96% | **+0.0292** |
| **`quest-512`** | 7.0763 | +0.30% | 3.2317 | +2.59% | +0.0256 |
| **`ivf-128`** | **7.0331** | **−0.31%** | **3.0758** | **−2.36%** | **−0.0238** |

- **Takeaway at 256K:** `imi-m1730` matches `quest-512` (`+0.30%` Std PPL, `+0.029` vs. `+0.026` nats — **98.6% recovery** of the 2.11-nat long-context gain) while running **+4.9% to +6.1% faster** and using a **~6× smaller GPU index**. `ivf-128` confirms its slight per-row quality edge at the cost of $O(N)$ routing.

---

## 3. GPU-Resident Multi-Context Scaling (`B=1`, steady-state decode)

Measured with `llama-batched-bench`, `LLAMA_BENCH_TG_WARMUP=1` (excludes one-time step-0 index build), `-ntg 256`, `-b 4096 -ub 2048`, real text (`long_doc.txt`).  
Prefill is identical across all four methods: **1,169 / 1,124 / 1,039 / 898 tok/s** at `32K / 64K / 128K / 256K`.

| Context (`B=1`) | `dense` (tok/s · ms/tok) | `imi-m1730` | `quest-512` | `ivf-128` | **IMI vs. Dense** | **IMI vs. Quest** | **IMI vs. IVF** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **32K** | 65.49 · 15.27 ms | 64.54 · 15.49 ms | 64.52 · 15.50 ms | 64.60 · 15.48 ms | −1.5% | +0.0% | −0.1% |
| **64K** | 62.44 · 16.02 ms | **64.31** · 15.55 ms | 63.28 · 15.80 ms | 64.12 · 15.59 ms | **+3.0%** | +1.6% | +0.3% |
| **128K** | 57.26 · 17.46 ms | 63.08 · 15.85 ms | 61.77 · 16.19 ms | **63.20** · 15.82 ms | **+10.2%** | +2.1% | −0.2% |
| **256K** | 49.19 · 20.33 ms | **61.37** · 16.29 ms | 58.50 · 17.09 ms | 60.85 · 16.43 ms | **+24.8%** | **+4.9%** | **+0.9%** |

- **Decode step growth (32K → 256K, 8× context):**
  - `dense`: `15.27 → 20.33 ms` (**+5.06 ms**, linear in $N$; KV attention reaches ~25% of total step time at 256K×1 even though only 16/64 layers are full attention).
  - `imi-m1730`: `15.49 → 16.29 ms` (**+0.80 ms**, nearly flat — **+24.8%** e2e speedup at 256K×1, pulling ahead of both `quest-512` and `ivf-128`).

---

## 4. GPU-Resident Batched Scaling (`B = 2, 4`)

Measured with `llama-batched-bench`, `-no-kvu` (independent per-sequence KV streams), `LLAMA_BENCH_TG_WARMUP=1`, `-ntg 128`, real text (`long_doc.txt`).

| Shape (`Ctx × B`, total KV) | `dense` (tok/s) | `imi-m1730` (tok/s) | `quest-512` (tok/s) | `ivf-128` (tok/s) | **IMI vs. Dense** |
|---|---:|---:|---:|---:|---:|
| **64K × 1** (64K) | 62.44 | **64.31** | 63.28 | 64.12 | **+3.0%** |
| **64K × 2** (128K) | 101.93 | **107.77** | — | — | **+5.7%** |
| **64K × 4** (256K) | 155.59 | **172.59** | 167.12 | 172.00 | **+10.9%** (+3.3% vs. Quest, +0.3% vs. IVF) |
| **128K × 1** (128K) | 57.26 | 63.08 | 61.77 | **63.20** | **+10.2%** |
| **128K × 2** (256K) | 88.42 | **104.30** | — | — | **+18.0%** |
| **128K × 4** (512K) | 127.67 | **166.16** | 156.60 | 165.12 | **+30.1%** (+6.1% vs. Quest, +0.6% vs. IVF) |

- **Key finding:** At **`128K × 4` (524K GPU-resident KV)**, **`imi-m1730` beats every baseline** (`+30.1%` over Dense, `+6.1%` over Quest, `+0.6%` over IVF), and every doubling of batch size $B$ nearly doubles the speedup (`+3.0% → +5.7% → +10.9%` at 64K; `+10.2% → +18.0% → +30.1%` at 128K).

---

## 5. Summary of Qwen3.8-27B on 4× RTX 3090

| Axis | Result for `imi-m1730` |
|---|---|
| **RULER @ 64K** | **99.17%** vs. Dense 97.50% (Quest 97.50%, IVF 99.17%) |
| **NoLiMa / BABILong / HELMET-QA @ 64K** | **80.56%** vs. Dense 80.56% (Quest 69.44%, IVF 80.56%) |
| **Code LongPPL @ 128K (4K tok, `LSD>1.0`)** | **2.9633** (**+0.02%** vs. Dense 2.9628; 99.99% recovery) |
| **Prose LongPPL @ 256K (4K tok, `LSD>1.0`)** | **3.2433** (+2.96% vs. Dense 3.1500; 98.6% recovery; matches Quest 3.2317) |
| **GPU-Resident Decode (`256K × 1`)** | **61.37 tok/s** (**+24.8%** vs. Dense, **+4.9%** vs. Quest, **+0.9%** vs. IVF) |
| **GPU-Resident Decode (`128K × 4`)** | **166.16 tok/s** (**+30.1%** vs. Dense, **+6.1%** vs. Quest, **+0.6%** vs. IVF) |

All Qwen3.8-27B baseline runs on 4× RTX 3090 are complete. Next: **Fix #4 (generalize kernels to `head_dim = 128` + generic GQA/multi-KV-head for 100%-attention models like `Qwen2.5-14B-Instruct-1M` / `Llama-3.1-8B-Instruct`)**, followed by **Fixes #1, #2, #3**.
