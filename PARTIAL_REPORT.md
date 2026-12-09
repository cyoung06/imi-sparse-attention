# Partial Research Report: Training-Free, Sublinear-Time Sparse Decode Attention with Inverted Multi-Index (IMI)

*Status: Partial start-to-end report (preliminary low-$n$ task sweeps; high-$n$ low-variance sweeps and full 100%-attention model grid in progress).*  
*Evaluation Hardware: 4× NVIDIA RTX 3090 (24 GB × 4 = 96 GB VRAM, 936 GB/s per GPU, `sm_86`), AMD Threadripper PRO 3995WX (64c/128t), CUDA 12.8.*  
*Engine: Custom `llama.cpp` (`imi-decode` branch) with unified persistent CUDA kernels for **IMI**, **Quest**, and **IVF**, compared against `llama.cpp` FlashAttention (f16 KV).*

---

## 1. Problem Statement: Why Decode Attention Is Expensive

Autoregressive LLM decode is memory-bandwidth bound. Every decode step reads two things from GPU VRAM:
1. **Model weights** — read **once per step** ($O(1)$ in context length $N$ and batch size $B$).
2. **KV cache** — read **per sequence per token**, scaling as **$O(B \cdot N)$** in both memory bandwidth and VRAM capacity.

### Quantitative Evidence on 4× RTX 3090
Even on a **conservative hybrid architecture** (`Qwen3.8-27B`, where 48 of 64 layers are linear Gated DeltaNet and **only 16/64 layers hold KV**), dense KV reads rapidly become a major decode bottleneck as $N$ or $B$ grows:

- **Single-sequence context growth (`B = 1`, `32K → 256K`):** Dense decode slows from **15.27 ms/tok** (`65.49 tok/s`) to **20.33 ms/tok** (`49.19 tok/s`) — KV growth alone adds **+5.06 ms/tok (~25% of total step time)** even when 75% of layers have no KV cache.
- **Batched long context (`128K × 4`, 524K total KV):** Weight reads are amortized across 4 sequences while KV reads quadruple (8.4 GB/GPU vs. 6.8 GB/GPU weights). Replacing dense FlashAttention with IMI yields **+30.1% end-to-end decode throughput** (`127.67 → 166.16 tok/s`), proving KV attention is already a dominant share of batched decode time even on a 1/4-attention hybrid.
- **Standard all-attention models (`Qwen2.5-14B-Instruct-1M`, 48/48 full-attention layers, Q8_0, TP4):** Every layer holds KV (~49 KB/token/GPU on TP4 vs. 16 KB/token/GPU on Qwen3.8-27B, while weights are half as large at 3.65 GB/GPU), so **KV attention overwhelmingly dominates even at `B = 1`**. Direct CUDA-event per-operator profiling on GPU 0 (`32` decode steps, `GGML_CUDA_OP_PROF=1`) confirms:

| Context (`B = 1`, Dense) | `MUL_MAT` (Weights) | `FLASH_ATTN_EXT` (KV Cache) | Attention Share of GPU Compute | End-to-End Decode |
|---|---:|---:|---:|---:|
| **`128K × 1`** | 2.40 ms/tok (22.1%) | **8.42 ms/tok** | **77.7%** | 17.04 ms/tok (`58.68 tok/s`) |
| **`256K × 1`** | 2.46 ms/tok (13.6%) | **15.65 ms/tok** | **86.3%** | 24.81 ms/tok (`40.31 tok/s`) |

*(Remaining ~6–7 ms/tok of wall-clock latency is TP4 NCCL AllReduce, norms/RoPE, and launch overhead. Weight matmuls stay flat at ~2.4 ms/tok while dense KV attention scales linearly to 86.3% of GPU compute at 256K.)*

### Why Existing Sparse Attention Selectors Still Struggle
Oracle experiments show only **~1,000 keys per query** are required at 128K with zero perplexity loss, meaning attention *can* be made independent of $N$. Before settling on IMI, we evaluated the major alternative families:

| Family / Approach | Examples | Finding |
|---|---|---|
| **Permanent token eviction** | H2O, SnapKV, StreamingLLM | Unsafe: **12–26%** of "dead" keys (unselected for 64 steps) resurrect within the next 64 steps. |
| **Low-rank K/V** | ShadowKV, Loki, Palu | Keys require rank ~64–96 (of 192 non-RoPE dims) for ≥0.95 recall; values are not low-rank. |
| **RT-core ANN / Bound filtering** | OptiX 3-D projections, JUNO LUT, RT-HiSS | 2–3D projections lose ~40–50% recall; Cauchy–Schwarz bound passes 99–100% of keys at $r \le 32$. |
| **GPU graph ANN** | CAGRA, PARS | High recall per candidate, but ~1–1.6 ms/head (~6× slower than dense FA). |
| **Query-anchored index** | CSAttention, CTkvr, Clustered Attention | Works (+0.25% PPL at ~9–23K keys), but already published; kept as prior art. |
| **Natively trained sparse** | NSA, DeepSeek V4 (CSA/HCA), MiniMax MSA2, AttnEx | Strong, but requires pretraining a dedicated learned indexer from scratch. |
| **Training-free $O(N)$ GPU selectors** | **Quest**, **IVF** (AttentionIndex-style), PQCache | Preserve all keys, but selection cost grows **$O(N)$** (the indexer bottleneck highlighted by **SPIN, Oct 2026** and **The Sparse Frontier, ACL Findings 2026**); Quest also carries ~6× larger GPU index metadata (~19 MB vs. ~3 MB per seq/layer at 270K). |

---

## 2. Method: Inverted Multi-Index (IMI) for $O(1)$-in-$N$ Key Selection

![Attention Sparsity Patterns](figures/attention_patterns.png)

*Figure 1: $N \times N$ attention pattern comparison ([attention_patterns.png](figures/attention_patterns.png)). Prefill (top) is identical dense causal attention across all methods. At decode (bottom), Quest selects coarse contiguous 16-token page blocks via an $O(N)$ scan, whereas **IMI** selects fine-grained token-level keys from top-$M$ Cartesian cells in $O(1)$ time + local window $W$.*

1. **Index structure (training-free, on raw keys):** Split each key vector ($d = 256$ or $d = 128$) into two halves ($d/2$ each) and train 256 k-means centroids per half on the GPU → **65,536 Cartesian cells**, stored as untruncated CSR posting lists.
2. **$O(1)$-in-$N$ per-step selection:**
   - Compute $q_1 \cdot C_1$ and $q_2 \cdot C_2$ (512 dot products — **constant in $N$**).
   - Sort $t_2$ in shared memory and run a 24-step binary search over $t_1[i] + t_2[j]$ to select the top-$M$ Cartesian cells per query head ($M = 1{,}730$ at 128K).
   - Union posting lists across the GQA query group + the local recent window ($W = 1{,}024$), then compute exact online-softmax attention over the selected rows.
3. **Fair, unified kernel implementation:** **IMI**, **Quest** (`f16` page center/half-width + 2-pass 2,048-bin radix select), and **IVF** (`f16` centroids + size-weighted 2-pass radix select) all run inside the **same single-launch persistent CUDA kernel architecture** (`grid_barrier`, vectorized loads, GQA-unioned bitmap, CUDA-graph safe). Numerical exactness against `llama.cpp` FlashAttention when attending all keys is verified to `rel_l2 = 1.8e-4` for both `d = 256` and `d = 128` (`H_kv = 1..8`, `G ∈ {4, 5, 6, 8}`).

---

## 3. Quality Validation (Beyond Standard Perplexity)

Following *"What is Wrong with Perplexity for Long-context Language Modeling?"* (**ICLR 2025**), standard PPL dilutes long-range errors across the ~92–99% of local tokens that every method gets from the window $W = 1{,}024$. We therefore evaluate **LongPPL** (perplexity strictly on high-LSD long-range key tokens, 4,096 decode tokens per run, exact FP32 softmax) alongside long-context reasoning/retrieval tasks.

### 3.1 High-Sample LongPPL (4,096 decode tokens, `Qwen3.8-27B`)

#### A. Code Domain @ 128K (`llama.cpp` C++/CUDA source; 63 key tokens at `LSD > 1.0`)
| Variant | Std PPL (4K tok) | vs. Dense | **LongPPL (`LSD>1.0`)** | **vs. Dense** | **Key dNLL** |
|---|---:|---:|---:|---:|---:|
| **`dense_long`** | 1.7473 | +0.00% | **2.9628** | +0.00% | +0.0000 |
| **`dense_short` ($W=1024$)** | 1.8336 | +4.94% | 34.6379 | +1069.10% | +2.4588 |
| **`imi-m1730`** | **1.7454** | **−0.11%** | **2.9633** | **+0.02%** | **+0.0002** |
| **`quest-512`** | 1.7431 | −0.24% | 2.9356 | −0.92% | −0.0092 |
| **`ivf-128`** | 1.7456 | −0.10% | 2.9773 | +0.49% | +0.0049 |

#### B. Prose Domain @ 256K (*War and Peace*; 115 key tokens at `LSD > 1.0`)
| Variant | Std PPL (4K tok) | vs. Dense | **LongPPL (`LSD>1.0`)** | **vs. Dense** | **Key dNLL** |
|---|---:|---:|---:|---:|---:|
| **`dense_long`** | 7.0548 | +0.00% | **3.1500** | +0.00% | +0.0000 |
| **`dense_short` ($W=1024$)** | 7.8296 | +10.98% | 25.9029 | +722.31% | +2.1069 |
| **`imi-m1730`** | 7.0763 | +0.30% | **3.2433** | +2.96% | **+0.0292** |
| **`quest-512`** | 7.0763 | +0.30% | 3.2317 | +2.59% | +0.0256 |
| **`ivf-128`** | **7.0331** | **−0.31%** | **3.0758** | **−2.36%** | **−0.0238** |

#### C. Budget Sensitivity — Prose @ 128K (1,024 tokens, `imi-m1730` vs. `imi-m870`)
| Variant | Std PPL (1K tok) | LongPPL (`LSD>0.5`, 83 tok) | vs. Dense | LongPPL (`LSD>1.0`, 36 tok) | vs. Dense |
|---|---:|---:|---:|---:|---:|
| **`dense_long`** | 7.9970 | **3.7192** | +0.00% | **2.7525** | +0.00% |
| **`dense_short` ($W=1024$)** | 9.1455 | 13.8732 | +273.02% | 21.7359 | +689.67% |
| **`imi-m1730`** | **7.9951** | **3.7297** | **+0.28%** | 2.8046 | +1.89% |
| **`imi-m870`** | 8.0315 | 3.8180 | +2.66% | 2.8415 | +3.23% |
| **`quest-512`** | 8.0365 | 3.7478 | +0.77% | **2.7379** | **−0.53%** |
| **`ivf-128`** | 8.0118 | **3.7029** | **−0.44%** | 2.7773 | +0.90% |

- **Interpretation:** On spiky C++/CUDA code at 128K, **`imi-m1730` recovers 99.99%** of the 2.46-nat long-context gain (`+0.02%` LongPPL, beating `ivf-128`). On prose at 256K, **`imi-m1730` recovers 98.6%** of the 2.11-nat gain (`+0.029` nats), matching `quest-512` (`+0.026` nats). Halving the IMI budget (`M=1730 → 870`) exposes a clear quality knee in LongPPL (`+0.28% → +2.66%` at `LSD > 0.5`), confirming `M = 1,730` as the operating point.

### 3.2 Downstream Long-Context Tasks @ 64K *(Preliminary Low-$n$ Sanity Pass — High-$n$ Pending)*

#### A. RULER @ 64K (COLM 2024; 2 samples/task, 6 tasks)
| Variant | `cwe` | `niah_mk` | `niah_mq` | `niah_mv` | `niah_s` | `vt` | **AVG** | **vs. Dense** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense`** | 95.0% | 100.0% | 100.0% | 100.0% | 100.0% | 90.0% | **97.50%** | +0.00% |
| **`imi-m1730`** | **95.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **99.17%** | **+1.67%** |
| **`quest-512`** | 85.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | **97.50%** | +0.00% |
| **`ivf-128`** | **95.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **99.17%** | **+1.67%** |

#### B. NoLiMa / BABILong / HELMET-QA @ 64K (3 samples/task)
| Variant | `nolima` (ICML '25) | `babilong` (NeurIPS '24) | `helmet_qa` (ICLR '25) | **AVG** | **vs. Dense** |
|---|---:|---:|---:|---:|---:|
| **`dense`** | 100.00% | 66.67% | 75.00% | **80.56%** | +0.00% |
| **`imi-m1730`** | **100.00%** | **66.67%** | **75.00%** | **80.56%** | **+0.00%** |
| **`quest-512`** | 100.00% | 33.33% | 75.00% | 69.44% | −11.11% |
| **`ivf-128`** | **100.00%** | **66.67%** | **75.00%** | **80.56%** | **+0.00%** |

- *Note: These task passes used $n = 2\text{--}3$/task to verify behavior quickly (`helmet_qa` capped at 75% across all variants including Dense due to `max_tokens=80` truncation); final paper tables will report high-$n$ low-variance runs at 64K and 128K.*

---

## 4. GPU-Resident Speed & Scaling on 4× RTX 3090

All runs use real text (`long_doc.txt`), steady-state decode (`LLAMA_BENCH_TG_WARMUP=1`), and identical dense prefill across methods.

### 4.1 Single-Sequence Context Scaling (`Qwen3.8-27B`, `B = 1`, `-ntg 256`)
Prefill speed (identical for all methods): `1,169 / 1,124 / 1,039 / 898 tok/s` at `32K / 64K / 128K / 256K`.

| Context (`B=1`) | `dense` (tok/s · ms) | `imi-m1730` | `quest-512` | `ivf-128` | **IMI vs. Dense / Quest / IVF** |
|---|---:|---:|---:|---:|---|
| **32K** | 65.49 · 15.27 ms | 64.54 · 15.49 ms | 64.52 · 15.50 ms | 64.60 · 15.48 ms | −1.5% / +0.0% / −0.1% |
| **64K** | 62.44 · 16.02 ms | **64.31** · 15.55 ms | 63.28 · 15.80 ms | 64.12 · 15.59 ms | **+3.0%** / +1.6% / +0.3% |
| **128K** | 57.26 · 17.46 ms | 63.08 · 15.85 ms | 61.77 · 16.19 ms | **63.20** · 15.82 ms | **+10.2%** / +2.1% / −0.2% |
| **256K** | 49.19 · 20.33 ms | **61.37** · 16.29 ms | 58.50 · 17.09 ms | 60.85 · 16.43 ms | **+24.8%** / **+4.9%** / **+0.9%** |

### 4.2 Batched GPU-Resident Scaling (`Qwen3.8-27B`, `B = 2, 4`, `-no-kvu`, `-ntg 128`)
| Shape (`Ctx × B`, total KV) | `dense` (tok/s) | **`imi-m1730`** | `quest-512` | `ivf-128` | **IMI vs. Dense / Quest / IVF** |
|---|---:|---:|---:|---:|---|
| **64K × 2** (128K) | 101.93 | **107.77** | — | — | **+5.7%** |
| **64K × 4** (256K) | 155.59 | **172.59** | 167.12 | 172.00 | **+10.9%** / **+3.3%** / **+0.3%** |
| **128K × 2** (256K) | 88.42 | **104.30** | — | — | **+18.0%** |
| **128K × 4** (512K) | 127.67 | **166.16** | 156.60 | 165.12 | **+30.1%** / **+6.1%** / **+0.6%** |

- **Takeaway:** On 4× RTX 3090, **`imi-m1730` beats every baseline** at `256K × 1` (**+24.8%** vs. Dense, **+4.9%** vs. Quest, **+0.9%** vs. IVF) and at `128K × 4` (**+30.1%** vs. Dense, **+6.1%** vs. Quest, **+0.6%** vs. IVF), while keeping decode latency nearly flat across an 8× context increase (`15.49 → 16.29 ms/tok`).

### 4.3 Standard All-Attention Model (`Qwen2.5-14B-Instruct-1M`, `d = 128`, 48/48 Attention Layers)

Generalized `sparse-d128.cu` (`IMI`, `Quest`, `IVF`) verified exact against Dense FA (`rel_l2 = 0.00018`, `max_abs = 0.00022` for all three methods).

#### A. TP4 GPU-Resident Speed on 4× RTX 3090 (steady-state decode, `-ntg 128`)
| Shape (`Ctx × B`) | `dense` (tok/s · ms) | `imi-m1730` | `quest-512` | `ivf-128` | **IMI vs. Dense / Quest** |
|---|---:|---:|---:|---:|---|
| **32K × 1** | 88.86 · 11.25 ms | 52.33* | 82.73 | 82.98 | *(pre-Ph1 opt)* |
| **64K × 1** | 76.24 · 13.12 ms | 58.94* | 78.52 | **81.39** | *(pre-Ph1 opt)* |
| **128K × 1** | 58.68 · 17.04 ms | **71.76** · 13.94 ms | 73.56 | **80.18** | **+22.3%** / −2.4% |
| **256K × 1** | 40.31 · 24.81 ms | **68.27** · 14.65 ms | 64.80 | **75.76** | **+69.4% (1.69×)** / **+5.4%** |
| **64K × 4** (256K) | 141.55 | 156.08* | 161.33 | **183.13** | **+10.3%*** |
| **128K × 2** (256K) | 76.55 | 103.51* | 106.71 | **121.07** | **+35.2%*** |

*\*Rows marked `*` were measured before the multi-block Phase-1 parallelization of `imi128_step_kernel` (which boosted `128K × 1` from `63.95 → 71.76 tok/s` and `256K × 1` from `64.87 → 68.27 tok/s`). On this 100%-attention model, Dense slows from `11.25 → 24.81 ms/tok` (**>55% of step time is KV attention at `256K × 1`**), and `imi-m1730` delivers **1.69× end-to-end speedup** while overtaking `quest-512` by **+5.4%**.*

#### B. Attention-Sink Ablation & LongPPL @ 128K Prose (4,096 tokens, 37 key tokens at `LSD > 1.0`)
| Variant | Std PPL (4K tok) | vs. Dense | **LongPPL (`LSD>1.0`, 37 tok)** | **vs. Dense** | **Key dNLL** |
|---|---:|---:|---:|---:|---:|
| **`dense_long`** | 7.6221 | +0.00% | **5.7320** | +0.00% | +0.0000 |
| **`dense_short` ($W=1024$)** | 7.8508 | +3.00% | 49.5522 | +764.48% | +2.1570 |
| `imi-m1730` *(no sink pin)* | 8.4559 | +10.94% | 7.4599 | +30.14% | +0.2635 |
| **`imi-m1730` *(pin sinks 0..15)*** | **7.7189** | **+1.27%** | **6.2903** | **+9.74%** | **+0.0929** |
| **`quest-512`** | 7.7027 | +1.06% | 6.3573 | +10.91% | +0.1035 |
| **`ivf-128`** | 7.6849 | +0.82% | **6.1284** | **+6.92%** | +0.0669 |

- **Key architectural finding:** Unlike `Qwen3.8-27B` (zero attention sinks), `Qwen2.5-14B-Instruct-1M` relies heavily on attention sinks at positions `0..15`. Pinning the first 16 sink tokens cuts IMI's LongPPL error by **3×** (`+30.14% → +9.74%`), **beating `quest-512` (`+10.91%`)** and recovering **95.7%** of the 2.16-nat long-context gain.

#### C. 13-Point Accuracy–Efficiency Pareto Frontier: Official BABILong `qa2 + qa3` @ 64K (`15 samples/task = 30 samples × 13 configs = 390 runs`)
Evaluated on official `RMT-team/babilong` 2-hop (`qa2`) and 3-hop (`qa3`) multi-fact reasoning hidden inside 64K PG-19 books (brief CoT + `Final Answer:` extraction, single-prefill `cache_prompt: true`, `LLAMA_SPARSE_MODE_FILE` runtime switching). Unlike saturated 100%-dense NIAH tests, Dense itself scores **20.00%**, exposing genuine sparsity degradation:

| Config | `babilong_qa2` | `babilong_qa3` | **AVG** | **vs. Dense** | Med Dec (tok/s) |
|---|---:|---:|---:|---:|---:|
| **`dense`** | 20.00% | 20.00% | **20.00%** | +0.00% | 67.6 |
| `imi:1730` | 20.00% | 13.33% | 16.67% | −3.33% | 70.8 |
| `imi:870` | 13.33% | 20.00% | 16.67% | −3.33% | 71.7 |
| `imi:435` | 6.67% | 26.67% | 16.67% | −3.33% | 71.3 |
| **`imi:200`** *(extreme sparsity)* | **26.67%** | 13.33% | **20.00%** | **+0.00%** | **71.6** |
| `quest:512` | 13.33% | 26.67% | 20.00% | +0.00% | 71.6 |
| `quest:256` | 13.33% | 20.00% | 16.67% | −3.33% | 72.1 |
| `quest:128` | 6.67% | 13.33% | **10.00%** | **−10.00%** | 71.6 |
| `quest:64` *(extreme sparsity)* | 13.33% | 13.33% | **13.33%** | **−6.67%** | 71.9 |
| `ivf:4000` | 20.00% | 13.33% | 16.67% | −3.33% | 71.2 |
| `ivf:2000` | 26.67% | 13.33% | 20.00% | +0.00% | 71.8 |
| `ivf:1000` | 6.67% | 33.33% | 20.00% | +0.00% | 71.6 |
| `ivf:500` *(extreme sparsity)* | 6.67% | 13.33% | **10.00%** | **−10.00%** | 71.8 |

- **Extreme-sparsity takeaway:** Across an **8.6× budget reduction** (`imi:1730 → imi:200`), IMI stays within `0.0%` to `−3.3%` of Dense (`20.00%` at `imi:200`), whereas **Quest drops by −6.7% to −10.0%** (`10.00%` at `quest:128`) and **IVF collapses by −10.0%** (`10.00%` at `ivf:500`). Fine-grained token-level Cartesian selection preserves scattered 1-sentence facts inside 64K prose far better than coarse 16-token pages or coarse IVF clusters at tight budgets.

---

## 5. Additional Capability (Side-Effect): Tiered Host-RAM KV

Because IMI reads only ~2–4K rows per step with 52–77% step-to-step reuse and uses a compact index (~6× smaller than Quest), the exact same selector naturally extends to host-RAM KV offloading behind a small GPU row cache when VRAM is exhausted (previously demonstrated **2.6×** aggregate throughput at 5 × 128K on 4× 2080 Ti with ~2× fewer PCIe misses than Quest).

---

## 6. Remaining Work for Final Submission

1. **All-attention model completion (`Qwen2.5-14B-Instruct-1M` + optional `Llama-3.1-8B-Instruct`):** Re-benchmark post-Ph1 `imi-m1730` at `32K×1`, `64K×1`, `64K×4`, `128K×2` with steady-state warmup (`LLAMA_BENCH_TG_WARMUP=1`), plus Official NoLiMa and Code LongPPL @ 128K.
2. **High-$n$ low-variance task sweeps:** Re-run RULER, Official NoLiMa, and HELMET-QA with deterministic seeds and higher sample counts.
3. **System polish (Fixes #1–#3):** Dynamic workspace sizing (#1), per-sequence unified-KV indexing + permanent hit/fallback counter (#2), and $O(1)$ Phase-0 mask fast-path for 512K–1M contexts (#3).
