# Research Story & Experiment Plan: Sublinear-Time Sparse Decode Attention with IMI

## 1. Thesis (One-Line Claim)

**An Inverted Multi-Index (IMI) over raw attention keys enables training-free, $O(1)$-in-$N$ sparse decode attention that beats GPU-resident FlashAttention and $O(N)$ sparse selectors (Quest, IVF) in selection scaling, batched kernel speed, and GPU index memory—at near-lossless long-context quality.**

As an additional side-effect, because IMI touches only a compact, temporally reusable subset of rows (~2–4K keys/step) with a tiny index, the exact same selector naturally extends to **tiered host-RAM KV offloading** when GPU VRAM is exhausted.

---

## 2. Problem Statement: Why Decode Attention & Key Selection Matter

During autoregressive LLM decode, each step is memory-bandwidth bound:
- **Model weights** are read **once per step** ($O(1)$ in batch size $B$ and context length $N$).
- **KV cache** reads scale as **$O(B \cdot N)$** in both memory traffic and VRAM footprint.

### Does attention actually take that much time?
We will **measure this directly on our evaluation hardware (4× RTX 3090, 96 GB VRAM, `sm_86`)**—all final reported numbers (kernel latency, decode breakdown, and end-to-end throughput) will come exclusively from this hardware.

The scaling mechanics we are testing:
1. **Kernel-level scaling:** Dense FlashAttention decode latency grows linearly with context length $N$ (and batch size $B$).
2. **End-to-end decode share vs. $(B, N)$:**
   - **Conservative testbed — Qwen3.8-27B (hybrid: only 16 of 64 layers are full attention; 48 are Gated DeltaNet):** at `128K × 1` (6.8 GB weights vs. 2.1 GB KV per GPU), attention is a moderate share of the step; as $B \cdot N$ grows (`256K × 1`, `512K × 1`, `128K × 4–8`, `256K × 4`), KV reads overtake weight reads and dominate decode memory traffic.
   - **Standard all-attention models (100% attention layers):** KV traffic is ~4× larger per token, so attention dominates even at `128K × 1`.
3. **Oracle opportunity:**
   - Exact top-1,000 keys per query match dense perplexity up to 128K (preliminary 2080 Ti check: 5.4998 vs. 5.5064). Attention cost *can* be made independent of $N$—the bottleneck is **finding those keys cheaply**.

---

## 3. Why Prior Methods Fall Short

| Family | Representative Works | Core Limitation |
|---|---|---|
| **Permanent token eviction** | H2O, SnapKV, StreamingLLM, PyramidKV | Unsafe: we measured **12–26%** of "dead" keys (unselected for 64 steps) resurrecting within the next 64 steps. |
| **Page-bound dynamic selection** | **Quest** | Selection scans all $N/16$ pages (**$O(N)$**); large GPU index (~19 MB/seq/layer at 270K, causing OOM on 33K×4); ~2× larger candidate sets. |
| **Key-clustered dynamic selection** | **IVF** (AttentionIndex-style) | Strong per-row accuracy, but centroid routing grows **$O(N)$** (82 → 110 → 178 µs from 64K → 256K for IVF-32). |
| **Code-scan PQ / Graph ANN** | PQCache, CAGRA, PARS | PQCache scans all $N$ codes (**$O(N)$**); GPU graph search (CAGRA) is ~1–1.6 ms/head on Turing (~6× slower than dense FA). |
| **Query-anchored index** | CSAttention, CTkvr, Clustered Attention | Works, but already published; kept as a reference baseline. |

---

## 4. Our Method: Inverted Multi-Index (IMI) for Decode Key Selection

1. **Index structure:** Split each 256-dim key into two 128-dim halves, each with 256 k-means centroids → **65,536 Cartesian cells**, each holding a list of key IDs.
2. **Overflow spilling (`spill128`):** Fixed-capacity cell lists drop 6–14% of keys on concentrated layers; spilling overflow keys into their next-best cell fixes recall at the same memory footprint.
3. **Sublinear selection ($O(1)$ in $N$):**
   - Compute $q_1 \cdot C_1$ and $q_2 \cdot C_2$ (512 dot products, independent of $N$).
   - Score Cartesian cells by $t_1[i] + t_2[j]$ and probe best-first up to $M$ cells (e.g., $M = 1{,}730$ or $870$), plus the recent local window ($W = 1{,}024$).
4. **Preliminary observations (2080 Ti reference only — all final numbers will be re-measured on 4× RTX 3090):**
   - **Flat selection time:** ~92–94 µs from 64K to 256K (vs. linear growth for IVF and Quest).
   - **Kernel & index advantage:** multi-× speedup over dense FA, faster batched kernel than Quest at matched error, and **~6× smaller GPU index** (~3 MB vs. ~19 MB per seq/layer at 270K).
   - **Side-effect (Tiered Host-RAM KV):** With full KV in pinned host RAM + a small GPU row cache, the same IMI selector also enables larger batch capacity with ~2× fewer PCIe misses than Quest.

---

## 5. Experiment Plan (Addressing Advisor/TA Feedback)

All experiments below compare **`Dense`**, **`IMI`**, **`Quest`**, and **`IVF`** inside the **same `llama.cpp` engine** with **identical model weights and prefill**, explicitly reporting **prefill vs. decode ratios** and **workload definitions** `(prompt_len, gen_len, batch_size)`.

### Phase 1 — Long-Context Quality Gate *(Highest Priority)*
Standard PPL averages over all tokens and is dominated by local syntax (which every method gets for free via the local window $W=1{,}024$), as shown in *"What is Wrong with Perplexity for Long-context Language Modeling?"* (ICLR 2025). Before any further speed claims, we verify whether IMI meets the **<1% quality drop** bar on long-range metrics:

| Eval | Contexts | Variants | What it proves |
|---|---|---|---|
| **LongPPL** (ICLR 2025) | 64K, 128K | Dense, Window-only ($W=1024$), IMI ($M=1730/870/435$), Quest, IVF | PPL strictly on high-LSD **"key tokens"** that require distant context beyond $W=1024$ (+ KL divergence vs. Dense on key tokens). |
| **RULER** | 32K, 64K, 128K | Dense, IMI, Quest, IVF | Multi-needle NIAH, multi-query NIAH, Variable Tracking (VT), Aggregation (CWE/FWE), QA. Must hold **<1% drop** vs. Dense. |
| **LongBench** *(follow-up)* | Native lengths | Dense, IMI, Quest, IVF | Real-world multi-doc QA, summarization, and code tasks once RULER passes. |

### Phase 2 — Problem Justification: Decode Time Breakdown (GPU-Resident KV)
Quantify *exactly* how much time KV access / attention takes in decode on **4× RTX 3090 (96 GB VRAM total, 936 GB/s per GPU)**:
- Profile per-step decode breakdown: **weight matmuls / allreduce / DeltaNet / FlashAttention (or IMI selection + sparse FA) / misc**.
- Sweep $(B, N)$ across `32K / 64K / 128K / 256K / 512K` and `B = 1, 2, 4, 8` (4× 3090's 96 GB VRAM fits ~1M tokens of GPU-resident KV without OOMing).
- Report for every cell: **prefill tok/s**, **pure decode tok/s**, **attention % of decode step**, and **end-to-end time** for explicit `(prompt_len, gen_len)` ratios (e.g., 128K + 2K gen, 128K + 8K gen).

### Phase 3 — GPU-KV 3-Axis Selector Comparison
Compare `Dense`, `IMI`, `Quest`, and `IVF` on the three axes required by the TA:
1. **Quality:** LongPPL + RULER score (matched quality operating point).
2. **GPU Memory:** KV cache + selector index VRAM per sequence (dynamic index sizing so Quest doesn't OOM unfairly at short contexts).
3. **Speed:**
   - **Selector & attention kernel scaling:** $N \in \{32\text{K}, 64\text{K}, 128\text{K}, 256\text{K}, 512\text{K}, 1\text{M}\}$ (directly showing IMI's $O(1)$ vs. Quest/IVF's $O(N)$ divergence).
   - **End-to-end GPU-resident decode tok/s:** single & multi-sequence (`128K × 1/2/4`, `256K × 1/2`), after fixing the multi-seq `n_kv > N_MAX` fallback in `imi-decode.cu` and keeping a permanent hit/fallback log counter.

### Phase 4 — Extension: Tiered Host-RAM KV (Additional Side-Effect)
Show in a concise extension section that when $B \cdot N$ exceeds GPU VRAM, the **exact same IMI selector** enables host-RAM KV + GPU row cache:
- Compare `Dense (GPU-capped max batch)` vs. `IMI (Tiered)` vs. `Quest (Tiered)` on max concurrent sequences, GPU VRAM/seq, PCIe miss volume, prefill staging overhead, and aggregate decode tok/s.

---

## 6. Target Hardware Notes: 4× RTX 3090 (Ampere, `sm_86`)

Moving the primary evaluation to a **4× RTX 3090** instance (24 GB GDDR6X × 4 = **96 GB VRAM**, 936 GB/s per GPU) directly strengthens Phases 1–3:
- **Fits ~1M tokens of GPU-resident KV** (`512K–1M × 1`, `256K × 4`, or `128K × 8` all in VRAM after 27 GB weights), letting us measure true GPU-resident batched sparse speedups and $O(1)$ vs. $O(N)$ scaling without hitting the 11 GB VRAM cliff.
- **Ampere (`sm_86`)** gives zero Blackwell toolchain friction and fast 936 GB/s bandwidth for RULER/LongPPL sweeps.
- **Build checklist for `sm_86`:**
  - Compile `llama.cpp` and `imi-lib` / `quest-lib` / `ivf-lib` with `-DCMAKE_CUDA_ARCHITECTURES=86`.
  - Verify whether `imi-decode.cu` per-sequence indexing (`n_kv > N_MAX` fix) and permanent hit/fallback logging are applied before running multi-seq grids.
  - Re-measure the Dense FA baseline on `sm_86` (do not reuse Turing 2080 Ti µs numbers).
