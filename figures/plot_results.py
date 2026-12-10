#!/usr/bin/env python3
"""Generate publication-quality summary figures for the IMI Sparse Decode Attention report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

COLORS = {
    "dense": "#555555",
    "imi":   "#D62728",
    "quest": "#1F77B4",
    "ivf":   "#2CA02C",
}

# ============================================================================
# Figure 2: 3-Model Speed Scaling & CUDA Op Breakdown
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=180)

# Panel A: Qwen2.5-14B-1M B=1 latency scaling (32K -> 256K, unified Fixes #1-#4 backend)
ax = axes[0]
ctxs = [32, 64, 128, 256]
ax.plot(ctxs, [12.43, 14.38, 19.52, 26.97], "o-", color=COLORS["dense"], lw=2.2, label="Dense FA")
ax.plot(ctxs, [14.68, 15.25, 16.29, 17.77], "s--", color=COLORS["quest"], lw=1.8, label="Quest-512 (O(N))")
ax.plot(ctxs, [14.18, 14.52, 14.83, 16.52], "^--", color=COLORS["ivf"], lw=1.8, label="IVF-128 (O(N))")
ax.plot(ctxs, [15.76, 15.51, 16.15, 17.47], "D-", color=COLORS["imi"], lw=2.6, ms=6.5, label="IMI-m1730 (O(1))")
ax.annotate("1.54× faster\nthan Dense", xy=(256, 17.47), xytext=(172, 21.8),
            arrowprops=dict(arrowstyle="->", color=COLORS["imi"], lw=1.5),
            fontsize=9.5, fontweight="bold", color=COLORS["imi"])
ax.set_title("A. Qwen2.5-14B-1M (B=1 Latency)", fontweight="bold")
ax.set_xlabel("Context Length (K tokens)")
ax.set_ylabel("Decode Latency (ms / tok, lower is better)")
ax.set_xticks(ctxs)
ax.set_xticklabels(["32K", "64K", "128K", "256K"])
ax.set_ylim(10, 29.5)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

# Panel B: Batched Throughput across all 3 models (peak total KV shapes)
ax = axes[1]
groups = ["Qwen3.8-27B\n128K×4 (512K KV)", "Qwen2.5-14B-1M\n64K×4 (256K KV)", "Llama-3.1-8B\n128K×4 (512K KV)"]
dense_v = [127.67, 111.65, 149.10]
quest_v = [156.60, 126.09, 250.73]
ivf_v   = [165.12, 139.48, 285.16]
imi_v   = [166.16, 133.98, 293.29]

x = np.arange(len(groups))
w = 0.19
ax.bar(x - 1.5*w, dense_v, w, color=COLORS["dense"], label="Dense FA")
ax.bar(x - 0.5*w, quest_v, w, color=COLORS["quest"], label="Quest-512")
ax.bar(x + 0.5*w, ivf_v,   w, color=COLORS["ivf"],   label="IVF-128")
bars = ax.bar(x + 1.5*w, imi_v, w, color=COLORS["imi"], label="IMI-m1730")
gains = ["+30.1%", "+20.0%", "+96.7%\n(1.97×)"]
for bar, g in zip(bars, gains):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4, g,
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COLORS["imi"])
ax.set_title("B. Batched GPU-KV Throughput (3 Families)", fontweight="bold")
ax.set_ylabel("Aggregate Decode Throughput (tok/s)")
ax.set_xticks(x)
ax.set_xticklabels(groups, fontsize=8.5)
ax.set_ylim(0, 345)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

# Panel C: CUDA-Event GPU Decode Compute Share (Dense)
ax = axes[2]
labels = ["Llama-3.1-8B\n128K × 1", "Qwen2.5-14B-1M\n128K × 1", "Qwen2.5-14B-1M\n256K × 1"]
attn_pct = [73.0, 77.7, 86.3]
mm_pct   = [26.9, 22.1, 13.6]
x2 = np.arange(len(labels))
ax.bar(x2, mm_pct, 0.52, color="#888888", label="MUL_MAT (Weights)")
ax.bar(x2, attn_pct, 0.52, bottom=mm_pct, color=COLORS["imi"], alpha=0.88, label="FLASH_ATTN_EXT (KV Cache)")
for i, a in enumerate(attn_pct):
    ax.text(i, mm_pct[i] + a/2, f"{a:.1f}%\nKV Attn", ha="center", va="center",
            color="white", fontweight="bold", fontsize=9.5)
ax.set_title("C. Dense GPU Decode Compute Breakdown", fontweight="bold")
ax.set_ylabel("Share of GPU Kernel Time (%)")
ax.set_xticks(x2)
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0, 108)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

fig.tight_layout()
fig.savefig("figures/speed_and_breakdown.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# ============================================================================
# Figure 3: 60-Sample Official BABILong 64K Pareto Frontier (Qwen2.5-14B-1M)
# ============================================================================
fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=180)
# Approx % of 64K KV attended (window 1024 + selected rows)
# Dense = 100%; IMI m=1730/870/435/200 -> ~6.5%, 4.1%, 2.8%, 2.1%
# Quest p=512/256/128/64 -> ~14%, 8%, 4.8%, 3.2%
# IVF r=4000/2000/1000/500 -> ~8%, 4.8%, 3.2%, 2.4%
imi_kv   = [6.5, 4.1, 2.8, 2.1]
imi_acc  = [20.00, 20.00, 16.67, 25.00]
quest_kv = [14.0, 8.0, 4.8, 3.2]
quest_acc= [20.00, 20.00, 20.00, 18.33]
ivf_kv   = [8.0, 4.8, 3.2, 2.4]
ivf_acc  = [16.67, 26.67, 23.33, 18.33]

ax.axhline(20.00, color=COLORS["dense"], ls=":", lw=1.8, label="Dense FA (100% KV): 20.0%")
ax.plot(imi_kv, imi_acc, "D-", color=COLORS["imi"], lw=2.4, ms=7, label="IMI (M=1730 → 200)")
ax.plot(quest_kv, quest_acc, "s--", color=COLORS["quest"], lw=1.8, ms=6, label="Quest (P=512 → 64)")
ax.plot(ivf_kv, ivf_acc, "^--", color=COLORS["ivf"], lw=1.8, ms=6, label="IVF (R=4000 → 500)")

ax.annotate("IMI:200 (25.0%)\nbeats Quest:64 & IVF:500", xy=(2.1, 25.0), xytext=(4.2, 26.2),
            arrowprops=dict(arrowstyle="->", color=COLORS["imi"], lw=1.5),
            fontsize=9, fontweight="bold", color=COLORS["imi"])
ax.set_xscale("log")
ax.set_xticks([2, 3, 5, 8, 15])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Approximate KV Cache Attended per Decode Step (% of 64K, log scale)")
ax.set_ylabel("Official BABILong qa2+qa3 Accuracy (%)")
ax.set_title("Official BABILong (qa2+qa3 @ 64K, 60 samples = 780 runs, Qwen2.5-14B-1M)", fontweight="bold")
ax.set_ylim(13, 30)
ax.legend(frameon=False, fontsize=9, loc="lower right")

fig.tight_layout()
fig.savefig("figures/pareto_babilong_64k.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# ============================================================================
# Figure 4: 3-Model LongPPL Recovery + GPU Index Memory (32K -> 1M)
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=180)

# Panel A: LongPPL Gain Recovery (% of Dense-Long vs Dense-Short dNLL recovered)
ax = axes[0]
models = ["Qwen3.8-27B\n128K Code", "Qwen3.8-27B\n256K Prose", "Qwen2.5-14B\n128K Prose", "Llama-3.1-8B\n128K Prose"]
imi_rec   = [99.99, 98.6, 95.7, 92.9]
quest_rec = [100.0, 98.8, 95.2, 99.7]
ivf_rec   = [99.8, 100.0, 96.9, 95.5]
x = np.arange(len(models))
w = 0.25
ax.bar(x - w, quest_rec, w, color=COLORS["quest"], label="Quest-512")
ax.bar(x,     ivf_rec,   w, color=COLORS["ivf"],   label="IVF-128")
bars = ax.bar(x + w, imi_rec, w, color=COLORS["imi"], label="IMI-m1730 (pin sinks)")
for bar, v in zip(bars, imi_rec):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color=COLORS["imi"])
ax.set_title("A. LongPPL Gain Recovery (ICLR '25, 4K tok)", fontweight="bold")
ax.set_ylabel("Long-Context dNLL Recovered (%)")
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=8.8)
ax.set_ylim(85, 103.5)
ax.legend(frameon=False, fontsize=8.5, loc="lower left")

# Panel B: GPU Index Memory Overhead per Layer (32K -> 1024K, H_kv=2 on TP4)
ax = axes[1]
ns = [32, 64, 128, 256, 512, 1024]
imi_mb   = [4.6, 5.3, 6.8, 9.8, 15.8, 27.8]
quest_mb = [4.5, 6.9, 11.8, 21.5, 41.0, 80.0]
ax.plot(ns, quest_mb, "s--", color=COLORS["quest"], lw=2.2, ms=6.5, label="Quest-512 Index")
ax.plot(ns, imi_mb,   "D-",  color=COLORS["imi"],   lw=2.6, ms=6.5, label="IMI-m1730 Index")
ax.annotate("2.9× smaller\nat 1M tokens\n(27.8 vs 80.0 MB)", xy=(1024, 27.8), xytext=(560, 52),
            arrowprops=dict(arrowstyle="->", color=COLORS["imi"], lw=1.5),
            fontsize=9, fontweight="bold", color=COLORS["imi"])
ax.set_title("B. GPU Index Memory Scaling (32K → 1M)", fontweight="bold")
ax.set_xlabel("Context Length (K tokens)")
ax.set_ylabel("Index VRAM per Layer on TP4 GPU (MB)")
ax.set_xticks(ns)
ax.set_xticklabels(["32K", "64K", "128K", "256K", "512K", "1M"])
ax.set_ylim(0, 88)
ax.legend(frameon=False, fontsize=9, loc="upper left")

fig.tight_layout()
fig.savefig("figures/longppl_and_memory.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print("Generated all figures cleanly!")
