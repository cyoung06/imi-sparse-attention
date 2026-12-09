#!/usr/bin/env python3
"""
Generate a clean N x N colored-block diagram comparing attention patterns:
  1. Dense Causal Attention
  2. Sliding Window Only (W)
  3. Quest (Page-level Top-K_p + Window, O(N) page scan)
  4. IMI (Ours: Token-level Top-M Cartesian Cells + Window, O(1) selection)

Outputs:
  figures/attention_patterns.png
  figures/attention_patterns.svg
"""

import os
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Grid dimensions (visual N x N block matrix)
N = 32
N_PREFILL = 18   # rows 0..17 are prefill (dense causal)
W = 5            # local recent window during decode
PAGE = 4         # Quest page size (visualized as 4-token blocks)

# Color codes:
# 0 = masked (future / causal upper triangle) -> light gray
# 1 = skipped (past key not attended in decode) -> white / very faint gray
# 2 = dense prefill (lower triangle, rows < N_PREFILL) -> soft slate blue
# 3 = local window W during decode -> deep navy
# 4 = Quest selected page tokens -> warm amber/orange
# 5 = IMI selected token-level keys -> vibrant teal/emerald
# 6 = dense decode attended -> steel blue

CMAP = ListedColormap([
    "#EAECEF",  # 0: causal masked (j > i)
    "#FFFFFF",  # 1: unattended past key
    "#A8C5E8",  # 2: prefill (dense causal)
    "#1E3A5F",  # 3: decode local window W
    "#F59E0B",  # 4: Quest page-selected keys (contiguous blocks)
    "#10B981",  # 5: IMI token-selected keys (fine-grained cells)
    "#3B82F6",  # 6: dense decode attended
])


def base_grid():
    g = np.zeros((N, N), dtype=int)
    for i in range(N):
        for j in range(N):
            if j > i:
                g[i, j] = 0
            elif i < N_PREFILL:
                g[i, j] = 2
            else:
                g[i, j] = 1
    return g


def make_dense():
    g = base_grid()
    for i in range(N_PREFILL, N):
        for j in range(i + 1):
            g[i, j] = 6
    return g


def make_window():
    g = base_grid()
    for i in range(N_PREFILL, N):
        for j in range(max(0, i - W + 1), i + 1):
            g[i, j] = 3
    return g


def make_quest():
    rng = random.Random(42)
    g = base_grid()
    # Persistent "hot" pages + slight step-to-step churn (realistic decode locality)
    hot_pages = [0, 2]
    for i in range(N_PREFILL, N):
        w_start = max(0, i - W + 1)
        # Local window
        for j in range(w_start, i + 1):
            g[i, j] = 3
        # Pick 2 whole pages (contiguous PAGE-token blocks) from indexed past
        max_page = w_start // PAGE
        if max_page > 0:
            chosen = list(hot_pages)
            if i % 3 == 0 and max_page > 3:
                chosen[1] = rng.choice([1, 2, 3])
            for p in chosen:
                if p < max_page:
                    for j in range(p * PAGE, min(w_start, (p + 1) * PAGE)):
                        g[i, j] = 4
    return g


def make_imi():
    rng = random.Random(7)
    g = base_grid()
    # Core salient semantic keys (scattered across context, high temporal reuse ~65%)
    core_keys = [1, 3, 7, 10, 14]
    for i in range(N_PREFILL, N):
        w_start = max(0, i - W + 1)
        for j in range(w_start, i + 1):
            g[i, j] = 3
        # Keep ~70% of core keys + 1-2 query-specific keys (token-level, no page bloat!)
        active = [k for k in core_keys if k < w_start]
        extra_pool = [k for k in range(w_start) if k not in active]
        if extra_pool:
            active = active + rng.sample(extra_pool, min(2, len(extra_pool)))
        for k in active:
            g[i, k] = 5
    return g


def draw_panel(ax, grid, title, subtitle):
    ax.imshow(grid, cmap=CMAP, vmin=0, vmax=6, interpolation="nearest", aspect="equal")

    # Crisp cell gridlines
    ax.set_xticks(np.arange(-0.5, N, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
    ax.grid(which="minor", color="#D1D5DB", linestyle="-", linewidth=0.45)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Prefill / Decode divider line
    ax.axhline(N_PREFILL - 0.5, color="#DC2626", linestyle="--", linewidth=1.4)

    # Clean axis ticks
    ax.set_xticks([0, N // 2 - 1, N - 1])
    ax.set_xticklabels(["0", "N/2", "N"], fontsize=8.5)
    ax.set_yticks([N_PREFILL // 2, (N_PREFILL + N) // 2])
    ax.set_yticklabels(["Prefill\n(Dense)", "Decode\n(Step t)"], fontsize=8.5)
    ax.set_xlabel("Key position (j)", fontsize=9, labelpad=4)
    ax.set_title(f"{title}\n{subtitle}", fontsize=10, fontweight="bold", pad=8)

    for spine in ax.spines.values():
        spine.set_edgecolor("#4B5563")
        spine.set_linewidth(0.9)


def main():
    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.5), dpi=220)
    fig.patch.set_facecolor("white")

    panels = [
        (make_dense(),  "Dense Attention",       "O(N) KV reads / step"),
        (make_window(), "Sliding Window Only",   "O(W) — misses distant keys"),
        (make_quest(),  "Quest (Page-Level)",    "O(N) page scan · coarse blocks"),
        (make_imi(),    "IMI (Ours, Token-Level)", "O(1) cell probe · exact keys"),
    ]

    for idx, (grid, title, sub) in enumerate(panels):
        draw_panel(axes[idx], grid, title, sub)
        if idx > 0:
            axes[idx].set_yticklabels([])

    legend_items = [
        Patch(facecolor="#A8C5E8", edgecolor="#9CA3AF", label="Prefill (Dense Causal)"),
        Patch(facecolor="#3B82F6", edgecolor="#9CA3AF", label="Decode: Dense All-Keys"),
        Patch(facecolor="#1E3A5F", edgecolor="#9CA3AF", label="Decode: Local Window (W)"),
        Patch(facecolor="#F59E0B", edgecolor="#9CA3AF", label="Decode: Quest Page Blocks"),
        Patch(facecolor="#10B981", edgecolor="#9CA3AF", label="Decode: IMI Token Keys (Top-M Cells)"),
        Patch(facecolor="#FFFFFF", edgecolor="#9CA3AF", label="Skipped Past Keys"),
        Patch(facecolor="#EAECEF", edgecolor="#9CA3AF", label="Causal Mask (j > i)"),
    ]
    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#F9FAFB",
        edgecolor="#D1D5DB",
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.02),
    )

    plt.tight_layout(rect=[0, 0.11, 1, 1])
    plt.savefig("figures/attention_patterns.png", dpi=220, bbox_inches="tight")
    plt.savefig("figures/attention_patterns.svg", bbox_inches="tight")
    print("Saved figures/attention_patterns.png and figures/attention_patterns.svg")


if __name__ == "__main__":
    main()
