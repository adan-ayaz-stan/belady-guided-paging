"""4-way publication-grade matplotlib visualization generator (SPEC-005 § 4).

Reads structured JSON results from results/raw/ and emits both 300 DPI PNG and
vector PDF figures into results/figures/ using the Okabe-Ito colorblind-safe palette.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

# Okabe-Ito colorblind-safe style map (SPEC-005 § 4.1)
POLICY_STYLE: Dict[str, Dict[str, Any]] = {
    "fifo": {
        "label": "FIFO",
        "color": "#999999",
        "ls": "--",
        "marker": "s",
        "lw": 1.6,
    },
    "clock": {
        "label": "CLOCK",
        "color": "#E69F00",
        "ls": "-.",
        "marker": "^",
        "lw": 1.7,
    },
    "lru": {
        "label": "LRU",
        "color": "#0072B2",
        "ls": "-",
        "marker": "o",
        "lw": 1.9,
    },
    "ai_linear": {
        "label": "AI-Linear (Q16.16)",
        "color": "#D55E00",
        "ls": "-",
        "marker": "D",
        "lw": 2.4,
    },
    "ai_tree": {
        "label": "AI-Tree (Fallback)",
        "color": "#CC79A7",
        "ls": ":",
        "marker": "v",
        "lw": 1.9,
    },
    "belady": {
        "label": "Belady MIN (Oracle)",
        "color": "#009E73",
        "ls": "-",
        "marker": "*",
        "lw": 2.4,
    },
}

WORKLOAD_TITLES: Dict[str, str] = {
    "scan_polluted": "Workload 1: Scan-Polluted Working Set",
    "strided_matrix": "Workload 2: Strided Matrix & Loops",
    "multiproc_mixed": "Workload 3: Multi-Process Mixed Trace",
    "uniform_random": "Workload 4: Uniform Random (Control)",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_capacity_sweep(exp1: Dict[str, Any], fig_dir: Path) -> None:
    """Fig. 1: 2x2 small-multiples Hit Rate (%) across frame capacities F=64..512 (+/- 1 SD)."""
    frames = exp1["frames"]
    workloads = exp1["workloads"]
    policies = exp1["policies"]

    lookup = {
        (r["workload"], r["frames"], r["policy"]): r
        for r in exp1["summary"]
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    axes_flat = axes.ravel()

    for ax, wl in zip(axes_flat, workloads):
        for pol in policies:
            st = POLICY_STYLE[pol]
            means = np.array([lookup[(wl, f, pol)]["hit_rate_pct_mean"] for f in frames], dtype=float)
            stds = np.array([lookup[(wl, f, pol)]["hit_rate_pct_std"] for f in frames], dtype=float)
            ax.plot(
                frames,
                means,
                label=st["label"],
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                linewidth=st["lw"],
                markersize=5.5,
            )
            ax.fill_between(frames, means - stds, means + stds, color=st["color"], alpha=0.12)

        ax.set_title(WORKLOAD_TITLES.get(wl, wl))
        ax.set_ylabel("Hit Rate (%)")
        ax.set_xticks(frames)
        ax.grid(True, axis="y", alpha=0.3)

    axes[1, 0].set_xlabel("Physical RAM Frames (F)")
    axes[1, 1].set_xlabel("Physical RAM Frames (F)")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.suptitle(
        "Hit Rate Across Physical Frame Capacities (Mean ± 1 SD across 5 Held-Out Test Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.05,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig1_faults_capacity_sweep")


def plot_fig2_gap_closed(
    exp1: Dict[str, Any],
    exp3: Optional[Dict[str, Any]],
    fig_dir: Path,
) -> None:
    """Fig. 2: Grouped bar chart of LRU-to-Oracle Gap Closed (%) at F=256."""
    lookup = {
        (r["workload"], r["frames"], r["policy"]): r
        for r in exp1["summary"]
    }

    categories = [
        ("Scan-Polluted\n(W1)", "scan_polluted", False),
        ("Strided Matrix\n(W2)", "strided_matrix", False),
        ("Multi-Proc Mixed\n(W3)", "multiproc_mixed", False),
        ("Uniform Random\n(Control)", "uniform_random", False),
    ]
    if exp3 is not None and "scan_polluted" in exp3.get("results_by_workload", {}):
        categories.append(("Scan-Polluted\n(Unseen PCs)", "scan_polluted", True))

    bar_policies = ["clock", "ai_linear", "ai_tree"]
    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    ax.axhline(0.0, color="#0072B2", linestyle="--", linewidth=1.2, label="LRU Baseline (0%)")
    ax.axhline(100.0, color="#009E73", linestyle="--", linewidth=1.2, label="Belady MIN Oracle (100%)")

    for idx, pol in enumerate(bar_policies):
        st = POLICY_STYLE[pol]
        vals: List[float] = []
        errs: List[float] = []
        for _lbl, wl, is_shifted in categories:
            if not is_shifted:
                r = lookup[(wl, 256, pol)]
                vals.append(float(r["gap_closed_pct_mean"] or 0.0))
                errs.append(float(r["gap_closed_pct_std"] or 0.0))
            else:
                res_list = exp3["results_by_workload"][wl]["results"]
                by_p = {it["policy"]: it["page_faults"] for it in res_list}
                denom = by_p["lru"] - by_p["belady"]
                gc = 100.0 * (by_p["lru"] - by_p[pol]) / denom if denom > 0 else 0.0
                vals.append(gc)
                errs.append(0.0)

        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            yerr=errs,
            capsize=3,
            label=st["label"],
            color=st["color"],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, v, e in zip(bars, vals, errs):
            if v >= 0:
                y_pos = v + e + 2.2
                va = "bottom"
            else:
                y_pos = v - e - 2.2
                va = "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{v:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in categories])
    ax.set_ylabel("LRU-to-Oracle Gap Closed (%)")
    ax.set_ylim(-26, 114)
    ax.set_title(
        "LRU-to-Oracle Gap Closed at F = 256 Frames (Including Neutral Random Control)",
        pad=28,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=5,
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_gap_closed_summary")


def plot_fig3_multiproc_ipc(exp2: Dict[str, Any], fig_dir: Path) -> None:
    """Fig. 3: Multi-Process Workload 3 per-PID breakdown & Global vs Local-Equal allocation (F=256)."""
    global_256 = {
        r["policy"]: r for r in exp2["replays"]["global"]["256"]["results"]
    }
    local_256 = {
        r["policy"]: r for r in exp2["replays"]["local_equal"]["256"]["results"]
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Panel (a): Per-PID page faults under Global allocation (LRU vs AI-Linear vs Belady MIN)
    pid_labels = [
        "PID 0\nHot DB\n(30%)",
        "PID 1\nBulk Scan\n(30%)",
        "PID 2\nStrided Mat.\n(25%)",
        "PID 3\nPhase Shift\n(15%)",
    ]
    x_pid = np.arange(4)
    w_pid = 0.25
    for idx, pol in enumerate(("lru", "ai_linear", "belady")):
        st = POLICY_STYLE[pol]
        per_pid = {p["pid"]: p["page_faults"] / 1000.0 for p in global_256[pol]["per_pid_stats"]}
        vals = [per_pid.get(pid, 0.0) for pid in range(4)]
        ax1.bar(
            x_pid + (idx - 1) * w_pid,
            vals,
            w_pid,
            label=st["label"],
            color=st["color"],
            edgecolor="white",
        )
    ax1.set_xticks(x_pid)
    ax1.set_xticklabels(pid_labels)
    ax1.set_ylabel("Page Faults (Thousands)")
    ax1.set_title("(a) Per-Process Faults (Global Allocation, F = 256)")
    ax1.legend(frameon=True, facecolor="white")

    # Panel (b): Global vs Local-Equal Total Faults across all 6 policies
    pols = ["fifo", "clock", "lru", "ai_linear", "ai_tree", "belady"]
    x_pol = np.arange(len(pols))
    w_alloc = 0.36
    g_vals = [global_256[p]["page_faults"] / 1000.0 for p in pols]
    l_vals = [local_256[p]["page_faults"] / 1000.0 for p in pols]

    ax2.bar(x_pol - w_alloc / 2, g_vals, w_alloc, label="Global Allocation", color="#0072B2")
    ax2.bar(x_pol + w_alloc / 2, l_vals, w_alloc, label="Local-Equal (64 frames/PID)", color="#E69F00")
    ax2.set_xticks(x_pol)
    ax2.set_xticklabels([POLICY_STYLE[p]["label"].split(" ")[0] for p in pols], rotation=12)
    ax2.set_ylabel("Total Page Faults (Thousands)")
    ax2.set_ylim(0, max(g_vals + l_vals) * 1.24)
    ax2.set_title("(b) Global vs. Local-Equal Allocation (Realized SHM Trace)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.suptitle(
        "Workload 3: Live POSIX Shared Memory & Multi-Process Evaluation (F = 256)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_multiproc_ipc_breakdown")


def plot_fig4_latency_and_overhead(
    latency: Dict[str, Any],
    exp1: Dict[str, Any],
    fig_dir: Path,
) -> None:
    """Fig. 4: Pure C inference latency percentiles + end-to-end simulator throughput."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel (a): Pure C latency percentiles (log scale in microseconds to show >150x SLA headroom cleanly)
    metrics = ["p50_us", "p95_us", "p99_us"]
    m_labels = ["Median (p50)", "95th Pct (p95)", "99th Pct (p99)"]
    x_m = np.arange(len(metrics))
    w_m = 0.34

    lin_b = latency["backends"]["ai_linear"]
    tree_b = latency["backends"]["ai_tree"]
    lin_vals = [lin_b[k] for k in metrics]
    tree_vals = [tree_b[k] for k in metrics]

    b1 = ax1.bar(
        x_m - w_m / 2,
        lin_vals,
        w_m,
        label=f"AI-Linear Q16.16 ({lin_b['footprint_bytes']} B)",
        color=POLICY_STYLE["ai_linear"]["color"],
    )
    b2 = ax1.bar(
        x_m + w_m / 2,
        tree_vals,
        w_m,
        label=f"AI-Tree If-Else (~{tree_b['footprint_bytes']} B)",
        color=POLICY_STYLE["ai_tree"]["color"],
    )
    ax1.set_yscale("log")
    ax1.axhline(0.50, color="#CC0000", linestyle="--", linewidth=1.3, label="p50 SLA Limit (0.50 μs)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.18,
                f"{h * 1000.0:.1f} ns",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax1.set_xticks(x_m)
    ax1.set_xticklabels(m_labels)
    ax1.set_ylabel("C Prediction Latency (μs, log scale)")
    ax1.set_ylim(0.001, 2.5)
    ax1.set_title("(a) Pure C17 Inference Latency (Zero Python Runtime)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.3)

    # Panel (b): Simulator throughput across all 6 policies (Scan-Polluted F=256)
    lookup = {
        r["policy"]: r
        for r in exp1["summary"]
        if r["workload"] == "scan_polluted" and r["frames"] == 256
    }
    pols = ["fifo", "clock", "lru", "ai_linear", "ai_tree", "belady"]
    t_vals = [lookup[p]["throughput_m_per_sec_mean"] for p in pols]
    t_errs = [lookup[p]["throughput_m_per_sec_std"] for p in pols]
    colors = [POLICY_STYLE[p]["color"] for p in pols]

    bars = ax2.bar(
        np.arange(len(pols)),
        t_vals,
        yerr=t_errs,
        capsize=3,
        color=colors,
        edgecolor="white",
    )
    ax2.axhline(1.0, color="#333333", linestyle=":", linewidth=1.2, label="Throughput SLA (1.0 M/s)")
    for bar, v in zip(bars, t_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.8,
            f"{v:.1f}M",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax2.set_xticks(np.arange(len(pols)))
    ax2.set_xticklabels([POLICY_STYLE[p]["label"].split(" ")[0] for p in pols], rotation=12)
    ax2.set_ylabel("Simulation Throughput (Million Accesses / sec)")
    ax2.set_ylim(0, max(t_vals) * 1.22)
    ax2.set_title("(b) End-to-End C++ Simulator Throughput (500k Trace)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.suptitle(
        "Systems Overhead: Sub-Microsecond C Inference & High-Throughput Simulation",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_latency_and_overhead")


def plot_fig0_architecture(fig_dir: Path) -> None:
    """Fig. 0: Clean system architecture diagram separating offline Python ML from user-space C/C++ OS simulator."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    # Background zone boxes (generous middle corridor y=21.5..33.0 for clean bridge labels)
    offline_bg = FancyBboxPatch(
        (1.5, 33.5), 97.0, 20.0, boxstyle="round,pad=0.5,rounding_size=1.2",
        facecolor="#F0F5FA", edgecolor="#2C5282", linewidth=1.4, linestyle="--"
    )
    online_bg = FancyBboxPatch(
        (1.5, 1.5), 97.0, 20.0, boxstyle="round,pad=0.5,rounding_size=1.2",
        facecolor="#FFF8F0", edgecolor="#D55E00", linewidth=1.4
    )
    ax.add_patch(offline_bg)
    ax.add_patch(online_bg)

    ax.text(3.2, 51.4, "OFFLINE PIPELINE (Python 3 in local uv venv — Training & Code Generation Only)",
            fontsize=9.3, fontweight="bold", color="#1B365D", va="center")
    ax.text(3.2, 19.6, "ONLINE USER-SPACE RUNTIME",
            fontsize=9.3, fontweight="bold", color="#9C4221", va="center")
    ax.text(40.0, 19.6, "(Pure C/C++17 on Ubuntu — Zero Python Runtime Dependency)",
            fontsize=8.6, fontweight="bold", color="#9C4221", va="center")

    def draw_box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.4,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=1.3
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#1A202C")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=7.4, color="#4A5568")

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#2D3748", lw: float = 1.4) -> None:
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.5",
            color=color, linewidth=lw, mutation_scale=1.0
        )
        ax.add_patch(arr)

    # Offline boxes (y=36.5..48.0)
    draw_box(3.5, 36.5, 19.5, 11.5, "Workloads & Capture", "belady-tracegen (4 workloads)\n+ Valgrind / Real Probe", "#FFFFFF", "#2C5282")
    draw_box(27.0, 36.5, 16.5, 11.5, "Canonical .btrace", "64B Header + 32B Records\nDisjoint Train/Val/Test", "#FFFFFF", "#2C5282")
    draw_box(47.5, 36.5, 22.0, 11.5, "Belady MIN Labeler", "Exact Offline Oracle\nHindsight Labels (0/1)", "#FFFFFF", "#009E73")
    draw_box(73.5, 36.5, 23.0, 11.5, "Model Trainer & Export", "Logistic Reg (Q16.16)\n+ Decision Tree Fallback", "#FFFFFF", "#2C5282")

    draw_arrow(23.4, 42.2, 26.6, 42.2)
    draw_arrow(43.9, 42.2, 47.1, 42.2)
    draw_arrow(69.9, 42.2, 73.1, 42.2)

    # Export bridge arrow (Offline -> Online C Headers)
    draw_arrow(87.2, 36.0, 87.2, 16.8, color="#D55E00", lw=1.8)
    ax.text(85.8, 27.4, "Compile-Time C17 Headers\npredictor_weights.h (1,956 B)\npredictor_tree.h (if-else)",
            ha="right", va="center", fontsize=7.5, fontweight="bold", color="#9C4221",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D55E00", lw=0.9))

    # Trace bridge arrow (.btrace -> Online Simulator)
    draw_arrow(35.2, 36.0, 35.2, 16.8, color="#2C5282", lw=1.5)
    ax.text(36.5, 27.4, "mmap() Test Traces", ha="left", va="center", fontsize=7.6, color="#1B365D",
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#2C5282", lw=0.8))

    # Online boxes (y=4.5..16.3)
    draw_box(3.5, 4.5, 21.5, 11.8, "Concurrent Producers", "pthreads or fork() (4 PIDs)\nPOSIX shm_open / mmap Ring", "#FFFFFF", "#D55E00")
    draw_box(29.0, 4.5, 22.0, 11.8, "User-Space VM Simulator", "Demand Paging, Page/Frame\nTables, Global/Local Alloc", "#FFFFFF", "#D55E00")
    draw_box(55.0, 4.5, 19.5, 11.8, "Replacement Policies", "FIFO | CLOCK | LRU | MIN\nAI 8-Level RRIP-Inspired", "#FFFFFF", "#0072B2")
    draw_box(78.0, 4.5, 18.5, 11.8, "Native C17 Predictor", "FeatureTracker (O(1))\nQ16.16 (~3.1 ns) / Tree", "#FFFFFF", "#D55E00")

    draw_arrow(25.4, 10.4, 28.6, 10.4)
    draw_arrow(51.4, 10.4, 54.6, 10.4)
    draw_arrow(74.9, 12.0, 77.6, 12.0, color="#D55E00")
    draw_arrow(77.6, 8.8, 74.9, 8.8, color="#D55E00")

    ax.set_title("System Architecture: Offline Belady Training to Zero-Runtime User-Space C/C++ Simulator",
                 fontsize=11.5, fontweight="bold", color="#1B365D", pad=6)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig0_architecture")


def plot_fig5_overhead_and_ablation(
    breakdown: Dict[str, Any],
    ablation: Dict[str, Any],
    fig_dir: Path,
) -> None:
    """Fig. 5: (a) 4-stage per-access latency breakdown; (b) Feature importance & unseen-PC analysis."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Panel (a): Stacked isolated stage breakdown + actual end-to-end wall-time diamond markers
    pol_labels = ["LRU\n(Baseline)", "AI-Linear\n(Q16.16)", "AI-Tree\n(Fallback)"]
    x = np.arange(3)
    w = 0.46

    base_ns = np.array([
        breakdown["lru"]["base_vm_and_policy_ns"],
        breakdown["ai_linear"]["base_vm_engine_ns"],
        breakdown["ai_tree"]["base_vm_engine_ns"],
    ])
    feat_ns = np.array([
        0.0,
        breakdown["ai_linear"]["feature_extraction_ns"],
        breakdown["ai_tree"]["feature_extraction_ns"],
    ])
    inf_ns = np.array([
        0.0,
        breakdown["ai_linear"]["pure_c_inference_ns"],
        breakdown["ai_tree"]["pure_c_inference_ns"],
    ])
    rrip_ns = np.array([
        0.0,
        breakdown["ai_linear"]["rrip_bucket_overhead_ns"],
        breakdown["ai_tree"]["rrip_bucket_overhead_ns"],
    ])
    actual_e2e = np.array([
        breakdown["lru"]["total_ns_per_access"],
        breakdown["ai_linear"]["total_ns_per_access"],
        breakdown["ai_tree"]["total_ns_per_access"],
    ])
    stage_sums = base_ns + feat_ns + inf_ns + rrip_ns

    ax1.bar(x, base_ns, w, label="Base VM Engine & Page Table", color="#0072B2")
    ax1.bar(x, feat_ns, w, bottom=base_ns, label="Online Feature Extraction (O(1))", color="#E69F00")
    ax1.bar(x, inf_ns, w, bottom=base_ns + feat_ns, label="On-Trace C Prediction (~3–4 ns)", color="#D55E00")
    if float(np.max(rrip_ns)) > 0.1:
        ax1.bar(x, rrip_ns, w, bottom=base_ns + feat_ns + inf_ns, label="RRIP Bucket Overhead", color="#009E73")
    ax1.scatter(
        x,
        actual_e2e,
        marker="D",
        s=48,
        color="#111111",
        zorder=5,
        label="Measured End-to-End Wall Time",
    )

    for i in range(3):
        top_y = max(stage_sums[i], actual_e2e[i])
        if i == 0:
            lbl = f"{actual_e2e[i]:.1f} ns"
        else:
            lbl = f"E2E: {actual_e2e[i]:.1f} ns\n(sum: {stage_sums[i]:.1f} ns)"
        ax1.text(
            x[i],
            top_y + 1.8,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="#1A202C",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(pol_labels)
    ax1.set_ylabel("Per-Access Time (ns / access)")
    ax1.set_ylim(0, float(np.max(stage_sums)) * 1.62)
    ax1.set_title("(a) End-to-End vs. Isolated Stage Breakdown (500k Trace)")
    ax1.legend(loc="upper left", ncol=1, frameon=True, facecolor="white", fontsize=7.5)

    # Panel (b): AI-Tree Gini feature importances + AI-Linear weight mass annotation
    tree_gini = ablation.get("ai_tree_gini_importance", [])
    feat_pretty = {
        "pc_hit_octile": "PC Running Hit Rate",
        "recency_bucket": "Normalized Recency",
        "stride_streak_bucket": "Constant Stride Streak",
        "page_hit_bucket": "Page Hit Count",
        "stride_class": "Address Stride Class",
        "is_hit": "Current Access Hit Flag",
        "op_is_write": "Write Operation Flag",
    }
    names = [feat_pretty.get(item["feature"], item["feature"]) for item in tree_gini][::-1]
    vals = [100.0 * float(item["gini_importance"]) for item in tree_gini][::-1]

    y = np.arange(len(names))
    bars = ax2.barh(y, vals, color="#CC79A7", edgecolor="white", height=0.62)
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.8, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%",
                 va="center", ha="left", fontsize=8.0, fontweight="bold")

    wg = ablation.get("ai_linear_weight_groups", {})
    if wg:
        id_pct = wg.get("identity_hash_l1_share_pct", 0.0)
        st_pct = wg.get("structural_l1_share_pct", 0.0)
        ax2.text(
            0.97, 0.10,
            f"AI-Linear Weight Mass (L1):\n• PC/Region Hashes: {id_pct:.1f}%\n• Structural Features: {st_pct:.1f}%",
            transform=ax2.transAxes,
            ha="right", va="bottom", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8F0", edgecolor="#D55E00", lw=1.0),
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(names)
    ax2.set_xlabel("AI-Tree Gini Feature Importance (%)")
    ax2.set_xlim(0, max(vals) * 1.25 if vals else 100)
    ax2.set_title("(b) Feature Drivers Explaining Unseen-PC Generalization")

    fig.suptitle(
        "Diagnostic Analysis: Replacement Overhead Breakdown & Model Feature Drivers",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig5_overhead_and_ablation")


def generate_all_plots(raw_dir: Path, fig_dir: Path) -> List[Path]:
    _configure_matplotlib()
    exp1 = json.loads((raw_dir / "exp1_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((raw_dir / "exp2_multiproc_ipc.json").read_text(encoding="utf-8"))
    exp3_p = raw_dir / "exp3_cross_pc_ablation.json"
    exp3 = json.loads(exp3_p.read_text(encoding="utf-8")) if exp3_p.is_file() else None
    latency = json.loads((raw_dir / "latency_bench.json").read_text(encoding="utf-8"))

    plot_fig0_architecture(fig_dir)
    plot_fig1_capacity_sweep(exp1, fig_dir)
    plot_fig2_gap_closed(exp1, exp3, fig_dir)
    plot_fig3_multiproc_ipc(exp2, fig_dir)
    plot_fig4_latency_and_overhead(latency, exp1, fig_dir)

    bd_p = raw_dir / "latency_breakdown.json"
    ab_p = raw_dir / "exp3_feature_ablation.json"
    if bd_p.is_file() and ab_p.is_file():
        plot_fig5_overhead_and_ablation(
            json.loads(bd_p.read_text(encoding="utf-8")),
            json.loads(ab_p.read_text(encoding="utf-8")),
            fig_dir,
        )

    out_files = sorted(fig_dir.glob("fig*.png"))
    print(f"[plots] Generated {len(out_files)} PNG + PDF figure pairs in {fig_dir}")
    return out_files


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 4-way publication plots (SPEC-005 § 4)")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "results" / "raw")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "results" / "figures")
    args = parser.parse_args(argv)

    generate_all_plots(args.raw_dir, args.fig_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
