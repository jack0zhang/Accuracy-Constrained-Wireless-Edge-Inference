"""Reproduce publication vector figures (Figs. 2-6) from data/simulation/.

Usage:
    python plot.py
    python plot.py --only fig2,fig3
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parent

POLICY_ORDER: List[str] = [
    "Equal-Fixed",
    "BA-MW-Fixed",
    "BA-MW-Random",
    "BA-MW-Periodic",
    "Equal-Adaptive",
    "BA-MW-Adaptive",
    "Conventional-Joint",
    "Proposed",
]

POLICY_STYLE: Dict[str, Dict[str, object]] = {
    "Equal-Fixed": {"color": "#7F8C8D", "ls": ":", "mk": "x", "ms": 4.0, "lw": 1.15},
    "BA-MW-Fixed": {"color": "#2C3E50", "ls": "--", "mk": "s", "ms": 3.5, "lw": 1.25},
    "BA-MW-Random": {"color": "#8E44AD", "ls": "-.", "mk": "v", "ms": 3.7, "lw": 1.25},
    "BA-MW-Periodic": {"color": "#D35400", "ls": "-.", "mk": "^", "ms": 3.7, "lw": 1.35},
    "Equal-Adaptive": {"color": "#2E86C1", "ls": "--", "mk": "d", "ms": 3.7, "lw": 1.35},
    "BA-MW-Adaptive": {"color": "#1F4E79", "ls": "-", "mk": "o", "ms": 3.8, "lw": 1.55},
    "Conventional-Joint": {"color": "#C0392B", "ls": ":", "mk": "*", "ms": 4.8, "lw": 1.35},
    "Proposed": {"color": "#0E8A6E", "ls": "-", "mk": "D", "ms": 3.8, "lw": 1.7},
}


def aggregate_per_seed(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """Aggregate per-seed metrics with mean and two-sided 95% Student-t CIs."""
    if df.empty:
        return pd.DataFrame()
    metric_cols = [
        "mean_e2e_delay_ms",
        "p95_e2e_delay_ms",
        "p99_e2e_delay_ms",
        "average_accuracy",
        "admission_blocked_slot_ratio",
    ]
    rows: List[Dict[str, Any]] = []
    for keys, grp in df.groupby(list(group_cols), dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: Dict[str, Any] = dict(zip(group_cols, keys))
        row["num_seeds"] = int(len(grp))
        for col in metric_cols:
            if col not in grp.columns:
                continue
            vals = grp[col].dropna().astype(float).values
            if vals.size == 0:
                continue
            mean = float(np.mean(vals))
            if vals.size == 1:
                sd, ci = 0.0, 0.0
            else:
                sd = float(np.std(vals, ddof=1))
                ci = float(scipy_stats.t.ppf(0.975, df=vals.size - 1)) * sd / math.sqrt(vals.size)
            row[f"{col}_mean"] = round(mean, 6)
            row[f"{col}_std"] = round(sd, 6)
            row[f"{col}_ci95"] = round(ci, 6)
        row["empirical_stability_all_seeds"] = (
            bool(grp["empirical_stability_check"].all()) if "empirical_stability_check" in grp.columns else False
        )
        if "exceeds_own_dyn_cap" in grp.columns:
            row["exceeds_own_dyn_cap"] = bool(grp["exceeds_own_dyn_cap"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "font.size": 8.3,
            "axes.labelsize": 8.3,
            "axes.titlesize": 8.3,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.72,
            "xtick.major.width": 0.68,
            "ytick.major.width": 0.68,
            "xtick.minor.width": 0.48,
            "ytick.minor.width": 0.48,
            "axes.grid": True,
            "grid.linestyle": ":",
            "grid.alpha": 0.42,
            "grid.linewidth": 0.52,
            "lines.linewidth": 1.4,
            "lines.markersize": 3.8,
        }
    )


def save_pdf(fig: plt.Figure, out_dir: Path, name: str, tight: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.pdf"
    if tight:
        fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.015)
    else:
        fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"Exported {out_path.name}")


def export_legend(
    handles: List[object],
    labels: List[str],
    out_dir: Path,
    name: str,
    ncol: int,
    figsize: Tuple[float, float],
    fontsize: float = 7.3,
    columnspacing: float = 1.0,
    handlelength: float = 1.85,
    frame_lw: float | None = None,
    edgecolor: str = "#CCCCCC",
    handletextpad: float = 0.40,
    borderpad: float = 0.28,
) -> None:
    fig = plt.figure(figsize=figsize)
    leg = fig.legend(
        handles, labels, loc="center", ncol=ncol, fontsize=fontsize,
        frameon=True, framealpha=1.0, edgecolor=edgecolor, fancybox=False,
        columnspacing=columnspacing, handlelength=handlelength,
        handletextpad=handletextpad, borderpad=borderpad, labelspacing=0.32,
    )
    if frame_lw is not None:
        leg.get_frame().set_linewidth(frame_lw)
    save_pdf(fig, out_dir, name, tight=True)


def plot_fig2(data_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(data_dir / "joint_capacity.csv")
    main = df[df["profile_variant"] == "frozen_primary_host_p95_g1"]

    c_comm_kw = dict(color="#7F8C8D", ls=":", lw=1.05, marker="x", ms=4.2, mew=0.95, zorder=5)
    c_fix_kw = dict(color="#2C3E50", ls="--", lw=1.15, marker="s", ms=4.0, mfc="none", mec="#2C3E50", mew=0.85, zorder=3)
    c_dyn_kw = dict(color="#0E8A6E", ls="-", lw=1.35, marker="D", ms=4.6, mfc="none", mec="#0E8A6E", mew=0.90, zorder=4)

    specs = [
        ("0.15pp", "joint_capacity_budget_015", (70.7, 440.0)),
        ("0.25pp", "joint_capacity_budget_025", (70.7, 540.0)),
        ("0.35pp", "joint_capacity_budget_035", (70.7, 394.0)),
    ]

    H = 1.38
    for idx, (bl, fname, (gx, gy)) in enumerate(specs):
        sub = main[main["budget_label"] == bl].sort_values("bandwidth_mhz")
        W, l_m, r_m = (2.22, 0.50, 0.06) if idx == 0 else (2.06, 0.34, 0.06)
        fig, ax = plt.subplots(figsize=(W, H))
        fig.subplots_adjust(left=l_m / W, right=1.0 - r_m / W, bottom=0.25, top=0.95)
        ax.grid(True, linestyle=":", alpha=0.38, linewidth=0.42)

        ax.fill_between(
            sub["bandwidth_mhz"], sub["joint_fixed_capacity_tasks_s"], sub["joint_dynamic_capacity_tasks_s"],
            color="#0E8A6E", alpha=0.13, zorder=1,
        )
        ax.plot(sub["bandwidth_mhz"], sub["joint_fixed_capacity_tasks_s"], **c_fix_kw)
        ax.plot(sub["bandwidth_mhz"], sub["joint_dynamic_capacity_tasks_s"], **c_dyn_kw)
        ax.plot(sub["bandwidth_mhz"], sub["comm_capacity_tasks_s"], **c_comm_kw)

        g_pct = float(sub[sub["bandwidth_mhz"] == 100.0]["joint_gain_pct"].iloc[0])
        ax.text(gx, gy, f"+{g_pct:.2f}%", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#0B6B55", zorder=6)

        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 50, 100])
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlim(4.3, 118)
        ax.set_ylim(50, 1480)
        ax.set_yticks([200, 500, 800, 1100, 1400])
        ax.tick_params(axis="y", labelleft=True)
        if idx == 0:
            ax.set_ylabel("Joint Capacity (tasks/s)")
        if idx == 1:
            ax.set_xlabel(r"Bandwidth $W$ (MHz)")
        save_pdf(fig, out_dir, fname)

    handles = [
        Line2D([0], [0], color="#7F8C8D", ls=":", lw=1.05, marker="x", ms=4.2, mew=0.95),
        Line2D([0], [0], color="#2C3E50", ls="--", lw=1.15, marker="s", ms=4.0, mfc="none", mec="#2C3E50", mew=0.85),
        Line2D([0], [0], color="#0E8A6E", ls="-", lw=1.35, marker="D", ms=4.5, mfc="none", mec="#0E8A6E", mew=0.90),
        Patch(facecolor="#0E8A6E", alpha=0.16, edgecolor="none"),
    ]
    labels = [
        r"Wireless $C_{\mathrm{comm}}$",
        r"Joint Fixed $C_{\mathrm{joint,fixed}}$",
        r"Joint Dynamic $C_{\mathrm{joint,dyn}}$",
        "Joint Capacity Gain",
    ]
    export_legend(handles, labels, out_dir, "joint_capacity_legend", ncol=4, figsize=(6.6, 0.24), fontsize=7.2, frame_lw=0.5, edgecolor="#D5D5D5")


def plot_fig3(data_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(data_dir / "arrivals.csv")
    agg = aggregate_per_seed(
        df, ["bandwidth_mhz", "arrival_rate_tasks_s", "policy", "c_joint_fixed_tasks_s", "c_joint_dynamic_ctrl_tasks_s"]
    )
    a_min_pct = float(df["accuracy_target"].iloc[0]) * 100.0
    prop_margin = float(df[df["policy"] == "Proposed"]["accuracy_margin"].iloc[0])
    a_ctrl_pct = (float(df["accuracy_target"].iloc[0]) + prop_margin) * 100.0

    fig3_style: Dict[str, Dict[str, object]] = {
        "Equal-Fixed": {"color": "#5D6D7E", "ls": ":", "mk": "x", "ms": 4.6, "lw": 1.05, "mfc": "#5D6D7E", "mec": "#5D6D7E", "mew": 1.05, "z": 4.8},
        "BA-MW-Fixed": {"color": "#2C3E50", "ls": "--", "mk": "s", "ms": 4.4, "lw": 1.05, "mfc": "none", "mec": "#2C3E50", "mew": 0.85, "z": 3.2},
        "BA-MW-Random": {"color": "#8E44AD", "ls": "-.", "mk": "v", "ms": 3.5, "lw": 1.05, "mfc": "none", "mec": "#8E44AD", "mew": 0.80, "z": 3.4},
        "BA-MW-Periodic": {"color": "#D35400", "ls": "-.", "mk": "^", "ms": 3.5, "lw": 1.10, "mfc": "#D35400", "mec": "#D35400", "mew": 0.65, "z": 3.6},
        "Equal-Adaptive": {"color": "#2E86C1", "ls": "--", "mk": "d", "ms": 3.6, "lw": 1.10, "mfc": "none", "mec": "#2E86C1", "mew": 0.85, "z": 3.8},
        "BA-MW-Adaptive": {"color": "#1F4E79", "ls": "-", "mk": "o", "ms": 3.8, "lw": 1.15, "mfc": "none", "mec": "#1F4E79", "mew": 0.85, "z": 4.0},
        "Conventional-Joint": {"color": "#C0392B", "ls": ":", "mk": "*", "ms": 4.4, "lw": 1.05, "mfc": "#C0392B", "mec": "#C0392B", "mew": 0.45, "z": 3.5},
        "Proposed": {"color": "#0E8A6E", "ls": "-", "mk": "D", "ms": 3.4, "lw": 1.35, "mfc": "#0E8A6E", "mec": "white", "mew": 0.35, "z": 4.4},
    }

    x_ticks = [50, 100, 150, 200, 250, 300, 350, 400]
    box_w, box_h, r_m, t_m = 2.74, 0.80, 0.06, 0.05

    delay_specs = [
        (20.0, True, "mean_e2e_delay_ms_mean", "mean_e2e_delay_ms_ci95", "Mean Latency (ms)", "arrival_delay_mean_20mhz", True),
        (50.0, False, "mean_e2e_delay_ms_mean", "mean_e2e_delay_ms_ci95", "", "arrival_delay_mean_50mhz", True),
        (20.0, True, "p95_e2e_delay_ms_mean", "p95_e2e_delay_ms_ci95", "P95 Latency (ms)", "arrival_delay_p95_20mhz", False),
        (50.0, False, "p95_e2e_delay_ms_mean", "p95_e2e_delay_ms_ci95", "", "arrival_delay_p95_50mhz", False),
    ]

    H_top = 1.05
    b_top = H_top - box_h - t_m
    for bw, is_left, mcol, cicol, ylabel, fname, label_ol in delay_specs:
        sub_bw = agg[agg["bandwidth_mhz"] == bw]
        c_fx = float(sub_bw["c_joint_fixed_tasks_s"].iloc[0])
        c_dy = float(sub_bw["c_joint_dynamic_ctrl_tasks_s"].iloc[0])

        l_m = 0.54 if is_left else 0.36
        W = l_m + box_w + r_m
        fig, ax = plt.subplots(figsize=(W, H_top))
        fig.subplots_adjust(left=l_m / W, right=1.0 - r_m / W, bottom=b_top / H_top, top=1.0 - t_m / H_top)
        ax.grid(True, linestyle=":", alpha=0.35, linewidth=0.40)

        ol_groups: Dict[float, List[str]] = {}
        for pol in POLICY_ORDER:
            sp = sub_bw[sub_bw["policy"] == pol].sort_values("arrival_rate_tasks_s")
            if sp.empty:
                continue
            st = fig3_style[pol]
            stab = sp[sp["empirical_stability_all_seeds"]]
            unstab = sp[~sp["empirical_stability_all_seeds"]]
            if not stab.empty:
                ax.errorbar(
                    stab["arrival_rate_tasks_s"], stab[mcol], yerr=stab[cicol],
                    color=st["color"], ls=st["ls"], marker=st["mk"], ms=st["ms"],
                    mfc=st["mfc"], mec=st["mec"], mew=st["mew"], lw=st["lw"],
                    capsize=1.4, elinewidth=0.68, zorder=st["z"],
                )
            if not unstab.empty:
                ol_groups.setdefault(float(unstab["arrival_rate_tasks_s"].iloc[0]), []).append(pol)

        for x_ol, pol_list in sorted(ol_groups.items()):
            is_fixed_only = set(pol_list) == {"Equal-Fixed", "BA-MW-Fixed"}
            ol_color = "#2C3E50" if is_fixed_only else "#0E8A6E"
            ax.scatter([x_ol], [2650.0], color=ol_color, marker="X", s=26, edgecolors="black", linewidths=0.45, zorder=7)
            if label_ol:
                ax.annotate(
                    "Fixed" if is_fixed_only else "All",
                    xy=(x_ol, 2650.0), xytext=(5 if is_fixed_only else -5, 0),
                    textcoords="offset points", ha="left" if is_fixed_only else "right",
                    va="center", fontsize=6.3, color=ol_color,
                )

        ax.axvline(c_fx, color="#2C3E50", ls=":", lw=0.90, zorder=2.0)
        ax.axvline(c_dy, color="#0E8A6E", ls="--", lw=0.90, zorder=2.0)
        ax.set_yscale("log")
        ax.set_ylim(28, 4200)
        ax.set_xlim(48, 414)
        ax.set_xticks(x_ticks)
        ax.tick_params(axis="x", labelbottom=True)
        ax.tick_params(axis="y", labelleft=True)
        if is_left:
            ax.set_ylabel(ylabel)
        save_pdf(fig, out_dir, fname)

    H_bot = 1.20
    b_bot = H_bot - box_h - t_m
    for bw, is_left, fname in [(20.0, True, "arrival_accuracy_20mhz"), (50.0, False, "arrival_accuracy_50mhz")]:
        sub_bw = agg[agg["bandwidth_mhz"] == bw]
        c_fx = float(sub_bw["c_joint_fixed_tasks_s"].iloc[0])
        c_dy = float(sub_bw["c_joint_dynamic_ctrl_tasks_s"].iloc[0])

        l_m = 0.54 if is_left else 0.36
        W = l_m + box_w + r_m
        fig, ax = plt.subplots(figsize=(W, H_bot))
        fig.subplots_adjust(left=l_m / W, right=1.0 - r_m / W, bottom=b_bot / H_bot, top=1.0 - t_m / H_bot)
        ax.grid(True, linestyle=":", alpha=0.35, linewidth=0.40)

        for pol in POLICY_ORDER:
            sp = sub_bw[sub_bw["policy"] == pol].sort_values("arrival_rate_tasks_s")
            if sp.empty:
                continue
            st = fig3_style[pol]
            ax.plot(
                sp["arrival_rate_tasks_s"], sp["average_accuracy_mean"] * 100.0,
                color=st["color"], ls=st["ls"], marker=st["mk"], ms=st["ms"],
                mfc=st["mfc"], mec=st["mec"], mew=st["mew"], lw=st["lw"], zorder=st["z"],
            )

        ax.axhline(a_min_pct, color="#C0392B", ls="-", lw=0.90, zorder=2.2)
        ax.axhline(a_ctrl_pct, color="#0B6B55", ls=":", lw=0.90, zorder=2.2)
        ax.axvline(c_fx, color="#2C3E50", ls=":", lw=0.88, zorder=2.0)
        ax.axvline(c_dy, color="#0E8A6E", ls="--", lw=0.88, zorder=2.0)
        ax.set_ylim(86.26, 86.59)
        ax.set_xlim(48, 414)
        ax.set_xticks(x_ticks)
        ax.set_yticks([86.30, 86.40, 86.50, 86.60])
        ax.tick_params(axis="x", labelbottom=True)
        ax.tick_params(axis="y", labelleft=True)
        ax.set_xlabel(r"Offered Load $\lambda_\Sigma/\tau$ (tasks/s)")
        if is_left:
            ax.set_ylabel("Accuracy (%)")
        save_pdf(fig, out_dir, fname)

    handles = [
        Line2D(
            [0], [0], color=fig3_style[pol]["color"], ls=fig3_style[pol]["ls"], marker=fig3_style[pol]["mk"],
            ms=fig3_style[pol]["ms"], mfc=fig3_style[pol]["mfc"], mec=fig3_style[pol]["mec"],
            mew=fig3_style[pol]["mew"], lw=fig3_style[pol]["lw"],
        )
        for pol in POLICY_ORDER
    ] + [
        Line2D([0], [0], color="#2C3E50", ls=":", lw=0.95),
        Line2D([0], [0], color="#0E8A6E", ls="--", lw=0.95),
        Line2D([0], [0], color="#C0392B", ls="-", lw=0.95),
        Line2D([0], [0], color="#0B6B55", ls=":", lw=0.95),
    ]
    labels = POLICY_ORDER + [r"$C_{\mathrm{joint,fixed}}$", r"$C_{\mathrm{joint,dyn}}(A_{\mathrm{ctrl}})$", r"$A_{\min}$", r"$A_{\mathrm{ctrl}}$"]
    export_legend(handles, labels, out_dir, "arrival_delay_acc_legend", ncol=6, figsize=(7.1, 0.35), fontsize=6.9, columnspacing=0.72, handlelength=1.55, frame_lw=0.5, edgecolor="#D5D5D5")


def plot_fig4(data_dir: Path, out_dir: Path) -> None:
    tr = pd.read_csv(data_dir / "queue_trace.csv").iloc[:600].copy()
    a_min_pct = float(pd.read_csv(data_dir / "bursts.csv")["accuracy_target"].iloc[0]) * 100.0

    t_s = tr["time_s"].values
    burst = tr["burst_state"].values
    dt = float(t_s[1] - t_s[0]) if len(t_s) > 1 else 0.02

    intervals: List[Tuple[float, float]] = []
    in_burst, t0 = False, 0.0
    for i, val in enumerate(burst):
        if val > 0 and not in_burst:
            t0, in_burst = float(t_s[i]), True
        elif val <= 0 and in_burst:
            intervals.append((t0, float(t_s[i - 1]) + dt))
            in_burst = False
    if in_burst:
        intervals.append((t0, min(12.0, float(t_s[-1]) + dt)))

    def shade(ax_t: plt.Axes) -> None:
        for s0, s1 in intervals:
            ax_t.axvspan(s0, s1, facecolor="#E88B82", alpha=0.13, edgecolor="none", linewidth=0.0, zorder=0)

    W_COL, L, R = 3.44, 0.145, 0.840
    t_m, b_ab, b_c = 0.21, 0.20, 0.40
    H_ab, H_c = 0.72 + t_m + b_ab, 0.64 + t_m + b_c
    x_ticks = [0, 2, 4, 6, 8, 10, 12]

    fig, ax = plt.subplots(figsize=(W_COL, H_ab))
    fig.subplots_adjust(left=L, right=R, bottom=b_ab / H_ab, top=1.0 - t_m / H_ab)
    ax.grid(True, linestyle=":", alpha=0.28, linewidth=0.35, zorder=1)
    shade(ax)
    l_srv, = ax.plot(t_s, tr["served_gpu"], color="#0E8A6E", lw=0.58, alpha=0.62, zorder=3)
    l_arr, = ax.plot(t_s, tr["arrivals_total"], color="#4B5563", lw=0.78, alpha=1.0, zorder=4)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 24.5)
    ax.set_xticks(x_ticks)
    ax.set_yticks([0, 10, 20])
    ax.set_ylabel("Tasks/slot")
    ax.legend(
        [Patch(facecolor="#E88B82", alpha=0.22, edgecolor="none"), l_arr, l_srv],
        ["High burst", r"$A_\Sigma(t)$", r"$b(t)$"],
        loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=6.8,
        frameon=False, handlelength=1.4, columnspacing=0.9, handletextpad=0.35,
    )
    save_pdf(fig, out_dir, "burst_s4_arrivals_service")

    fig, ax = plt.subplots(figsize=(W_COL, H_ab))
    fig.subplots_adjust(left=L, right=R, bottom=b_ab / H_ab, top=1.0 - t_m / H_ab)
    ax.grid(True, linestyle=":", alpha=0.28, linewidth=0.35, zorder=1)
    shade(ax)
    l_h, = ax.plot(t_s, tr["edge_queue"], color="#D35400", lw=0.68, alpha=0.74, zorder=3)
    l_q, = ax.plot(t_s, tr["total_terminal_queue"], color="#1F4E79", lw=0.82, alpha=1.0, zorder=4)
    large_mask = tr["model_idx"].values == 2
    l_lg, = ax.plot(t_s[large_mask], np.full(int(large_mask.sum()), 35.8), linestyle="None", color="#6C3483", marker="|", markersize=3.2, markeredgewidth=0.58, zorder=5)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 39.2)
    ax.set_xticks(x_ticks)
    ax.set_yticks([0, 15, 30])
    ax.set_ylabel("Queue (tasks)")
    ax.legend(
        [l_q, l_h, l_lg], [r"$\Sigma Q_k(t)$", r"$H(t)$", "Large slot"],
        loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=6.8,
        frameon=False, handlelength=1.4, columnspacing=0.9, handletextpad=0.35,
    )
    save_pdf(fig, out_dir, "burst_s4_queues_models")

    fig, ax = plt.subplots(figsize=(W_COL, H_c))
    fig.subplots_adjust(left=L, right=R, bottom=b_c / H_c, top=1.0 - t_m / H_c)
    ax.grid(True, linestyle=":", alpha=0.28, linewidth=0.35, zorder=1)
    shade(ax)
    l1, = ax.plot(t_s, tr["quality_queue"], color="#6C3483", lw=0.95, zorder=3)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(3.05, 5.25)
    ax.set_xticks(x_ticks)
    ax.set_yticks([3.5, 4.3, 5.1])
    ax.set_ylabel(r"$Z(t)$", color="#6C3483")
    ax.tick_params(axis="y", colors="#6C3483")
    ax.set_xlabel("Elapsed Time (s)")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    l2, = ax_r.plot(t_s, tr["cum_accuracy"] * 100.0, color="#0E8A6E", lw=0.95, zorder=4)
    l3 = ax_r.axhline(a_min_pct, color="#C0392B", ls="--", lw=0.88, zorder=3)
    ax_r.set_ylim(86.24, 86.58)
    ax_r.set_yticks([86.28, 86.42, 86.56])
    ax_r.set_ylabel("Acc. (%)", color="#0E8A6E", labelpad=3)
    ax_r.tick_params(axis="y", colors="#0E8A6E")
    ax.legend(
        [l1, l2, l3], [r"$Z(t)$", "Cum. acc.", r"$A_{\min}$"],
        loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=6.8,
        frameon=False, handlelength=1.4, columnspacing=0.9, handletextpad=0.35,
    )
    save_pdf(fig, out_dir, "burst_s4_virtual_acc")


def plot_fig5(data_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(data_dir / "finite_buffer.csv")
    agg = aggregate_per_seed(df, ["h_max_label", "edge_buffer_capacity", "admission_variant", "policy"])
    fin = agg[agg["edge_buffer_capacity"] > 0].sort_values("edge_buffer_capacity")
    inf_ref = agg[agg["edge_buffer_capacity"] < 0]

    combos = [
        ("BA-MW-Adaptive", "standard", "#2E86C1", "--", "o", 1.05),
        ("Proposed", "standard", "#1ABC9C", "--", "D", 1.05),
        ("BA-MW-Adaptive", "enhanced", "#1F4E79", "-", "s", 1.25),
        ("Proposed", "enhanced", "#0B6B55", "-", "^", 1.35),
    ]
    panels = [
        ("mean_e2e_delay_ms_mean", "mean_e2e_delay_ms_ci95", "Mean Latency (ms)", "finite_queue_mean_delay", (80, 880)),
        ("p95_e2e_delay_ms_mean", "p95_e2e_delay_ms_ci95", "P95 Latency (ms)", "finite_queue_p95_delay", (0, 3450)),
        ("admission_blocked_slot_ratio_mean", "admission_blocked_slot_ratio_ci95", "Blocking Ratio", "finite_queue_blocking_ratio", (-0.02, 0.66)),
    ]

    for idx, (col, cicol, ylabel, fname, ylim) in enumerate(panels):
        fig, ax = plt.subplots(figsize=(2.32, 1.38))
        fig.subplots_adjust(left=0.23, right=0.97, bottom=0.26, top=0.95)
        ax.grid(True, linestyle=":", alpha=0.35, linewidth=0.40)

        for pol, adm, color, ls, mk, lw in combos:
            sub = fin[(fin["policy"] == pol) & (fin["admission_variant"] == adm)].sort_values("edge_buffer_capacity")
            if not sub.empty:
                ax.errorbar(
                    sub["edge_buffer_capacity"], sub[col], yerr=sub[cicol],
                    color=color, ls=ls, marker=mk, ms=3.25, mew=0.55, lw=lw,
                    capsize=1.8, capthick=0.68, elinewidth=0.68,
                )

        if col != "admission_blocked_slot_ratio_mean" and not inf_ref.empty:
            for pol, color in [("BA-MW-Adaptive", "#1F4E79"), ("Proposed", "#0B6B55")]:
                ref = inf_ref[inf_ref["policy"] == pol]
                if not ref.empty:
                    ax.axhline(float(ref[col].iloc[0]), color=color, ls=":", lw=0.85, alpha=0.78)

        ax.set_xticks([20, 40, 60, 80, 120])
        ax.set_xlim(14, 126)
        ax.set_ylim(*ylim)
        if idx == 1:
            ax.set_xlabel(r"Server Queue Limit $H_{\max}$ (tasks)")
        ax.set_ylabel(ylabel)
        save_pdf(fig, out_dir, fname)

    handles = [
        Line2D([0], [0], color="#2E86C1", ls="--", marker="o", ms=3.25, mew=0.55, lw=1.05),
        Line2D([0], [0], color="#1ABC9C", ls="--", marker="D", ms=3.25, mew=0.55, lw=1.05),
        Line2D([0], [0], color="#1F4E79", ls="-", marker="s", ms=3.25, mew=0.55, lw=1.25),
        Line2D([0], [0], color="#0B6B55", ls="-", marker="^", ms=3.40, mew=0.55, lw=1.35),
        Line2D([0], [0], color="#555555", ls=":", lw=0.90),
    ]
    labels = ["BA-MW-Adaptive (Std)", "Proposed (Std)", "BA-MW-Adaptive (Enh)", "Proposed (Enh)", r"Infinite buffer ($H_{\max}=\infty$)"]
    export_legend(handles, labels, out_dir, "finite_queue_legend", ncol=5, figsize=(6.8, 0.25), fontsize=7.1, columnspacing=0.65, handlelength=1.45, handletextpad=0.32, borderpad=0.25, frame_lw=0.5, edgecolor="#D5D5D5")


def plot_fig6(data_dir: Path, out_dir: Path) -> None:
    raw = pd.read_csv(data_dir / "gpu_variability.csv")
    agg = aggregate_per_seed(raw, ["scenario_id", "service_model_label", "policy"])
    a_min_pct, a_ctrl_pct = 86.312, 86.322

    sc_specs = [
        ("R2_poisson_90_20mhz", "stochastic_gpu_r2_poisson90", (108, 225), [120, 150, 180, 210], False),
        ("R3_sync_mmpp_85_50mhz", "stochastic_gpu_r3_syncmmpp85", (65, 980), None, True),
    ]
    modes = ["Det_P95_g1.0", "Det_P99_g0.0", "Det_P99_g1.0", "Emp_Host_g1.0", "Emp_Host_g0.0", "Emp_GPU_g1.0", "Emp_GPU_g0.0"]
    mode_labels = ["P95\n(g=1)", "P99\n(g=0)", "P99\n(g=1)", "Host\n(g=1)", "Host\n(g=0)", "GPU\n(g=1)", "GPU\n(g=0)"]
    pols = ["BA-MW-Periodic", "Equal-Adaptive", "BA-MW-Adaptive", "Proposed"]
    offsets = [-0.21, -0.07, 0.07, 0.21]

    for c_idx, (sc_id, fname, d_ylim, d_yticks, is_log) in enumerate(sc_specs):
        sub = agg[agg["scenario_id"] == sc_id]
        fig, (ax_d, ax_a) = plt.subplots(
            2, 1, figsize=(3.44, 1.72), sharex=True, gridspec_kw={"height_ratios": [1.18, 1.00], "hspace": 0.12}
        )
        fig.subplots_adjust(left=0.165, right=0.985, bottom=0.215, top=0.96)
        x = np.arange(len(modes))

        ax_d.axvspan(1.62, 2.38, color="#FADBD8", alpha=0.38, zorder=0)
        ax_a.axvspan(1.62, 2.38, color="#FADBD8", alpha=0.38, zorder=0)

        for p_idx, pol in enumerate(pols):
            st = POLICY_STYLE[pol]
            xs_ok, ys_ok, cs_ok, xs_ol, a_vals = [], [], [], [], []
            for m_idx, m_lbl in enumerate(modes):
                r = sub[(sub["service_model_label"] == m_lbl) & (sub["policy"] == pol)]
                if r.empty:
                    a_vals.append(math.nan)
                    continue
                a_vals.append(float(r["average_accuracy_mean"].iloc[0]) * 100.0)
                if bool(r["exceeds_own_dyn_cap"].iloc[0]):
                    xs_ol.append(m_idx + offsets[p_idx])
                else:
                    xs_ok.append(m_idx + offsets[p_idx])
                    ys_ok.append(float(r["mean_e2e_delay_ms_mean"].iloc[0]))
                    cs_ok.append(float(r["mean_e2e_delay_ms_ci95"].iloc[0]))

            if xs_ok:
                ax_d.errorbar(xs_ok, ys_ok, yerr=cs_ok, fmt=st["mk"], color=st["color"], ms=3.6, mew=0.50, capsize=1.8, capthick=0.72, elinewidth=0.72, zorder=4)
            if xs_ol:
                ol_y = d_ylim[1] * (0.80 if is_log else 0.90)
                ax_d.scatter(xs_ol, [ol_y] * len(xs_ol), color=st["color"], marker="X", s=26, edgecolors="black", linewidths=0.45, zorder=6)
            ax_a.plot(x, a_vals, color=st["color"], ls=st["ls"], marker=st["mk"], ms=3.15, mew=0.50, lw=1.00, zorder=4)

        if is_log:
            ax_d.set_yscale("log")
            ax_d.set_yticks([100, 300, 700])
            ax_d.yaxis.set_major_formatter(mticker.ScalarFormatter())
            ax_d.yaxis.set_minor_formatter(mticker.NullFormatter())
            ax_d.set_ylabel("Latency (ms, log)", fontsize=6.9)
        else:
            ax_d.set_ylabel("Latency (ms)", fontsize=7.5)
        ax_d.set_ylim(*d_ylim)
        if d_yticks is not None:
            ax_d.set_yticks(d_yticks)
        ax_d.grid(True, linestyle=":", alpha=0.35, linewidth=0.40)
        ax_a.grid(True, linestyle=":", alpha=0.35, linewidth=0.40)

        ax_a.axhline(a_min_pct, color="#C0392B", ls="-", lw=0.85, zorder=2)
        ax_a.axhline(a_ctrl_pct, color="#0B6B55", ls=":", lw=0.85, zorder=2)
        ax_a.set_ylim(86.275, 86.428)
        ax_a.set_yticks([86.28, 86.32, 86.36, 86.40])
        if c_idx == 0:
            ax_a.set_ylabel("Accuracy (%)")
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(mode_labels, fontsize=7.0)
        ax_a.set_xlim(-0.55, len(modes) - 0.45)
        save_pdf(fig, out_dir, fname)

    handles = [
        Line2D([0], [0], color=POLICY_STYLE[p]["color"], ls=POLICY_STYLE[p]["ls"], marker=POLICY_STYLE[p]["mk"], ms=3.4, mew=0.50, lw=1.05)
        for p in pols
    ] + [
        Line2D([0], [0], color="#C0392B", ls="-", lw=0.90),
        Line2D([0], [0], color="#0B6B55", ls=":", lw=0.90),
        Line2D([0], [0], color="#555555", ls="None", marker="X", ms=4.4, markeredgecolor="black", markeredgewidth=0.45),
    ]
    export_legend(handles, pols + [r"$A_{\min}$", r"$A_{\mathrm{ctrl}}$", "Overload"], out_dir, "stochastic_gpu_legend", ncol=7, figsize=(7.0, 0.25), fontsize=7.0, columnspacing=0.68, handlelength=1.5, frame_lw=0.5, edgecolor="#D5D5D5")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce paper figures (Figs. 2-6).")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "simulation")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument("--only", type=str, default="all", help="Comma-separated: all, fig2, fig3, fig4, fig5, fig6")
    args = parser.parse_args()

    selected = {tok.strip().lower() for tok in args.only.split(",") if tok.strip()}
    run_all = "all" in selected

    configure_style()
    if run_all or "fig2" in selected:
        plot_fig2(args.data_dir, args.out_dir)
    if run_all or "fig3" in selected:
        plot_fig3(args.data_dir, args.out_dir)
    if run_all or "fig4" in selected:
        plot_fig4(args.data_dir, args.out_dir)
    if run_all or "fig5" in selected:
        plot_fig5(args.data_dir, args.out_dir)
    if run_all or "fig6" in selected:
        plot_fig6(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
