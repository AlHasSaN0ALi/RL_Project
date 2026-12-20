"""Publication-quality benchmark & layout figures for FleetMind AI v2."""

from __future__ import annotations

import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from fleetmind.config import LAYOUTS, RESULTS_DIR, TASK_LOADS
from fleetmind.layouts import get_layout

CTRL_ORDER = ["random", "greedy_bfs", "mappo_rl", "mappo_hybrid"]
CTRL_LABELS = {
    "random": "Random",
    "greedy_bfs": "Greedy BFS + Wait",
    "mappo_rl": "MAPPO (Raw)",
    "mappo_hybrid": "MAPPO + Safety Shield",
}
CTRL_COLORS = {
    "random": "#94a3b8",
    "greedy_bfs": "#2563eb",
    "mappo_rl": "#f97316",
    "mappo_hybrid": "#16a34a",
}


def plot_layouts_overview(out_dir: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    cmap = ListedColormap(["#f8fafc", "#1e293b", "#22c55e", "#3b82f6", "#eab308"])
    titles = {
        "fulfillment_aisles": "Fulfillment Aisles (16x16)",
        "cross_dock_hub": "Cross-Dock Hub (16x16)",
        "high_density_bottleneck": "High-Density Bottleneck (16x16)",
    }

    for ax, name in zip(axes, LAYOUTS):
        lay = get_layout(name)
        grid = np.zeros((lay.height, lay.width), dtype=int)
        grid[lay.obstacles] = 1
        for r, c in lay.pickup_cells:
            grid[r, c] = 2
        for r, c in lay.delivery_cells:
            grid[r, c] = 3
        for r, c in lay.charger_cells:
            grid[r, c] = 4

        ax.imshow(grid, cmap=cmap, vmin=0, vmax=4)
        ax.set_xticks(np.arange(-0.5, lay.width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, lay.height, 1), minor=True)
        ax.grid(which="minor", color="#cbd5e1", linewidth=0.5)
        ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
        ax.set_title(titles.get(name, name), fontsize=10, fontweight="bold")

    legend_items = [
        Patch(facecolor="#f8fafc", edgecolor="#cbd5e1", label="Free Floor"),
        Patch(facecolor="#1e293b", label="Rack / Wall (#)"),
        Patch(facecolor="#22c55e", label="Pickup (P)"),
        Patch(facecolor="#3b82f6", label="Delivery (D)"),
        Patch(facecolor="#eab308", label="Charger (C)"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=5, frameon=False, fontsize=9)
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    plt.savefig(os.path.join(out_dir, "layouts_overview.png"), dpi=160)
    plt.close(fig)


def plot_completion_comparison(summary_df: pd.DataFrame, out_dir: str) -> None:
    ctrls = [c for c in CTRL_ORDER if c in summary_df["controller"].unique()]
    cells = [(l, ld) for l in LAYOUTS for ld in TASK_LOADS]
    x = np.arange(len(cells))
    width = 0.8 / max(1, len(ctrls))

    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    for k, ctrl in enumerate(ctrls):
        means, stds = [], []
        for l, ld in cells:
            row = summary_df[
                (summary_df["layout"] == l)
                & (summary_df["load"] == ld)
                & (summary_df["controller"] == ctrl)
            ]
            means.append(float(row["task_completion_rate_mean"].iloc[0]) if not row.empty else 0.0)
            stds.append(float(row["task_completion_rate_std"].iloc[0]) if not row.empty else 0.0)
        offset = (k - (len(ctrls) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=2.5,
            label=CTRL_LABELS[ctrl],
            color=CTRL_COLORS[ctrl],
            alpha=0.9,
        )

    short_l = {
        "fulfillment_aisles": "aisles",
        "cross_dock_hub": "hub",
        "high_density_bottleneck": "bottleneck",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([f"{short_l[l]}\n({ld})" for l, ld in cells], fontsize=8.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Task Completion Rate (mean +/- std)")
    ax.set_title("Task Completion Rate Across All 9 (16x16, 5-Robot) Scenarios", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=len(ctrls), loc="upper center", frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "completion_rate_comparison.png"), dpi=160)
    plt.close(fig)


def plot_metrics_dashboard(summary_df: pd.DataFrame, out_dir: str) -> None:
    ctrls = [c for c in CTRL_ORDER if c in summary_df["controller"].unique()]
    cells = [(l, ld) for l in LAYOUTS for ld in TASK_LOADS]
    x = np.arange(len(cells))
    width = 0.8 / max(1, len(ctrls))
    short_l = {
        "fulfillment_aisles": "ais",
        "cross_dock_hub": "hub",
        "high_density_bottleneck": "bot",
    }
    labels = [f"{short_l[l]}/{ld[:3]}" for l, ld in cells]

    panels = [
        ("avg_task_completion_time_mean", "Avg Task Completion Time (steps, lower better)"),
        ("total_travel_distance_mean", "Total Travel Distance (cells, lower better)"),
        ("collision_count_mean", "Total Collisions (robot + human, lower better)"),
        ("waiting_time_mean", "Waiting / Congestion (agent-steps, lower better)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6))
    for ax, (col, title) in zip(axes.flat, panels):
        for k, ctrl in enumerate(ctrls):
            vals = []
            for l, ld in cells:
                row = summary_df[
                    (summary_df["layout"] == l)
                    & (summary_df["load"] == ld)
                    & (summary_df["controller"] == ctrl)
                ]
                vals.append(float(row[col].iloc[0]) if not row.empty else 0.0)
            offset = (k - (len(ctrls) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width * 0.92, color=CTRL_COLORS[ctrl], label=CTRL_LABELS[ctrl])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=len(ctrls), frameon=False, fontsize=9.5)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(out_dir, "metrics_dashboard.png"), dpi=160)
    plt.close(fig)


def plot_delta_heatmaps(summary_df: pd.DataFrame, out_dir: str) -> None:
    if "mappo_hybrid" not in summary_df["controller"].unique():
        return
    loads = list(TASK_LOADS.keys())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    specs = [
        ("task_completion_rate_mean", "Delta Completion Rate\n(MAPPO Hybrid - Greedy, + wins)", "RdYlGn", 0.15, True),
        ("total_travel_distance_mean", "Delta Travel Distance\n(MAPPO Hybrid - Greedy, - wins)", "RdYlGn_r", 150.0, False),
        ("avg_task_completion_time_mean", "Delta Avg Time (steps)\n(MAPPO Hybrid - Greedy, - wins)", "RdYlGn_r", 20.0, False),
    ]
    short_l = ["Aisles", "Cross-Dock", "Bottleneck"]

    for ax, (col, title, cmap_name, vmax, is_rate) in zip(axes, specs):
        mat = np.zeros((len(LAYOUTS), len(loads)))
        for i, l in enumerate(LAYOUTS):
            for j, ld in enumerate(loads):
                r_hyb = summary_df[
                    (summary_df["layout"] == l)
                    & (summary_df["load"] == ld)
                    & (summary_df["controller"] == "mappo_hybrid")
                ]
                r_grd = summary_df[
                    (summary_df["layout"] == l)
                    & (summary_df["load"] == ld)
                    & (summary_df["controller"] == "greedy_bfs")
                ]
                if not r_hyb.empty and not r_grd.empty:
                    mat[i, j] = float(r_hyb[col].iloc[0]) - float(r_grd[col].iloc[0])

        im = ax.imshow(mat, cmap=cmap_name, vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(loads)))
        ax.set_xticklabels([f"{ld}\n({TASK_LOADS[ld]})" for ld in loads], fontsize=8.5)
        ax.set_yticks(range(len(LAYOUTS)))
        ax.set_yticklabels(short_l, fontsize=8.5)
        ax.set_title(title, fontsize=9, fontweight="bold")
        for i in range(len(LAYOUTS)):
            for j in range(len(loads)):
                fmt = f"{mat[i, j]:+.3f}" if is_rate else f"{mat[i, j]:+.1f}"
                ax.text(j, i, fmt, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rl_vs_greedy_delta.png"), dpi=160)
    plt.close(fig)


def generate_all_plots(results_dir: str = RESULTS_DIR) -> None:
    os.makedirs(results_dir, exist_ok=True)
    plot_layouts_overview(results_dir)
    csv_path = os.path.join(results_dir, "eval_summary.csv")
    if os.path.exists(csv_path):
        summary_df = pd.read_csv(csv_path)
        plot_completion_comparison(summary_df, results_dir)
        plot_metrics_dashboard(summary_df, results_dir)
        plot_delta_heatmaps(summary_df, results_dir)


if __name__ == "__main__":
    generate_all_plots()
    print(f"Generated figures in {RESULTS_DIR}")
