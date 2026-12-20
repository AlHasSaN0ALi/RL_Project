"""Deterministic evaluation harness for FleetMind AI v2 (5 robots, 16x16 warehouses).

Evaluates 4 controllers across all 9 (layout x load) cells x 25 fixed seeds:
  1. random       : uniform random lower bound
  2. greedy_bfs   : priority BFS + wait-on-conflict + worker & battery awareness
  3. mappo_rl     : pure decentralized CTDE MAPPO actor (argmax)
  4. mappo_hybrid : CTDE MAPPO actor + 1-step execution-time safety shield
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from fleetmind.agent import MAPPOAgent
from fleetmind.baselines import (
    BaseController,
    GreedyBFSController,
    RandomController,
    apply_safety_shield,
)
from fleetmind.config import (
    DEFAULT_MAX_STEPS,
    DEFAULT_MODEL_PATH,
    DEFAULT_N_ROBOTS,
    DEFAULT_N_WORKERS,
    EVAL_SEEDS,
    LAYOUTS,
    RESULTS_DIR,
    TASK_LOADS,
    set_global_seed,
)
from fleetmind.env import WarehouseEnv

METRICS_COLS = [
    "task_completion_rate",
    "urgent_completion_rate",
    "avg_task_completion_time",
    "total_travel_distance",
    "collision_count",
    "human_collisions",
    "waiting_time",
    "unfinished_tasks",
    "battery_stalls",
]


class MAPPOController(BaseController):
    """Evaluator wrapper around a trained CTDE MAPPO model (raw or safety-shielded)."""

    def __init__(self, model_path: str, shielded: bool = False) -> None:
        self.shielded = shielded
        self.name = "mappo_hybrid" if shielded else "mappo_rl"
        self.agent = MAPPOAgent.load(model_path, device="cpu")
        self.agent.network.eval()

    def select_actions(self, obs: np.ndarray, env: WarehouseEnv) -> np.ndarray:
        if self.shielded:
            logits = self.agent.get_logits(obs)
            return apply_safety_shield(logits, env)
        return self.agent.act_greedy(obs)


def run_episode(
    env: WarehouseEnv,
    controller: BaseController,
    seed: int,
) -> Dict[str, float]:
    obs, _ = env.reset(seed=seed)
    controller.reset(seed)
    terminated = False
    truncated = False
    total_reward = 0.0

    while not (terminated or truncated):
        actions = controller.select_actions(obs, env)
        obs, reward, terminated, truncated, _ = env.step(actions)
        total_reward += reward

    metrics = env.get_metrics()
    metrics["episode_reward"] = float(total_reward)
    return metrics


def evaluate_suite(
    controllers: List[BaseController],
    layouts: List[str] = LAYOUTS,
    task_loads: Dict[str, int] = TASK_LOADS,
    seeds: List[int] = EVAL_SEEDS,
    n_robots: int = DEFAULT_N_ROBOTS,
    n_workers: int = DEFAULT_N_WORKERS,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, object]] = []

    for layout in layouts:
        for load_name, n_tasks in task_loads.items():
            env = WarehouseEnv(
                layout_name=layout,
                n_robots=n_robots,
                n_tasks=n_tasks,
                n_workers=n_workers,
                max_steps=max_steps,
            )
            for ctrl in controllers:
                for seed in seeds:
                    m = run_episode(env, ctrl, seed)
                    row: Dict[str, object] = {
                        "layout": layout,
                        "load": load_name,
                        "n_tasks": n_tasks,
                        "controller": ctrl.name,
                        "seed": seed,
                    }
                    row.update(m)
                    rows.append(row)

    episodes_df = pd.DataFrame(rows)

    agg_rows: List[Dict[str, object]] = []
    for (layout, load_name, n_tasks, ctrl_name), group in episodes_df.groupby(
        ["layout", "load", "n_tasks", "controller"], sort=False
    ):
        entry: Dict[str, object] = {
            "layout": layout,
            "load": load_name,
            "n_tasks": int(n_tasks),
            "controller": ctrl_name,
            "n_episodes": int(len(group)),
        }
        for col in METRICS_COLS + ["episode_reward", "episode_steps", "avg_final_battery"]:
            entry[f"{col}_mean"] = float(group[col].mean())
            entry[f"{col}_std"] = float(group[col].std(ddof=0))
        agg_rows.append(entry)

    summary_df = pd.DataFrame(agg_rows)
    return episodes_df, summary_df


def format_summary_tables(summary_df: pd.DataFrame) -> str:
    n_ep = int(summary_df["n_episodes"].iloc[0]) if not summary_df.empty else len(EVAL_SEEDS)
    lines: List[str] = []
    lines.append("=" * 116)
    lines.append(f"FLEETMIND AI v2 — 16x16 5-ROBOT BENCHMARK SUMMARY (mean +/- std across {n_ep} fixed seeds)")
    lines.append("=" * 116)
    lines.append(
        f"{'Layout':<24} {'Load':<7} {'Controller':<13} "
        f"{'CompRate':>13} {'UrgRate':>9} {'AvgTime':>11} {'Travel':>11} {'Coll':>9} {'Wait':>10}"
    )
    lines.append("-" * 116)

    for layout in LAYOUTS:
        sub_l = summary_df[summary_df["layout"] == layout]
        if sub_l.empty:
            continue
        for load_name in TASK_LOADS:
            sub = sub_l[sub_l["load"] == load_name]
            if sub.empty:
                continue
            for _, row in sub.iterrows():
                lines.append(
                    f"{row['layout']:<24} {row['load']:<7} {row['controller']:<13} "
                    f"{row['task_completion_rate_mean']:5.3f}+/-{row['task_completion_rate_std']:5.3f} "
                    f"{row['urgent_completion_rate_mean']:9.3f} "
                    f"{row['avg_task_completion_time_mean']:5.1f}+/-{row['avg_task_completion_time_std']:4.1f} "
                    f"{row['total_travel_distance_mean']:5.1f}+/-{row['total_travel_distance_std']:4.1f} "
                    f"{row['collision_count_mean']:9.2f} "
                    f"{row['waiting_time_mean']:10.1f}"
                )
            lines.append("-" * 116)

    lines.append("\nOVERALL AVERAGES ACROSS ALL 9 (LAYOUT x LOAD) CELLS:")
    lines.append(
        f"{'Controller':<14} {'CompRate':>9} {'UrgRate':>8} {'AvgTime':>8} "
        f"{'Travel':>8} {'Coll':>7} {'HumColl':>8} {'Wait':>8} {'Unfin':>7} {'Reward':>9}"
    )
    lines.append("-" * 96)
    for ctrl_name, grp in summary_df.groupby("controller", sort=False):
        lines.append(
            f"{ctrl_name:<14} "
            f"{grp['task_completion_rate_mean'].mean():9.3f} "
            f"{grp['urgent_completion_rate_mean'].mean():8.3f} "
            f"{grp['avg_task_completion_time_mean'].mean():8.2f} "
            f"{grp['total_travel_distance_mean'].mean():8.2f} "
            f"{grp['collision_count_mean'].mean():7.2f} "
            f"{grp['human_collisions_mean'].mean():8.2f} "
            f"{grp['waiting_time_mean'].mean():8.2f} "
            f"{grp['unfinished_tasks_mean'].mean():7.2f} "
            f"{grp['episode_reward_mean'].mean():9.2f}"
        )
    lines.append("=" * 116)
    return "\n".join(lines)


def save_outputs(
    episodes_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    table_text: str,
    output_dir: str,
    prefix: str = "eval",
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    episodes_df.to_csv(os.path.join(output_dir, f"{prefix}_episodes.csv"), index=False)
    summary_df.to_csv(os.path.join(output_dir, f"{prefix}_summary.csv"), index=False)
    with open(os.path.join(output_dir, f"{prefix}_summary.txt"), "w", encoding="utf-8") as f:
        f.write(table_text + "\n")

    overall = {}
    for ctrl_name, grp in summary_df.groupby("controller", sort=False):
        overall[str(ctrl_name)] = {
            "task_completion_rate": round(float(grp["task_completion_rate_mean"].mean()), 4),
            "urgent_completion_rate": round(float(grp["urgent_completion_rate_mean"].mean()), 4),
            "avg_task_completion_time": round(float(grp["avg_task_completion_time_mean"].mean()), 2),
            "total_travel_distance": round(float(grp["total_travel_distance_mean"].mean()), 2),
            "collision_count": round(float(grp["collision_count_mean"].mean()), 2),
            "human_collisions": round(float(grp["human_collisions_mean"].mean()), 2),
            "waiting_time": round(float(grp["waiting_time_mean"].mean()), 2),
            "unfinished_tasks": round(float(grp["unfinished_tasks_mean"].mean()), 2),
            "episode_reward": round(float(grp["episode_reward_mean"].mean()), 2),
        }
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate FleetMind AI v2 controllers.")
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--save-csv", action="store_true")
    parser.add_argument("--data", type=str, default="", help="Optional read-only /data dir.")
    parser.add_argument("--out", "--output-dir", dest="output_dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--prefix", type=str, default="eval")
    parser.add_argument("--seeds", type=int, default=len(EVAL_SEEDS))
    args = parser.parse_args(argv)

    set_global_seed(EVAL_SEEDS[0], deterministic_cpu=True)
    t0 = time.perf_counter()

    if args.data:
        if os.path.isdir(args.data) and os.listdir(args.data):
            print(f"[INFO] Found files in {args.data}; running built-in 16x16 benchmark suite.")
        else:
            print(f"[INFO] {args.data} is empty or missing; using built-in synthetic scenarios.")

    controllers: List[BaseController] = [
        RandomController(),
        GreedyBFSController(),
    ]

    if not args.baselines_only:
        if os.path.exists(args.model_path):
            controllers.append(MAPPOController(args.model_path, shielded=False))
            controllers.append(MAPPOController(args.model_path, shielded=True))
        else:
            print(f"[WARN] Model not found at {args.model_path}; running baselines only.")

    seeds = EVAL_SEEDS[: args.seeds]
    episodes_df, summary_df = evaluate_suite(controllers, seeds=seeds)
    table_text = format_summary_tables(summary_df)
    print(table_text)

    if args.save_csv or args.output_dir != RESULTS_DIR:
        save_outputs(episodes_df, summary_df, table_text, args.output_dir, prefix=args.prefix)

    elapsed = time.perf_counter() - t0
    print(
        f"Device: CPU | Threads: {torch.get_num_threads()} | Robots: {DEFAULT_N_ROBOTS} | "
        f"Workers: {DEFAULT_N_WORKERS} | Seeds/cell: {len(seeds)} | Episodes: {len(episodes_df)}"
    )
    print(f"Elapsed time: {elapsed:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
