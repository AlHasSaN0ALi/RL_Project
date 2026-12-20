"""FleetMind AI v2 — Interactive Multi-Agent Warehouse Coordination Platform (Streamlit Web App).

Container rules compliance (GHCR `web` kind):
- Binds to 0.0.0.0:8501, health path `/`, no login required.
- Tolerates an empty or missing `/data` directory.
- Writes simulation logs and metrics strictly to `/out` (or `FLEETMIND_OUT_DIR`),
  never modifying `/app` or running chown/chmod on `/out`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Rectangle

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
)
from fleetmind.env import WarehouseEnv
from fleetmind.evaluate import MAPPOController, run_episode
from fleetmind.layouts import WarehouseLayout, get_layout
from fleetmind.tasks import TASK_ASSIGNED, TASK_CARRIED, TASK_DONE, TASK_PENDING

DATA_DIR = os.environ.get("FLEETMIND_DATA_DIR", "/data")
OUT_DIR = os.environ.get("FLEETMIND_OUT_DIR", "/out")

st.set_page_config(
    page_title="FleetMind AI — Multi-Agent Warehouse RL",
    page_icon="🤖",
    layout="wide",
)


def _resolve_out_dir() -> Optional[str]:
    """Return a writable output directory (/out in container, fallback locally)."""
    for candidate in (OUT_DIR, os.path.join(RESULTS_DIR, "web_out")):
        try:
            if os.path.isdir(candidate) and os.access(candidate, os.W_OK):
                return candidate
            if candidate != "/out":
                os.makedirs(candidate, exist_ok=True)
                return candidate
        except OSError:
            continue
    return None


def _log_run_to_out(record: Dict[str, object]) -> Optional[str]:
    """Persist run JSON and append to session_log.csv inside /out."""
    out_root = _resolve_out_dir()
    if out_root is None:
        return None
    try:
        runs_dir = os.path.join(out_root, "runs")
        os.makedirs(runs_dir, exist_ok=True)
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        json_path = os.path.join(runs_dir, f"run_{ts}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

        csv_path = os.path.join(out_root, "session_log.csv")
        flat = {
            "timestamp_utc": ts,
            "layout": record["layout"],
            "n_robots": record["n_robots"],
            "n_tasks": record["n_tasks"],
            "n_workers": record["n_workers"],
            "controller": record["controller"],
            "seed": record["seed"],
            **{k: v for k, v in record["metrics"].items() if isinstance(v, (int, float))},
        }
        df_row = pd.DataFrame([flat])
        write_header = not os.path.exists(csv_path)
        df_row.to_csv(csv_path, mode="a", header=write_header, index=False)
        return json_path
    except OSError:
        return None


def _bootstrap_out_summary() -> None:
    """Copy precomputed benchmark metrics.json to /out once per session so /out is non-empty."""
    if st.session_state.get("_out_bootstrapped"):
        return
    st.session_state["_out_bootstrapped"] = True
    out_root = _resolve_out_dir()
    src = os.path.join(RESULTS_DIR, "metrics.json")
    if out_root and os.path.exists(src):
        try:
            with open(src, "r", encoding="utf-8") as f:
                data = json.load(f)
            with open(os.path.join(out_root, "benchmark_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except OSError:
            pass


@st.cache_resource
def load_controllers() -> Dict[str, BaseController]:
    ctrls: Dict[str, BaseController] = {
        "Greedy BFS + Wait (Baseline)": GreedyBFSController(),
        "Random (Lower Bound)": RandomController(),
    }
    if os.path.exists(DEFAULT_MODEL_PATH):
        ctrls = {
            "MAPPO + Safety Shield (Hybrid RL)": MAPPOController(DEFAULT_MODEL_PATH, shielded=True),
            "MAPPO Raw (Decentralized RL)": MAPPOController(DEFAULT_MODEL_PATH, shielded=False),
            **ctrls,
        }
    return ctrls


def render_warehouse_figure(env: WarehouseEnv, title: str = "") -> plt.Figure:
    """Render a crisp 16x16 warehouse state figure with robots, workers, tasks, and batteries."""
    lay = env.layout
    h, w = lay.height, lay.width
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_facecolor("#f8fafc")

    # Draw grid tiles
    for r in range(h):
        for c in range(w):
            if lay.obstacles[r, c]:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#1e293b", edgecolor="#334155", lw=0.6))
            else:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#f8fafc", edgecolor="#e2e8f0", lw=0.4))

    for r, c in lay.pickup_cells:
        ax.add_patch(Rectangle((c - 0.46, r - 0.46), 0.92, 0.92, facecolor="#dcfce7", edgecolor="#16a34a", lw=1.2))
        ax.text(c, r, "P", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#15803d")

    for r, c in lay.delivery_cells:
        ax.add_patch(Rectangle((c - 0.46, r - 0.46), 0.92, 0.92, facecolor="#dbeafe", edgecolor="#2563eb", lw=1.2))
        ax.text(c, r, "D", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1d4ed8")

    for r, c in lay.charger_cells:
        ax.add_patch(Rectangle((c - 0.46, r - 0.46), 0.92, 0.92, facecolor="#fef9c3", edgecolor="#ca8a04", lw=1.2))
        ax.text(c, r, "C", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#a16207")

    # Highlight active urgent pickup targets
    for t in env.tasks:
        if t.status in (TASK_PENDING, TASK_ASSIGNED) and t.is_urgent:
            pr, pc = t.pickup
            ax.add_patch(Rectangle((pc - 0.48, pr - 0.48), 0.96, 0.96, fill=False, edgecolor="#dc2626", lw=2.0, linestyle="--"))

    # Draw dynamic human workers
    for wk in env.workers:
        wr, wc = wk.pos
        ax.add_patch(FancyBboxPatch((wc - 0.34, wr - 0.34), 0.68, 0.68, boxstyle="round,pad=0.05", facecolor="#f43f5e", edgecolor="#881337", lw=1.4, zorder=4))
        ax.text(wc, wr, "H", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white", zorder=5)

    # Draw robots with carrying ring + mini battery bar
    robot_colors = ["#0ea5e9", "#8b5cf6", "#f59e0b", "#10b981", "#ec4899", "#6366f1"]
    for rb in env.robots:
        rr, rc = rb.pos
        col = robot_colors[rb.robot_id % len(robot_colors)]
        edge = "#facc15" if rb.carrying_task_id is not None else "#0f172a"
        lw = 2.6 if rb.carrying_task_id is not None else 1.4
        ax.add_patch(Circle((rc, rr), radius=0.37, facecolor=col, edgecolor=edge, lw=lw, zorder=6))
        ax.text(rc, rr - 0.03, f"R{rb.robot_id}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=7)
        # Battery bar under robot
        bat_frac = np.clip(rb.battery / 100.0, 0.0, 1.0)
        bat_col = "#22c55e" if bat_frac > 0.4 else ("#f59e0b" if bat_frac > 0.2 else "#ef4444")
        ax.add_patch(Rectangle((rc - 0.34, rr + 0.32), 0.68, 0.11, facecolor="#334155", edgecolor="none", zorder=7))
        ax.add_patch(Rectangle((rc - 0.34, rr + 0.32), 0.68 * bat_frac, 0.11, facecolor=bat_col, edgecolor="none", zorder=8))

    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

    legend_items = [
        Patch(facecolor="#1e293b", label="Rack (#)"),
        Patch(facecolor="#dcfce7", edgecolor="#16a34a", label="Pickup (P)"),
        Patch(facecolor="#dbeafe", edgecolor="#2563eb", label="Delivery (D)"),
        Patch(facecolor="#fef9c3", edgecolor="#ca8a04", label="Charger (C)"),
        Patch(facecolor="#f43f5e", label="Human Worker (H)"),
        Patch(facecolor="#0ea5e9", edgecolor="#facc15", label="Robot (Gold=Carrying)"),
    ]
    ax.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=8)
    plt.tight_layout()
    return fig


def _describe_robot_status(env: WarehouseEnv, r) -> str:
    charger_set = set(env.layout.charger_cells)
    if env.enable_battery and r.battery <= 0.0:
        return "Battery Stalled"
    if env.enable_battery and r.needs_charge:
        if r.pos in charger_set:
            return f"Charging @ {r.pos}"
        tgt = env._get_target_for_robot(r)
        return f"To Charger {tgt}" if tgt is not None else "Seeking Charger"
    if r.carrying_task_id is not None:
        t = env.tasks[r.carrying_task_id]
        return f"Carrying{' (Urgent)' if t.is_urgent else ''} -> {t.delivery}"
    if r.assigned_task_id is not None:
        t = env.tasks[r.assigned_task_id]
        return f"To Pickup{' (Urgent)' if t.is_urgent else ''} -> {t.pickup}"
    if env.enable_battery and r.pos in charger_set:
        return "Vacating Charger"
    return "Idle"


def _simulate_trajectory(
    env: WarehouseEnv,
    controller: BaseController,
    seed: int,
    max_frames: int = 200,
) -> Tuple[List[Dict[str, object]], Dict[str, float], float]:
    """Run an episode and record lightweight snapshots for interactive scrubbing/playback."""
    obs, _ = env.reset(seed=seed)
    controller.reset(seed)
    total_rew = 0.0
    snapshots = []

    def snap(step_i: int) -> Dict[str, object]:
        return {
            "step": step_i,
            "robots": [
                (
                    r.robot_id,
                    r.pos,
                    r.carrying_task_id,
                    round(r.battery, 1),
                    r.needs_charge,
                    _describe_robot_status(env, r),
                )
                for r in env.robots
            ],
            "workers": [(w.worker_id, w.pos) for w in env.workers],
            "task_statuses": [t.status for t in env.tasks],
            "metrics": env.get_metrics(),
            "cum_reward": round(total_rew, 2),
        }

    snapshots.append(snap(0))
    done = False
    step_i = 0
    while not done and step_i < max_frames:
        actions = controller.select_actions(obs, env)
        obs, rew, term, trunc, _ = env.step(actions)
        total_rew += rew
        step_i += 1
        done = term or trunc
        snapshots.append(snap(step_i))

    metrics = env.get_metrics()
    metrics["episode_reward"] = float(total_rew)
    return snapshots, metrics, total_rew


def _apply_snapshot_to_env(env: WarehouseEnv, snapshot: Dict[str, object]) -> None:
    """Restore robot, worker, and task states from a snapshot for accurate visual rendering."""
    for rb_tuple in snapshot["robots"]:
        rid, pos, carrying, bat, needs_ch = rb_tuple[:5]
        env.robots[rid].pos = pos
        env.robots[rid].carrying_task_id = carrying
        env.robots[rid].battery = bat
        env.robots[rid].needs_charge = needs_ch
    for wid, wpos in snapshot["workers"]:
        if wid < len(env.workers):
            env.workers[wid].pos = wpos
    task_statuses = snapshot.get("task_statuses")
    if task_statuses is not None:
        for t, st_code in zip(env.tasks, task_statuses):
            t.status = st_code


def main() -> None:
    _bootstrap_out_summary()
    controllers = load_controllers()

    st.title("🤖 FleetMind AI — Multi-Agent Warehouse RL Platform")
    st.caption(
        "DSAI 402 Reinforcement Learning | Innovator / Entrepreneur Track | "
        "16×16 Multi-Zone Warehouses • 5 Robots • Dynamic Human Pickers • Battery & Charging • CTDE MAPPO"
    )

    # Sidebar: scenario configuration
    with st.sidebar:
        st.header("⚙️ Scenario Configurator")
        layout_name = st.selectbox("Warehouse Layout (16×16)", LAYOUTS, index=0)
        n_robots = st.slider("Number of Robots", min_value=2, max_value=6, value=DEFAULT_N_ROBOTS)
        n_tasks = st.slider("Task Load (Orders)", min_value=4, max_value=24, value=TASK_LOADS["medium"], step=2)
        n_workers = st.slider("Dynamic Human Pickers", min_value=0, max_value=4, value=DEFAULT_N_WORKERS)
        enable_battery = st.checkbox("Enable Battery & Charging Bays", value=True)
        staggered_tasks = st.checkbox("Staggered Order Waves + Urgent Tasks", value=True)
        seed = st.number_input("Evaluation Seed", min_value=1, max_value=99999, value=EVAL_SEEDS[0], step=1)
        ctrl_label = st.selectbox("Active Controller", list(controllers.keys()), index=0)

        st.divider()
        data_files = os.listdir(DATA_DIR) if os.path.isdir(DATA_DIR) else []
        st.caption(f"📁 `/data`: {len(data_files)} file(s) | 📤 `/out`: `{_resolve_out_dir() or 'read-only'}`")

    tab_sim, tab_compare, tab_custom, tab_bench, tab_innov = st.tabs(
        [
            "🎮 Live Simulator",
            "⚖️ Head-to-Head Comparison",
            "🧱 Custom Layout Editor",
            "📊 Benchmark & Training Curves",
            "🚀 Innovator Pitch & Feasibility",
        ]
    )

    # --- TAB 1: Live Interactive Simulator ---
    with tab_sim:
        col_btn1, col_btn2, col_btn3 = st.columns([1.2, 1.0, 2.2])
        with col_btn1:
            run_clicked = st.button("▶️ Run & Animate Simulation", type="primary", use_container_width=True)
        with col_btn2:
            replay_clicked = st.button("🔁 Replay Animation", use_container_width=True)
        with col_btn3:
            fps = st.slider("Animation Speed (FPS)", min_value=2, max_value=20, value=8, step=1)

        if run_clicked or "sim_snapshots" not in st.session_state:
            env = WarehouseEnv(
                layout_name=layout_name,
                n_robots=n_robots,
                n_tasks=n_tasks,
                n_workers=n_workers,
                max_steps=DEFAULT_MAX_STEPS,
                enable_battery=enable_battery,
                staggered_tasks=staggered_tasks,
            )
            ctrl = controllers[ctrl_label]
            snaps, final_m, total_r = _simulate_trajectory(env, ctrl, int(seed))
            st.session_state["sim_snapshots"] = snaps
            st.session_state["sim_final_metrics"] = final_m
            st.session_state["sim_meta"] = {
                "layout": layout_name,
                "n_robots": n_robots,
                "n_tasks": n_tasks,
                "n_workers": n_workers,
                "enable_battery": enable_battery,
                "staggered_tasks": staggered_tasks,
                "controller": ctrl.name,
                "seed": int(seed),
            }
            if run_clicked:
                saved = _log_run_to_out({**st.session_state["sim_meta"], "metrics": final_m})
                if saved:
                    st.toast(f"Saved run log to {saved}")

        snaps = st.session_state["sim_snapshots"]
        meta = st.session_state["sim_meta"]
        final_m = st.session_state["sim_final_metrics"]

        m_cols = st.columns(6)
        m_cols[0].metric("Completion Rate", f"{final_m['task_completion_rate']*100:.1f}%")
        m_cols[1].metric("Urgent Rate", f"{final_m['urgent_completion_rate']*100:.1f}%")
        m_cols[2].metric("Avg Time", f"{final_m['avg_task_completion_time']:.1f} steps")
        m_cols[3].metric("Travel Dist", f"{final_m['total_travel_distance']:.0f} cells")
        m_cols[4].metric("Collisions", f"{final_m['collision_count']:.0f}")
        m_cols[5].metric("Episode Reward", f"{final_m['episode_reward']:.1f}")

        vis_env = WarehouseEnv(
            layout_name=meta["layout"],
            n_robots=meta["n_robots"],
            n_tasks=meta["n_tasks"],
            n_workers=meta["n_workers"],
            max_steps=DEFAULT_MAX_STEPS,
            enable_battery=meta["enable_battery"],
            staggered_tasks=meta["staggered_tasks"],
        )
        vis_env.reset(seed=meta["seed"])

        left, right = st.columns([1.35, 1.0])
        with left:
            step_idx = st.slider("Inspect Episode Step (Scrubber)", 0, len(snaps) - 1, len(snaps) - 1)
            canvas_slot = st.empty()
        with right:
            st.subheader("Fleet Telemetry (Live)")
            table_slot = st.empty()
            st.subheader("Step Metrics")
            metrics_slot = st.empty()

        def _render_frame(idx: int) -> None:
            _apply_snapshot_to_env(vis_env, snaps[idx])
            fig = render_warehouse_figure(
                vis_env,
                title=f"{meta['layout']} | {meta['controller']} | Step {idx}/{len(snaps)-1}",
            )
            canvas_slot.pyplot(fig, use_container_width=True)
            plt.close(fig)

            robot_rows = [
                {
                    "Robot": f"R{rb[0]}",
                    "Pos": str(rb[1]),
                    "Status": rb[5] if len(rb) > 5 else ("Charging" if rb[4] else ("Carrying" if rb[2] is not None else "Idle")),
                    "Battery %": f"{rb[3]:.1f}%",
                }
                for rb in snaps[idx]["robots"]
            ]
            table_slot.dataframe(pd.DataFrame(robot_rows), use_container_width=True, hide_index=True)

            sm = snaps[idx]["metrics"]
            metrics_slot.json(
                {
                    "step": idx,
                    "completed_rate": round(sm["task_completion_rate"], 3),
                    "unfinished_tasks": int(sm["unfinished_tasks"]),
                    "robot_collisions": int(sm["robot_collisions"]),
                    "human_collisions": int(sm["human_collisions"]),
                    "waiting_time": int(sm["waiting_time"]),
                    "charging_steps": int(sm["charging_steps"]),
                    "battery_stalls": int(sm["battery_stalls"]),
                    "cumulative_reward": snaps[idx]["cum_reward"],
                }
            )

        if run_clicked or replay_clicked:
            delay = 1.0 / float(fps)
            # Play every step smoothly (or every 2nd step for fast speeds)
            stride = 1 if fps <= 12 else 2
            frame_indices = list(range(0, len(snaps), stride))
            if frame_indices[-1] != len(snaps) - 1:
                frame_indices.append(len(snaps) - 1)
            for idx in frame_indices:
                _render_frame(idx)
                time.sleep(delay)
        else:
            _render_frame(step_idx)

    # --- TAB 2: Head-to-Head Comparison ---
    with tab_compare:
        st.subheader("Compare All Controllers on the Exact Same Scenario & Seed")
        if st.button("⚖️ Run Head-to-Head Comparison", type="primary"):
            rows = []
            for label, ctrl in controllers.items():
                env = WarehouseEnv(
                    layout_name=layout_name,
                    n_robots=n_robots,
                    n_tasks=n_tasks,
                    n_workers=n_workers,
                    max_steps=DEFAULT_MAX_STEPS,
                    enable_battery=enable_battery,
                    staggered_tasks=staggered_tasks,
                )
                m = run_episode(env, ctrl, int(seed))
                rows.append(
                    {
                        "Controller": label,
                        "Completion Rate": round(m["task_completion_rate"], 3),
                        "Urgent Rate": round(m["urgent_completion_rate"], 3),
                        "Avg Time": round(m["avg_task_completion_time"], 1),
                        "Travel Dist": int(m["total_travel_distance"]),
                        "Collisions": int(m["collision_count"]),
                        "Human Coll": int(m["human_collisions"]),
                        "Wait Steps": int(m["waiting_time"]),
                        "Reward": round(m["episode_reward"], 2),
                    }
                )
                _log_run_to_out(
                    {
                        "layout": layout_name,
                        "n_robots": n_robots,
                        "n_tasks": n_tasks,
                        "n_workers": n_workers,
                        "controller": ctrl.name,
                        "seed": int(seed),
                        "metrics": m,
                    }
                )
            comp_df = pd.DataFrame(rows)
            st.session_state["comp_df"] = comp_df

        if "comp_df" in st.session_state:
            st.dataframe(st.session_state["comp_df"], use_container_width=True, hide_index=True)
            st.bar_chart(st.session_state["comp_df"].set_index("Controller")[["Completion Rate", "Urgent Rate"]])
        else:
            st.info("Click **Run Head-to-Head Comparison** to benchmark all controllers side-by-side on the sidebar scenario.")

    # --- TAB 3: Custom Layout Editor ---
    with tab_custom:
        st.subheader("Configure a Custom Warehouse Map")
        st.caption("Edit the 16×16 ASCII grid directly (`.` floor, `#` rack/wall, `P` pickup, `D` delivery, `C` charger) and test any controller on your custom warehouse.")
        base_rows = "\n".join(get_layout(layout_name).to_raw_rows())
        # Optionally load a custom ASCII layout file mounted read-only in /data
        data_txt_files = []
        if os.path.isdir(DATA_DIR):
            try:
                data_txt_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".txt"))
            except OSError:
                data_txt_files = []
        if data_txt_files:
            chosen_data_file = st.selectbox(
                "Load layout from /data (optional)",
                ["(Use sidebar layout)"] + data_txt_files,
            )
            if chosen_data_file != "(Use sidebar layout)":
                try:
                    with open(os.path.join(DATA_DIR, chosen_data_file), "r", encoding="utf-8") as df:
                        base_rows = df.read().strip()
                except OSError:
                    st.warning(f"Could not read {chosen_data_file} from {DATA_DIR}.")
        grid_text = st.text_area("Warehouse Grid", value=base_rows, height=340)
        if st.button("🧱 Test Custom Layout", type="primary"):
            try:
                lines = [ln.strip() for ln in grid_text.strip().splitlines() if ln.strip()]
                custom_lay = WarehouseLayout.from_raw_rows("custom_user_warehouse", lines)
                c_env = WarehouseEnv(
                    custom_layout=custom_lay,
                    n_robots=n_robots,
                    n_tasks=n_tasks,
                    n_workers=n_workers,
                    max_steps=DEFAULT_MAX_STEPS,
                    enable_battery=enable_battery,
                    staggered_tasks=staggered_tasks,
                )
                ctrl = controllers[ctrl_label]
                _, cm, _ = _simulate_trajectory(c_env, ctrl, int(seed))
                _log_run_to_out(
                    {
                        "layout": "custom_user_warehouse",
                        "n_robots": n_robots,
                        "n_tasks": n_tasks,
                        "n_workers": n_workers,
                        "controller": ctrl.name,
                        "seed": int(seed),
                        "metrics": cm,
                    }
                )
                c1, c2 = st.columns([1.2, 1.0])
                with c1:
                    fig = render_warehouse_figure(c_env, title=f"Custom Layout Final State ({ctrl.name})")
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                with c2:
                    st.success("Custom warehouse validated and simulated successfully!")
                    st.json({k: round(v, 3) for k, v in cm.items()})
            except Exception as exc:
                st.error(f"Invalid custom layout: {exc}")

    # --- TAB 4: Precomputed Benchmark & Training Curves ---
    with tab_bench:
        st.subheader("Full 9-Scenario × 25-Seed Benchmark (16×16, 5 Robots, 2 Human Workers)")
        summary_csv = os.path.join(RESULTS_DIR, "eval_summary.csv")
        if os.path.exists(summary_csv):
            df_sum = pd.read_csv(summary_csv)
            overall = (
                df_sum.groupby("controller", sort=False)[
                    [
                        "task_completion_rate_mean",
                        "urgent_completion_rate_mean",
                        "avg_task_completion_time_mean",
                        "total_travel_distance_mean",
                        "collision_count_mean",
                        "human_collisions_mean",
                        "waiting_time_mean",
                        "episode_reward_mean",
                    ]
                ]
                .mean()
                .round(3)
            )
            st.markdown("**Overall Averages Across All 9 Scenarios (225 episodes per controller):**")
            st.dataframe(overall, use_container_width=True)

            with st.expander("View Per-Scenario Breakdown Table"):
                st.dataframe(df_sum.round(3), use_container_width=True, hide_index=True)

        img_pairs = [
            ("training_curves.png", "CTDE MAPPO Training & Validation Curves"),
            ("completion_rate_comparison.png", "Task Completion Rate Across All 9 Scenarios"),
            ("metrics_dashboard.png", "Efficiency, Collisions, and Congestion Dashboard"),
            ("rl_vs_greedy_delta.png", "Honest Delta Heatmaps (MAPPO Hybrid minus Greedy BFS)"),
            ("layouts_overview.png", "Three 16×16 Multi-Zone Warehouse Layouts"),
        ]
        for fname, caption in img_pairs:
            fpath = os.path.join(RESULTS_DIR, fname)
            if os.path.exists(fpath):
                st.image(fpath, caption=caption, use_container_width=True)

    # --- TAB 5: Innovator / Entrepreneur Pitch & Feasibility ---
    with tab_innov:
        st.subheader("Innovator / Entrepreneur Perspective")
        st.markdown(
            """
            - **Who has this problem:** Small-to-mid-sized 3PL fulfillment centers, e-commerce warehouses, and AMR integrators who need to test fleet sizing, aisle geometry, charging placement, and routing policies before investing in physical robot fleets.
            - **What they do today:** Static rule-based heuristics (shortest-path + wait-on-conflict or proprietary reservation tables). These are collision-free and predictable, but rigid under demand spikes, urgent orders, and changing layouts.
            - **Why Hybrid MARL helps (and honest failure analysis):** Pure decentralized RL learns efficient multi-robot movement and reduces unnecessary travel, but under deterministic argmax execution it still suffers occasional collision deadlocks in 1-cell bottlenecks. Pairing our **CTDE MAPPO** policy with a lightweight **1-step execution-time safety shield** combines learned routing efficiency with **zero-collision safety** around both robots and human workers.
            - **What scaling would take:** Larger 50×50+ facilities, 20–100+ heterogeneous robots, continuous kinematics / ROS2-Gazebo digital twins, real historical order logs, and pilot validation with warehouse operations managers (commercial readiness is not yet established).
            """
        )


if __name__ == "__main__":
    main()
