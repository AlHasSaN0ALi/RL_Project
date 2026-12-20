"""CTDE MAPPO training script for FleetMind AI v2 (5 robots, 16x16 realistic warehouses)."""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.distributions import Categorical

from fleetmind.agent import MAPPOAgent
from fleetmind.baselines import apply_safety_shield
from fleetmind.config import (
    DEFAULT_MAX_STEPS,
    DEFAULT_MODEL_PATH,
    DEFAULT_N_ROBOTS,
    DEFAULT_N_WORKERS,
    EVAL_SEEDS,
    LAYOUTS,
    RESULTS_DIR,
    TASK_LOADS,
    TRAIN_SEED,
    set_global_seed,
)
from fleetmind.env import WarehouseEnv


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    t_steps, n_agents = rewards.shape
    advantages = np.zeros((t_steps, n_agents), dtype=np.float32)
    last_adv = np.zeros(n_agents, dtype=np.float32)

    for t in reversed(range(t_steps)):
        next_non_terminal = 1.0 - dones[t]
        next_values = last_values if t == t_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_values * next_non_terminal - values[t]
        last_adv = delta + gamma * gae_lambda * next_non_terminal * last_adv
        advantages[t] = last_adv

    returns = advantages + values
    return advantages, returns


# Held-out validation seeds disjoint from the 25 test seeds (EVAL_SEEDS = 1001..1025)
VAL_SEEDS: List[int] = [9001, 9002, 9003, 9004, 9005]


@torch.no_grad()
def quick_eval(agent: MAPPOAgent, n_seeds: int = 3) -> Dict[str, float]:
    """Fast deterministic validation across all 3 16x16 layouts at medium load (disjoint val seeds)."""
    agent.network.eval()
    raw_comp: List[float] = []
    raw_rew: List[float] = []
    raw_coll: List[float] = []
    hyb_comp: List[float] = []
    hyb_rew: List[float] = []
    seeds = VAL_SEEDS[:n_seeds]

    for layout in LAYOUTS:
        env = WarehouseEnv(
            layout_name=layout,
            n_robots=DEFAULT_N_ROBOTS,
            n_tasks=TASK_LOADS["medium"],
            n_workers=DEFAULT_N_WORKERS,
            max_steps=DEFAULT_MAX_STEPS,
        )
        for s in seeds:
            # Raw decentralized MAPPO
            obs, _ = env.reset(seed=s)
            ep_rew = 0.0
            done = False
            while not done:
                actions = agent.act_greedy(obs)
                obs, r, term, trunc, _ = env.step(actions)
                ep_rew += r
                done = term or trunc
            m = env.get_metrics()
            raw_comp.append(m["task_completion_rate"])
            raw_rew.append(ep_rew)
            raw_coll.append(m["collision_count"])

            # Safety-shielded MAPPO
            obs, _ = env.reset(seed=s)
            ep_rew_h = 0.0
            done = False
            while not done:
                logits = agent.get_logits(obs)
                actions = apply_safety_shield(logits, env)
                obs, r, term, trunc, _ = env.step(actions)
                ep_rew_h += r
                done = term or trunc
            mh = env.get_metrics()
            hyb_comp.append(mh["task_completion_rate"])
            hyb_rew.append(ep_rew_h)

    agent.network.train()
    return {
        "val_completion_rate": float(np.mean(raw_comp)),
        "val_reward": float(np.mean(raw_rew)),
        "val_collisions": float(np.mean(raw_coll)),
        "val_hybrid_completion_rate": float(np.mean(hyb_comp)),
        "val_hybrid_reward": float(np.mean(hyb_rew)),
    }


def save_training_curves(history_df: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    history_df.to_csv(os.path.join(out_dir, "training_curve.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    steps_k = history_df["env_steps"] / 1000.0

    axes[0].plot(steps_k, history_df["train_reward_mean"], alpha=0.45, color="#1f77b4", label="Train rollout")
    axes[0].plot(steps_k, history_df["val_reward"], color="#d62728", linewidth=2.0, label="Val MAPPO (raw)")
    axes[0].plot(steps_k, history_df["val_hybrid_reward"], color="#2ca02c", linewidth=2.0, linestyle="--", label="Val MAPPO (shielded)")
    axes[0].set_title("Episode Reward vs Environment Steps")
    axes[0].set_xlabel("Env Steps (thousands)")
    axes[0].set_ylabel("Mean Episode Reward")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(steps_k, history_df["train_completion_rate"], alpha=0.45, color="#1f77b4", label="Train rollout")
    axes[1].plot(steps_k, history_df["val_completion_rate"], color="#d62728", linewidth=2.0, label="Val MAPPO (raw)")
    axes[1].plot(steps_k, history_df["val_hybrid_completion_rate"], color="#2ca02c", linewidth=2.0, linestyle="--", label="Val MAPPO (shielded)")
    axes[1].set_title("Task Completion Rate vs Steps")
    axes[1].set_xlabel("Env Steps (thousands)")
    axes[1].set_ylabel("Completion Rate")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(steps_k, history_df["train_collisions"], alpha=0.45, color="#ff7f0e", label="Train rollout")
    axes[2].plot(steps_k, history_df["val_collisions"], color="#9467bd", linewidth=2.0, label="Val MAPPO (raw)")
    axes[2].set_title("Collisions per Episode vs Steps")
    axes[2].set_xlabel("Env Steps (thousands)")
    axes[2].set_ylabel("Mean Collisions")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_curves.png"), dpi=160)
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    set_global_seed(args.seed, deterministic_cpu=(args.device == "cpu"))
    rng = np.random.default_rng(args.seed)

    agent = MAPPOAgent(
        obs_dim=WarehouseEnv.OBS_DIM,
        global_state_dim=WarehouseEnv.GLOBAL_STATE_DIM,
        actor_hidden=args.actor_hidden,
        critic_hidden=args.critic_hidden,
        device=args.device,
    )
    optimizer = torch.optim.Adam(agent.network.parameters(), lr=args.lr, eps=1e-5)

    n_robots = args.n_robots
    rollout_steps = args.rollout_steps
    num_updates = max(1, args.total_steps // rollout_steps)
    load_values = list(TASK_LOADS.values())

    layout_probs = np.array([0.30, 0.30, 0.40], dtype=np.float64)

    def sample_scenario_env() -> WarehouseEnv:
        layout = LAYOUTS[int(rng.choice(len(LAYOUTS), p=layout_probs))]
        n_tasks = load_values[int(rng.integers(0, len(load_values)))]
        return WarehouseEnv(
            layout_name=layout,
            n_robots=n_robots,
            n_tasks=n_tasks,
            n_workers=DEFAULT_N_WORKERS,
            max_steps=DEFAULT_MAX_STEPS,
        )

    env = sample_scenario_env()
    ep_seed = int(rng.integers(100_000, 999_999))
    obs, _ = env.reset(seed=ep_seed)
    gs = WarehouseEnv.build_global_state(obs)

    ep_reward = 0.0
    history: List[Dict[str, float]] = []
    best_score = -1e9
    t_start = time.perf_counter()

    print(
        f"[MAPPO] Starting CTDE training on {args.device.upper()} | "
        f"robots={n_robots} | updates={num_updates} | rollout={rollout_steps} | "
        f"total_env_steps={num_updates * rollout_steps}"
    )

    for update in range(1, num_updates + 1):
        # Linear LR and entropy decay
        frac = 1.0 - (update - 1.0) / float(num_updates)
        cur_lr = args.lr * max(0.1, frac)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        cur_ent = args.ent_coef * max(0.25, frac)

        obs_buf = np.zeros((rollout_steps, n_robots, WarehouseEnv.OBS_DIM), dtype=np.float32)
        gs_buf = np.zeros((rollout_steps, n_robots, WarehouseEnv.GLOBAL_STATE_DIM), dtype=np.float32)
        act_buf = np.zeros((rollout_steps, n_robots), dtype=np.int64)
        logp_buf = np.zeros((rollout_steps, n_robots), dtype=np.float32)
        rew_buf = np.zeros((rollout_steps, n_robots), dtype=np.float32)
        val_buf = np.zeros((rollout_steps, n_robots), dtype=np.float32)
        done_buf = np.zeros((rollout_steps, n_robots), dtype=np.float32)

        ep_rewards_window: List[float] = []
        ep_comps_window: List[float] = []
        ep_colls_window: List[float] = []

        for step in range(rollout_steps):
            obs_buf[step] = obs
            gs_buf[step] = gs

            actions, logp, values = agent.act_stochastic(obs, gs)
            next_obs, team_r, term, trunc, info = env.step(actions)
            done = term or trunc

            act_buf[step] = actions
            logp_buf[step] = logp
            step_rew = info["agent_rewards"].copy()
            # Proper Gymnasium time-limit bootstrapping on truncation
            if trunc and not term:
                next_gs = WarehouseEnv.build_global_state(next_obs)
                step_rew = step_rew + args.gamma * agent.estimate_values(next_gs)
            rew_buf[step] = step_rew
            val_buf[step] = values
            done_buf[step] = 1.0 if done else 0.0
            ep_reward += team_r

            if done:
                m = info["metrics"]
                ep_rewards_window.append(ep_reward)
                ep_comps_window.append(m["task_completion_rate"])
                ep_colls_window.append(m["collision_count"])
                ep_reward = 0.0
                env = sample_scenario_env()
                ep_seed = int(rng.integers(100_000, 999_999))
                obs, _ = env.reset(seed=ep_seed)
            else:
                obs = next_obs
            gs = WarehouseEnv.build_global_state(obs)

        last_values = agent.estimate_values(gs)
        advantages, returns = compute_gae(
            rew_buf, val_buf, done_buf, last_values, args.gamma, args.gae_lambda
        )

        # Flatten (T, N, ...) -> (T*N, ...)
        b_obs = torch.as_tensor(obs_buf.reshape(-1, WarehouseEnv.OBS_DIM), device=agent.device)
        b_gs = torch.as_tensor(gs_buf.reshape(-1, WarehouseEnv.GLOBAL_STATE_DIM), device=agent.device)
        b_act = torch.as_tensor(act_buf.reshape(-1), device=agent.device)
        b_logp = torch.as_tensor(logp_buf.reshape(-1), device=agent.device)
        b_adv = torch.as_tensor(advantages.reshape(-1), device=agent.device)
        b_ret = torch.as_tensor(returns.reshape(-1), device=agent.device)

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        batch_size = b_obs.shape[0]
        inds = np.arange(batch_size)
        for _ in range(args.ppo_epochs):
            rng.shuffle(inds)
            for start in range(0, batch_size, args.minibatch_size):
                mb = inds[start : start + args.minibatch_size]
                logits, new_val = agent.network(b_obs[mb], b_gs[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(b_act[mb])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - b_logp[mb])
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()

                loss = pg_loss + args.vf_coef * v_loss - cur_ent * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.network.parameters(), args.max_grad_norm)
                optimizer.step()

        if update == 1 or update % args.eval_every == 0 or update == num_updates:
            val_stats = quick_eval(agent, n_seeds=3)
            env_steps = update * rollout_steps
            train_rew = float(np.mean(ep_rewards_window)) if ep_rewards_window else 0.0
            train_comp = float(np.mean(ep_comps_window)) if ep_comps_window else 0.0
            train_coll = float(np.mean(ep_colls_window)) if ep_colls_window else 0.0
            elapsed = time.perf_counter() - t_start

            row = {
                "update": float(update),
                "env_steps": float(env_steps),
                "elapsed_s": float(elapsed),
                "train_reward_mean": train_rew,
                "train_completion_rate": train_comp,
                "train_collisions": train_coll,
                **val_stats,
            }
            history.append(row)

            # Composite validation score: reward both raw quality and hybrid quality
            score = (
                120.0 * val_stats["val_completion_rate"]
                + 80.0 * val_stats["val_hybrid_completion_rate"]
                + 0.35 * val_stats["val_reward"]
                - 0.5 * val_stats["val_collisions"]
            )
            tag = ""
            if score > best_score:
                best_score = score
                agent.save(
                    args.model_path,
                    metadata={
                        "update": update,
                        "env_steps": env_steps,
                        "train_seed": args.seed,
                        "n_robots": n_robots,
                        "val_stats": val_stats,
                    },
                )
                tag = " *BEST*"

            print(
                f"Upd {update:3d}/{num_updates} | steps={env_steps:7d} | "
                f"train_comp={train_comp:.3f} | raw_val_comp={val_stats['val_completion_rate']:.3f} "
                f"raw_coll={val_stats['val_collisions']:5.1f} | "
                f"hyb_val_comp={val_stats['val_hybrid_completion_rate']:.3f} | "
                f"{elapsed:5.1f}s{tag}",
                flush=True,
            )

    history_df = pd.DataFrame(history)
    save_training_curves(history_df, args.results_dir)
    print(f"[MAPPO] Training complete in {time.perf_counter() - t_start:.1f}s. Best model: {args.model_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train CTDE MAPPO on FleetMind AI v2.")
    parser.add_argument("--total-steps", type=int, default=400_000)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--ppo-epochs", type=int, default=5)
    parser.add_argument("--actor-hidden", type=int, default=192)
    parser.add_argument("--critic-hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.012)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--n-robots", type=int, default=DEFAULT_N_ROBOTS)
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    args = parser.parse_args()
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
