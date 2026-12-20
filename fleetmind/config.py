"""Central configuration, hyperparameters, and deterministic seeding for FleetMind AI v2."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch

# Locked benchmark matrix: 3 realistic 16x16 warehouse layouts x 3 task loads
LAYOUTS: List[str] = [
    "fulfillment_aisles",
    "cross_dock_hub",
    "high_density_bottleneck",
]

TASK_LOADS: Dict[str, int] = {
    "low": 8,
    "medium": 14,
    "high": 20,
}

DEFAULT_N_ROBOTS: int = 5
DEFAULT_N_WORKERS: int = 2
DEFAULT_MAX_STEPS: int = 200

# Battery & charging parameters
BATTERY_MAX: float = 100.0
BATTERY_MOVE_DRAIN: float = 0.55
BATTERY_CARRY_DRAIN: float = 0.85
BATTERY_WAIT_DRAIN: float = 0.08
BATTERY_CHARGE_RATE: float = 10.0
BATTERY_LOW_THRESHOLD: float = 25.0
BATTERY_CRITICAL_THRESHOLD: float = 15.0
BATTERY_RESUME_THRESHOLD: float = 85.0

# 25 fixed, reproducible evaluation seeds shared across all layouts x loads x controllers
EVAL_SEEDS: List[int] = list(range(1001, 1026))
TRAIN_SEED: int = 42

# Paths (relative to repo root)
REPO_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR: str = os.path.join(REPO_ROOT, "models")
RESULTS_DIR: str = os.path.join(REPO_ROOT, "results")
REPORT_DIR: str = os.path.join(REPO_ROOT, "report")
DEFAULT_MODEL_PATH: str = os.path.join(MODELS_DIR, "mappo_fleetmind.pt")

# Action definitions
ACTION_NORTH = 0
ACTION_SOUTH = 1
ACTION_EAST = 2
ACTION_WEST = 3
ACTION_WAIT = 4
N_ACTIONS = 5

ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
    ACTION_NORTH: (-1, 0),
    ACTION_SOUTH: (1, 0),
    ACTION_EAST: (0, 1),
    ACTION_WEST: (0, -1),
    ACTION_WAIT: (0, 0),
}
ACTION_NAMES: Dict[int, str] = {
    ACTION_NORTH: "N",
    ACTION_SOUTH: "S",
    ACTION_EAST: "E",
    ACTION_WEST: "W",
    ACTION_WAIT: "WAIT",
}


@dataclass(frozen=True)
class RewardConfig:
    step_penalty: float = -0.015
    progress_shaping: float = 0.08
    pickup_bonus: float = 2.0
    delivery_bonus: float = 7.0
    urgent_delivery_bonus: float = 3.0
    team_finish_bonus: float = 4.0
    collision_penalty: float = -2.5
    human_collision_penalty: float = -4.0
    invalid_move_penalty: float = -0.25
    idle_wait_penalty: float = -0.02
    battery_depleted_penalty: float = -0.5
    charging_bonus: float = 0.15


@dataclass(frozen=True)
class EnvConfig:
    layout_name: str = "fulfillment_aisles"
    n_robots: int = DEFAULT_N_ROBOTS
    n_tasks: int = 14
    n_workers: int = DEFAULT_N_WORKERS
    max_steps: int = DEFAULT_MAX_STEPS
    enable_battery: bool = True
    rewards: RewardConfig = field(default_factory=RewardConfig)


def set_global_seed(seed: int, deterministic_cpu: bool = True) -> None:
    """Fix all RNG seeds and force single-threaded deterministic CPU execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic_cpu:
        torch.set_num_threads(1)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
