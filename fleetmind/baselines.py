"""Non-RL baseline controllers and execution-time safety shield for FleetMind AI v2."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from fleetmind.config import (
    ACTION_DELTAS,
    ACTION_WAIT,
    N_ACTIONS,
)
from fleetmind.env import WarehouseEnv
from fleetmind.layouts import Coord


class BaseController:
    name: str = "base"

    def reset(self, seed: int) -> None:
        pass

    def select_actions(self, obs: np.ndarray, env: WarehouseEnv) -> np.ndarray:
        raise NotImplementedError


class RandomController(BaseController):
    """Uniform random action baseline (deterministically seeded)."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed + 10_000)

    def select_actions(self, obs: np.ndarray, env: WarehouseEnv) -> np.ndarray:
        return self._rng.integers(0, N_ACTIONS, size=env.n_robots, dtype=np.int64)


class GreedyBFSController(BaseController):
    """Strong rule-based baseline: priority BFS + wait-on-conflict + worker & battery awareness.

    Priority ordering:
    1. Carrying urgent > carrying normal > empty urgent > empty normal > charging.
    2. Shorter BFS distance to target, then lower robot_id.
    Higher-priority robots reserve their next cell and traversed edge; lower-priority robots
    pick the best conflict-free neighbor (avoiding static walls, reserved cells/edges, and
    human workers) or WAIT.
    """

    name = "greedy_bfs"

    def select_actions(self, obs: np.ndarray, env: WarehouseEnv) -> np.ndarray:
        layout = env.layout
        n = env.n_robots
        actions = np.full(n, ACTION_WAIT, dtype=np.int64)

        cur_pos: List[Coord] = [r.pos for r in env.robots]
        targets: List[Optional[Coord]] = [env._get_target_for_robot(r) for r in env.robots]
        worker_cells: Set[Coord] = {w.pos for w in env.workers}

        order = sorted(range(n), key=lambda i: env._robot_priority_key(env.robots[i]))

        reserved_cells: Set[Coord] = set()
        reserved_edges: Set[Tuple[Coord, Coord]] = set()
        planned_pos: Dict[int, Coord] = {}

        for i in order:
            pos = cur_pos[i]
            target = targets[i]

            if target is None or pos == target or (env.enable_battery and env.robots[i].battery <= 0.0):
                actions[i] = ACTION_WAIT
                reserved_cells.add(pos)
                planned_pos[i] = pos
                continue

            cur_d = layout.shortest_distance(pos, target)
            candidates: List[Tuple[int, int, Coord, int]] = []
            for a in (0, 1, 2, 3):
                dr, dc = ACTION_DELTAS[a]
                nr, nc = pos[0] + dr, pos[1] + dc
                if not layout.is_free(nr, nc) or (nr, nc) in worker_cells:
                    continue
                nd = layout.shortest_distance((nr, nc), target)
                rank = 0 if nd < cur_d else (1 if nd == cur_d else 2)
                candidates.append((rank, nd, (nr, nc), a))
            candidates.sort(key=lambda x: (x[0], x[1], x[3]))
            candidates.append((3, cur_d, pos, ACTION_WAIT))

            chosen_action = ACTION_WAIT
            chosen_next = pos
            for _, _, nxt, act in candidates:
                if nxt in reserved_cells:
                    continue
                if nxt != pos and (nxt, pos) in reserved_edges:
                    continue
                if nxt != pos and any(
                    j not in planned_pos and cur_pos[j] == nxt for j in range(n)
                ):
                    continue
                chosen_action = act
                chosen_next = nxt
                break

            actions[i] = chosen_action
            reserved_cells.add(chosen_next)
            if chosen_next != pos:
                reserved_edges.add((pos, chosen_next))
            planned_pos[i] = chosen_next

        return actions


def apply_safety_shield(
    action_logits: np.ndarray,
    env: WarehouseEnv,
) -> np.ndarray:
    """Lightweight 1-step execution-time safety shield for hybrid MARL deployment.

    Ranks each robot's 5 actions by the learned MAPPO policy logits (highest first) and
    selects the highest-scoring action that avoids walls, dynamic human workers, and
    imminent robot-robot vertex/swap collisions (priority-ordered).
    """
    layout = env.layout
    n = env.n_robots
    actions = np.full(n, ACTION_WAIT, dtype=np.int64)
    cur_pos: List[Coord] = [r.pos for r in env.robots]
    worker_cells: Set[Coord] = {w.pos for w in env.workers}

    order = sorted(range(n), key=lambda i: env._robot_priority_key(env.robots[i]))
    reserved_cells: Set[Coord] = set()
    reserved_edges: Set[Tuple[Coord, Coord]] = set()
    planned_pos: Dict[int, Coord] = {}

    for i in order:
        pos = cur_pos[i]
        if env.enable_battery and env.robots[i].battery <= 0.0:
            actions[i] = ACTION_WAIT
            reserved_cells.add(pos)
            planned_pos[i] = pos
            continue

        # Sort actions descending by learned policy preference
        ranked_actions = np.argsort(-action_logits[i]).tolist()
        chosen_action = ACTION_WAIT
        chosen_next = pos

        for a in ranked_actions:
            a = int(a)
            dr, dc = ACTION_DELTAS[a]
            nr, nc = pos[0] + dr, pos[1] + dc
            nxt = (nr, nc)
            if a != ACTION_WAIT:
                if not layout.is_free(nr, nc) or nxt in worker_cells:
                    continue
            if nxt in reserved_cells:
                continue
            if nxt != pos and (nxt, pos) in reserved_edges:
                continue
            if nxt != pos and any(
                j not in planned_pos and cur_pos[j] == nxt for j in range(n)
            ):
                continue
            chosen_action = a
            chosen_next = nxt
            break

        actions[i] = chosen_action
        reserved_cells.add(chosen_next)
        if chosen_next != pos:
            reserved_edges.add((pos, chosen_next))
        planned_pos[i] = chosen_next

    return actions
