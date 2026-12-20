"""Non-RL baseline controllers and PIBT execution-time safety shield for FleetMind AI v2."""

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


def _resolve_pibt(
    env: WarehouseEnv,
    ranked_candidates: List[List[Tuple[int, Coord]]],
) -> np.ndarray:
    """Resolve simultaneous 1-step actions via Priority Inheritance with Backtracking (PIBT).

    Guarantees:
    - Zero static wall collisions and zero collisions with current human worker positions.
    - Zero robot-robot vertex or head-on swap collisions.
    - Idle or lower-priority robots step aside when a higher-priority robot needs their cell,
      preventing corridor, doorway, and idle-robot deadlocks.
    - Battery-depleted robots and robots actively recharging on a charging bay stay pinned.
    """
    n = env.n_robots
    cur_pos: List[Coord] = [r.pos for r in env.robots]
    charger_set: Set[Coord] = set(env.layout.charger_cells)
    actions = np.full(n, ACTION_WAIT, dtype=np.int64)

    planned: Dict[int, Coord] = {}
    reserved_cells: Set[Coord] = set()
    reserved_edges: Set[Tuple[Coord, Coord]] = set()

    # Pre-pin robots that must stay stationary this step
    for i, r in enumerate(env.robots):
        stalled = env.enable_battery and r.battery <= 0.0
        actively_charging = (
            env.enable_battery and r.needs_charge and (r.pos in charger_set)
        )
        if stalled or actively_charging:
            actions[i] = ACTION_WAIT
            planned[i] = r.pos
            reserved_cells.add(r.pos)

    order = sorted(range(n), key=lambda i: env._robot_priority_key(env.robots[i]))

    def pibt(i: int, stack: Set[int]) -> bool:
        if i in planned:
            return True
        stack.add(i)
        pos = cur_pos[i]

        for act, nxt in ranked_candidates[i]:
            if nxt in reserved_cells:
                continue
            if nxt != pos and (nxt, pos) in reserved_edges:
                continue

            occupant: Optional[int] = None
            if nxt != pos:
                for j in range(n):
                    if j != i and j not in planned and cur_pos[j] == nxt:
                        occupant = j
                        break

            # Disallow cyclic pushes
            if occupant is not None and occupant in stack:
                continue

            reserved_cells.add(nxt)
            if nxt != pos:
                reserved_edges.add((pos, nxt))

            if occupant is not None:
                if pibt(occupant, stack):
                    actions[i] = act
                    planned[i] = nxt
                    stack.discard(i)
                    return True
                # Backtrack tentative reservation
                reserved_cells.discard(nxt)
                if nxt != pos:
                    reserved_edges.discard((pos, nxt))
                continue

            actions[i] = act
            planned[i] = nxt
            stack.discard(i)
            return True

        stack.discard(i)
        return False

    for i in order:
        if i in planned:
            continue
        if not pibt(i, set()):
            actions[i] = ACTION_WAIT
            planned[i] = cur_pos[i]
            reserved_cells.add(cur_pos[i])

    return actions


class GreedyBFSController(BaseController):
    """Strong rule-based baseline: priority BFS + PIBT yielding + worker & multi-charger awareness.

    Priority ordering:
    1. Carrying urgent > carrying normal > charging (lowest battery) > empty urgent > empty normal > idle.
    2. Shorter BFS distance to target, then lower robot_id.
    Uses PIBT priority-inheritance yielding so active robots can pass idle or lower-priority
    robots in narrow 1-cell corridors without deadlocking.
    """

    name = "greedy_bfs"

    def select_actions(self, obs: np.ndarray, env: WarehouseEnv) -> np.ndarray:
        layout = env.layout
        n = env.n_robots
        worker_cells: Set[Coord] = {w.pos for w in env.workers}
        charger_set: Set[Coord] = set(layout.charger_cells)
        pinned_robots: Set[Coord] = {
            rb.pos
            for rb in env.robots
            if (env.enable_battery and rb.battery <= 0.0)
            or (env.enable_battery and rb.needs_charge and rb.pos in charger_set)
        }
        ranked_candidates: List[List[Tuple[int, Coord]]] = []

        for i in range(n):
            r = env.robots[i]
            pos = r.pos
            target = env._get_target_for_robot(r)

            if target is None or pos == target:
                # Stay put by default, but keep valid adjacent cells as yield escapes if pushed
                cands: List[Tuple[int, Coord]] = [(ACTION_WAIT, pos)]
                for a in (0, 1, 2, 3):
                    dr, dc = ACTION_DELTAS[a]
                    nr, nc = pos[0] + dr, pos[1] + dc
                    if layout.is_free(nr, nc) and (nr, nc) not in worker_cells:
                        cands.append((a, (nr, nc)))
                ranked_candidates.append(cands)
                continue

            cur_d = layout.shortest_distance(pos, target)
            dyn_blocked = (worker_cells | pinned_robots) - {pos, target}

            # Check if at least one static-BFS-improving move is clear of dynamic blockers
            has_clear_static = False
            for a in (0, 1, 2, 3):
                dr, dc = ACTION_DELTAS[a]
                nr, nc = pos[0] + dr, pos[1] + dc
                if (
                    layout.is_free(nr, nc)
                    and (nr, nc) not in dyn_blocked
                    and layout.shortest_distance((nr, nc), target) < cur_d
                ):
                    has_clear_static = True
                    break

            dyn_d: Optional[Dict[Coord, int]] = None
            if not has_clear_static and dyn_blocked:
                cand_dyn = layout.dynamic_distances_to(target, dyn_blocked)
                if pos in cand_dyn:
                    dyn_d = cand_dyn

            ref_d = dyn_d[pos] if dyn_d is not None else cur_d
            scored: List[Tuple[int, int, int, Coord]] = []
            for a in (0, 1, 2, 3):
                dr, dc = ACTION_DELTAS[a]
                nr, nc = pos[0] + dr, pos[1] + dc
                nxt = (nr, nc)
                if not layout.is_free(nr, nc) or nxt in worker_cells:
                    continue
                if dyn_d is not None:
                    nd = dyn_d.get(nxt, ref_d + 2)
                else:
                    nd = layout.shortest_distance(nxt, target)
                # Prefer moving closer (0), then sidestepping equal dist (1),
                # then waiting (2), then stepping back to yield (3)
                rank = 0 if nd < ref_d else (1 if nd == ref_d else 3)
                scored.append((rank, nd, a, nxt))
            scored.append((2, ref_d, ACTION_WAIT, pos))
            scored.sort(key=lambda x: (x[0], x[1], x[2]))
            ranked_candidates.append([(act, nxt) for _, _, act, nxt in scored])

        return _resolve_pibt(env, ranked_candidates)


def apply_safety_shield(
    action_logits: np.ndarray,
    env: WarehouseEnv,
) -> np.ndarray:
    """Lightweight 1-step PIBT execution-time safety shield for hybrid MARL deployment.

    Ranks each robot's 5 valid actions by the learned MAPPO policy logits (highest first)
    and resolves multi-robot conflicts via priority inheritance, avoiding static walls,
    dynamic human workers, and robot-robot vertex/swap collisions & doorway deadlocks.
    """
    layout = env.layout
    n = env.n_robots
    worker_cells: Set[Coord] = {w.pos for w in env.workers}
    ranked_candidates: List[List[Tuple[int, Coord]]] = []

    for i in range(n):
        pos = env.robots[i].pos
        ordered_acts = np.argsort(-action_logits[i]).tolist()
        cands: List[Tuple[int, Coord]] = []
        for a in ordered_acts:
            a = int(a)
            dr, dc = ACTION_DELTAS[a]
            nr, nc = pos[0] + dr, pos[1] + dc
            nxt = (nr, nc)
            if a != ACTION_WAIT:
                if not layout.is_free(nr, nc) or nxt in worker_cells:
                    continue
            cands.append((a, nxt))
        if not cands:
            cands.append((ACTION_WAIT, pos))
        ranked_candidates.append(cands)

    return _resolve_pibt(env, ranked_candidates)
