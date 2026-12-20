"""Gymnasium-compatible realistic multi-agent 2D warehouse environment (FleetMind AI v2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from fleetmind.config import (
    ACTION_DELTAS,
    ACTION_WAIT,
    BATTERY_CARRY_DRAIN,
    BATTERY_CHARGE_RATE,
    BATTERY_CRITICAL_THRESHOLD,
    BATTERY_LOW_THRESHOLD,
    BATTERY_MAX,
    BATTERY_MOVE_DRAIN,
    BATTERY_RESUME_THRESHOLD,
    BATTERY_WAIT_DRAIN,
    DEFAULT_MAX_STEPS,
    DEFAULT_N_ROBOTS,
    DEFAULT_N_WORKERS,
    N_ACTIONS,
    RewardConfig,
)
from fleetmind.layouts import Coord, WarehouseLayout, get_layout
from fleetmind.tasks import (
    TASK_ASSIGNED,
    TASK_CARRIED,
    TASK_DONE,
    TASK_PENDING,
    TASK_UNRELEASED,
    Task,
    generate_tasks,
)


@dataclass
class RobotState:
    robot_id: int
    pos: Coord
    carrying_task_id: Optional[int] = None
    assigned_task_id: Optional[int] = None
    assigned_charger: Optional[Coord] = None
    battery: float = BATTERY_MAX
    needs_charge: bool = False
    travel_distance: int = 0
    wait_steps: int = 0
    collisions: int = 0
    human_collisions: int = 0
    invalid_moves: int = 0
    charging_steps: int = 0
    battery_stalls: int = 0


@dataclass
class HumanWorker:
    worker_id: int
    pos: Coord
    direction: int = 0  # 0:N, 1:S, 2:E, 3:W


class WarehouseEnv(gym.Env):
    """Realistic multi-agent warehouse pickup-and-delivery environment.

    Features:
    - 16x16 multi-zone layouts (inbound P, outbound D, racks #, charging bays C)
      or custom user-configured layouts.
    - Configurable fleet size (default 5 robots) with simultaneous actions.
    - Explicit hard-blocked wall, vertex, swap, and dynamic human-worker collisions.
    - Dynamic human pickers patrolling interior aisles at half robot speed.
    - Battery drain (higher when carrying) and charging at C bays.
    - Staggered order waves with standard and urgent priority tasks.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 6}

    # Observation breakdown per agent (50-D, bounded in [-1, 1]):
    #   2  : normalized own position (r / (H-1), c / (W-1))
    #   1  : carrying status (0 or 1)
    #   1  : urgent task flag (0 or 1)
    #   1  : normalized battery (battery / 100.0)
    #   1  : needs_charge flag (0 or 1)
    #   2  : normalized relative (dr, dc) to current target
    #   1  : normalized BFS distance to current target
    #   2  : normalized relative (dr, dc) to best available charger
    #   1  : normalized BFS distance to best available charger
    #   9  : local 3x3 static obstacle/wall occupancy centered on robot
    #   9  : local 3x3 other-robot priority map (+1 higher, -1 lower, 0 empty)
    #   9  : local 3x3 dynamic human-worker occupancy map (1 if worker, 0 else)
    #   4  : 1-step BFS shortest-path direction hint (N, S, E, W) toward current target
    #   4  : distance-2 directional oncoming-robot priority lookahead (N2, S2, E2, W2)
    #   2  : global features [remaining_tasks_frac, time_left_frac]
    #   1  : normalized robot_id (symmetry-breaker)
    OBS_DIM = 50
    GLOBAL_STATE_DIM = OBS_DIM * 3  # [own_obs, fleet_mean, fleet_max] for CTDE MAPPO

    def __init__(
        self,
        layout_name: str = "fulfillment_aisles",
        n_robots: int = DEFAULT_N_ROBOTS,
        n_tasks: int = 14,
        n_workers: int = DEFAULT_N_WORKERS,
        max_steps: int = DEFAULT_MAX_STEPS,
        enable_battery: bool = True,
        staggered_tasks: bool = True,
        custom_layout: Optional[WarehouseLayout] = None,
        rewards: Optional[RewardConfig] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.layout: WarehouseLayout = (
            custom_layout if custom_layout is not None else get_layout(layout_name)
        )
        self.layout_name = self.layout.name
        self.n_robots = int(n_robots)
        self.n_tasks = int(n_tasks)
        self.n_workers = int(n_workers)
        self.max_steps = int(max_steps)
        self.enable_battery = bool(enable_battery)
        self.staggered_tasks = bool(staggered_tasks)
        self.rewards = rewards if rewards is not None else RewardConfig()
        self.render_mode = render_mode

        if self.n_robots < 1 or self.n_robots > len(self.layout.spawn_cells):
            raise ValueError(
                f"n_robots={self.n_robots} invalid for layout '{self.layout_name}' "
                f"(max {len(self.layout.spawn_cells)})."
            )

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_robots, self.OBS_DIM),
            dtype=np.float32,
        )
        self.action_space = spaces.MultiDiscrete([N_ACTIONS] * self.n_robots)

        self._rng: np.random.Generator = np.random.default_rng(0)
        self.step_count: int = 0
        self.robots: List[RobotState] = []
        self.workers: List[HumanWorker] = []
        self.tasks: List[Task] = []
        self.total_vertex_collisions: int = 0
        self.total_swap_collisions: int = 0
        self.total_human_collisions: int = 0
        self.total_invalid_moves: int = 0
        self.last_agent_rewards: np.ndarray = np.zeros(self.n_robots, dtype=np.float32)

    @staticmethod
    def build_global_state(obs: np.ndarray) -> np.ndarray:
        """Build permutation-invariant centralized critic input [own, mean, max]."""
        mean_obs = np.mean(obs, axis=0, keepdims=True)
        max_obs = np.max(obs, axis=0, keepdims=True)
        n = obs.shape[0]
        return np.concatenate(
            [obs, np.repeat(mean_obs, n, axis=0), np.repeat(max_obs, n, axis=0)],
            axis=-1,
        ).astype(np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if options:
            if "custom_layout" in options and options["custom_layout"] is not None:
                self.layout = options["custom_layout"]
                self.layout_name = self.layout.name
            elif "layout_name" in options:
                self.layout_name = str(options["layout_name"])
                self.layout = get_layout(self.layout_name)
            if "n_tasks" in options:
                self.n_tasks = int(options["n_tasks"])
            if "n_workers" in options:
                self.n_workers = int(options["n_workers"])

        self.step_count = 0
        self.total_vertex_collisions = 0
        self.total_swap_collisions = 0
        self.total_human_collisions = 0
        self.total_invalid_moves = 0
        self.last_agent_rewards = np.zeros(self.n_robots, dtype=np.float32)

        # Spawn robots on distinct free cells
        spawn_pool = list(self.layout.spawn_cells)
        chosen_idx = self._rng.choice(len(spawn_pool), size=self.n_robots, replace=False)
        occupied: Set[Coord] = set()
        self.robots = []
        for i, idx in enumerate(chosen_idx):
            pos = spawn_pool[int(idx)]
            occupied.add(pos)
            init_bat = (
                float(self._rng.uniform(70.0, 100.0)) if self.enable_battery else BATTERY_MAX
            )
            self.robots.append(RobotState(robot_id=i, pos=pos, battery=init_bat))

        # Spawn dynamic human workers away from robot spawns
        worker_pool = [c for c in self.layout.worker_spawn_cells if c not in occupied]
        if len(worker_pool) < self.n_workers:
            worker_pool = [c for c in self.layout.free_cells if c not in occupied]
        actual_workers = min(self.n_workers, len(worker_pool))
        self.workers = []
        if actual_workers > 0:
            w_idx = self._rng.choice(len(worker_pool), size=actual_workers, replace=False)
            for wid, idx in enumerate(w_idx):
                wpos = worker_pool[int(idx)]
                occupied.add(wpos)
                wdir = int(self._rng.integers(0, 4))
                self.workers.append(HumanWorker(worker_id=wid, pos=wpos, direction=wdir))

        # Generate tasks (wave arrivals + urgent priority)
        self.tasks = generate_tasks(
            self.layout,
            self.n_tasks,
            self._rng,
            max_steps=self.max_steps,
            staggered=self.staggered_tasks,
        )
        self._release_and_assign_tasks()

        obs = self._get_obs()
        return obs, {"metrics": self.get_metrics()}

    def _robot_priority_key(self, r: RobotState) -> Tuple[int, int, int]:
        """Higher priority = smaller tuple.

        Tier ordering:
          0: carrying urgent task (not detouring)
          1: carrying standard task (not detouring)
          2: needs charge (lowest battery first)
          3: assigned urgent pickup
          4: assigned standard pickup
          5: vacating a charger bay while idle
          6: idle elsewhere (always yields)
        """
        charger_set = set(self.layout.charger_cells)
        if self.enable_battery and r.needs_charge and self.layout.charger_cells:
            return (2, int(round(r.battery * 10.0)), r.robot_id)

        if r.carrying_task_id is not None:
            tier = 0 if self.tasks[r.carrying_task_id].is_urgent else 1
            tgt = self.tasks[r.carrying_task_id].delivery
            dist = self.layout.shortest_distance(r.pos, tgt)
            return (tier, dist, r.robot_id)

        if r.assigned_task_id is not None:
            tier = 3 if self.tasks[r.assigned_task_id].is_urgent else 4
            tgt = self.tasks[r.assigned_task_id].pickup
            dist = self.layout.shortest_distance(r.pos, tgt)
            return (tier, dist, r.robot_id)

        if self.enable_battery and r.pos in charger_set:
            return (5, 0, r.robot_id)

        return (6, 9999, r.robot_id)

    def _best_available_charger(
        self,
        r: RobotState,
        claimed: Optional[Set[Coord]] = None,
    ) -> Tuple[Coord, int]:
        """Choose the nearest free charging station not occupied by another robot/worker or claimed.

        If another robot is already charging at the closest station while other stations
        are open, immediately select the closest available station instead of waiting.
        Only when *every* station is occupied/claimed does it fall back to the station
        whose occupant will finish soonest (highest battery), tie-broken by BFS distance.
        """
        if not self.layout.charger_cells:
            return r.pos, 0

        charger_set = set(self.layout.charger_cells)
        if r.needs_charge and r.pos in charger_set:
            return r.pos, 0

        robot_on_charger: Dict[Coord, RobotState] = {
            other.pos: other
            for other in self.robots
            if other.robot_id != r.robot_id and other.pos in charger_set
        }
        worker_on_charger: Set[Coord] = {
            w.pos for w in self.workers if w.pos in charger_set
        }
        claimed_set = claimed if claimed is not None else set()

        unavailable = set(robot_on_charger.keys()) | worker_on_charger | claimed_set
        available = [c for c in self.layout.charger_cells if c not in unavailable]

        if available:
            best = min(
                available,
                key=lambda c: (self.layout.shortest_distance(r.pos, c), c),
            )
            return best, max(0, self.layout.shortest_distance(r.pos, best))

        # All bays are currently occupied or claimed: pick the bay likely to free up soonest
        def _wait_key(c: Coord) -> Tuple[int, float, int, Coord]:
            blocked_by_worker = 1 if c in worker_on_charger else 0
            occ = robot_on_charger.get(c)
            # Higher occupant battery = closer to finishing charge
            rem_charge = (BATTERY_RESUME_THRESHOLD - occ.battery) if occ is not None else 50.0
            return (blocked_by_worker, rem_charge, self.layout.shortest_distance(r.pos, c), c)

        best = min(self.layout.charger_cells, key=_wait_key)
        return best, max(0, self.layout.shortest_distance(r.pos, best))

    def _assign_chargers(self) -> None:
        """Dynamically balance charging robots across open charging bays every step."""
        if not self.enable_battery or not self.layout.charger_cells:
            for r in self.robots:
                r.assigned_charger = None
            return

        charger_set = set(self.layout.charger_cells)
        claimed: Set[Coord] = set()

        # 1. Clear assignments for robots not needing charge; lock robots already charging on a bay
        needing: List[RobotState] = []
        for r in self.robots:
            if not r.needs_charge:
                r.assigned_charger = None
            elif r.pos in charger_set:
                r.assigned_charger = r.pos
                claimed.add(r.pos)
            else:
                needing.append(r)

        # 2. Assign lowest-battery robots first to distinct available chargers
        needing.sort(key=lambda r: (r.battery, r.robot_id))
        for r in needing:
            best_c, _ = self._best_available_charger(r, claimed=claimed)
            r.assigned_charger = best_c
            claimed.add(best_c)

    def _vacate_charger_target(self, r: RobotState) -> Optional[Coord]:
        """Return an adjacent free non-charger staging cell so idle robots never block a bay."""
        charger_set = set(self.layout.charger_cells)
        if r.pos not in charger_set:
            return None
        occupied = {other.pos for other in self.robots if other.robot_id != r.robot_id}
        occupied |= {w.pos for w in self.workers}

        rr, rc = r.pos
        for a in (1, 0, 2, 3):  # prefer stepping into interior aisles (S/N) first
            dr, dc = ACTION_DELTAS[a]
            nr, nc = rr + dr, rc + dc
            if (
                self.layout.is_free(nr, nc)
                and (nr, nc) not in charger_set
                and (nr, nc) not in occupied
            ):
                return (nr, nc)

        # Fallback: nearest unoccupied non-charger spawn cell
        candidates = [c for c in self.layout.spawn_cells if c not in occupied]
        if candidates:
            return min(candidates, key=lambda c: (self.layout.shortest_distance(r.pos, c), c))
        return None

    def _get_target_for_robot(self, r: RobotState) -> Optional[Coord]:
        if self.enable_battery and r.needs_charge and self.layout.charger_cells:
            charger_set = set(self.layout.charger_cells)
            if r.pos in charger_set:
                return r.pos
            # Always re-verify that the assigned charger isn't occupied while another bay is free
            if r.assigned_charger is not None:
                occupied_by_other = any(
                    other.robot_id != r.robot_id and other.pos == r.assigned_charger
                    for other in self.robots
                ) or any(w.pos == r.assigned_charger for w in self.workers)
                if not occupied_by_other:
                    return r.assigned_charger
            ch, _ = self._best_available_charger(r)
            return ch
        if r.carrying_task_id is not None:
            return self.tasks[r.carrying_task_id].delivery
        if r.assigned_task_id is not None:
            return self.tasks[r.assigned_task_id].pickup
        if self.enable_battery and self.layout.charger_cells and r.pos in set(self.layout.charger_cells):
            return self._vacate_charger_target(r)
        return None

    def _estimated_task_battery_need(self, r: RobotState, task: Task) -> float:
        """Conservative battery needed to pick up, deliver, and reach a charger afterwards."""
        d_pick = max(0, self.layout.shortest_distance(r.pos, task.pickup))
        d_del = max(0, self.layout.shortest_distance(task.pickup, task.delivery))
        _, d_ch = self.layout.nearest_charger(task.delivery)
        return (
            d_pick * BATTERY_MOVE_DRAIN
            + d_del * BATTERY_CARRY_DRAIN
            + max(0, d_ch) * BATTERY_MOVE_DRAIN
            + 5.0
        )

    def _release_and_assign_tasks(self) -> None:
        """Release newly arrived tasks, manage battery charging, and assign pending tasks."""
        for t in self.tasks:
            if t.status == TASK_UNRELEASED and t.created_step <= self.step_count:
                t.status = TASK_PENDING

        # Update battery charging flags (including emergency mid-carry charging detours)
        if self.enable_battery and self.layout.charger_cells:
            for r in self.robots:
                if r.needs_charge and r.battery >= BATTERY_RESUME_THRESHOLD:
                    r.needs_charge = False
                    r.assigned_charger = None
                elif not r.needs_charge and r.carrying_task_id is None and r.battery <= BATTERY_LOW_THRESHOLD:
                    r.needs_charge = True
                    # Release unpicked task so another charged robot can take it immediately
                    if r.assigned_task_id is not None:
                        t = self.tasks[r.assigned_task_id]
                        if t.status == TASK_ASSIGNED:
                            t.status = TASK_PENDING
                            t.assigned_robot = None
                        r.assigned_task_id = None
                elif not r.needs_charge and r.carrying_task_id is not None:
                    # Detour to charge if battery is too critical to finish delivery safely
                    delivery = self.tasks[r.carrying_task_id].delivery
                    d_del = max(0, self.layout.shortest_distance(r.pos, delivery))
                    needed_to_finish = d_del * BATTERY_CARRY_DRAIN + 2.5
                    if r.battery <= BATTERY_CRITICAL_THRESHOLD and r.battery < needed_to_finish:
                        r.needs_charge = True

        pending = [t for t in self.tasks if t.status == TASK_PENDING]
        if pending:
            # Urgent tasks assigned first, then older tasks
            pending.sort(key=lambda t: (-t.priority, t.created_step, t.task_id))

            free_robots = [
                r
                for r in self.robots
                if r.carrying_task_id is None
                and r.assigned_task_id is None
                and not r.needs_charge
                and r.battery > 0.0
            ]

            for task in pending:
                if not free_robots:
                    break
                if self.enable_battery and self.layout.charger_cells:
                    capable = [
                        r
                        for r in free_robots
                        if r.battery >= BATTERY_RESUME_THRESHOLD
                        or r.battery >= self._estimated_task_battery_need(r, task)
                    ]
                else:
                    capable = free_robots

                if not capable:
                    continue

                best_r = min(
                    capable,
                    key=lambda r: (
                        self.layout.shortest_distance(r.pos, task.pickup),
                        -r.battery,
                        r.robot_id,
                    ),
                )
                task.status = TASK_ASSIGNED
                task.assigned_robot = best_r.robot_id
                best_r.assigned_task_id = task.task_id
                free_robots.remove(best_r)

            # Proactively send leftover free robots to charge if their battery is too low
            # to safely accept any remaining pending task.
            if self.enable_battery and self.layout.charger_cells:
                still_pending = [t for t in pending if t.status == TASK_PENDING]
                if still_pending:
                    for r in free_robots:
                        min_need = min(
                            self._estimated_task_battery_need(r, t) for t in still_pending
                        )
                        if r.battery < min_need and r.battery < BATTERY_RESUME_THRESHOLD:
                            r.needs_charge = True

        # Assign available charging bays so waiting robots switch to open stations
        self._assign_chargers()

    def _step_workers(self) -> None:
        """Move dynamic human workers every 2 steps without stepping onto robots or other workers."""
        if not self.workers or (self.step_count % 2 == 0):
            return
        robot_cells = {r.pos for r in self.robots}
        worker_cells = {w.pos for w in self.workers}

        for w in self.workers:
            worker_cells.discard(w.pos)
            # Prefer continuing straight, then turning, avoiding obstacles/robots/workers
            candidate_dirs = [w.direction] + [d for d in (0, 1, 2, 3) if d != w.direction]
            # Small deterministic probability of turning at intersections
            if float(self._rng.random()) < 0.25:
                perm = self._rng.permutation(4).tolist()
                candidate_dirs = [int(d) for d in perm]

            moved = False
            for d in candidate_dirs:
                dr, dc = ACTION_DELTAS[d]
                nr, nc = w.pos[0] + dr, w.pos[1] + dc
                nxt = (nr, nc)
                if (
                    self.layout.is_free(nr, nc)
                    and nxt not in robot_cells
                    and nxt not in worker_cells
                ):
                    w.pos = nxt
                    w.direction = d
                    moved = True
                    break
            worker_cells.add(w.pos)

    def step(
        self, actions: np.ndarray | List[int]
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act_arr = np.asarray(actions, dtype=np.int64).reshape(-1)
        if act_arr.shape[0] != self.n_robots:
            raise ValueError(f"Expected {self.n_robots} actions, got {act_arr.shape[0]}.")

        self.step_count += 1
        r_cfg = self.rewards
        agent_rewards = np.full(self.n_robots, r_cfg.step_penalty, dtype=np.float32)

        # Record pre-move targets & distances for consistent progress shaping
        prev_targets: List[Optional[Coord]] = []
        prev_dists: List[Optional[int]] = []
        for r in self.robots:
            tgt = self._get_target_for_robot(r)
            prev_targets.append(tgt)
            prev_dists.append(
                self.layout.shortest_distance(r.pos, tgt) if tgt is not None else None
            )

        # 1. Snapshot current human worker cells (the exact positions observed before actions)
        worker_cells: Set[Coord] = {w.pos for w in self.workers}

        # 2. Compute proposed next positions (check battery stalls, walls, current human workers)
        cur_pos: List[Coord] = [r.pos for r in self.robots]
        proposed: List[Coord] = list(cur_pos)
        stalled: List[bool] = [False] * self.n_robots
        hit_human: List[bool] = [False] * self.n_robots

        for i, r in enumerate(self.robots):
            a = int(act_arr[i])
            if self.enable_battery and r.battery <= 0.0:
                # Out of battery: forced to wait
                proposed[i] = cur_pos[i]
                stalled[i] = True
                r.battery_stalls += 1
                agent_rewards[i] += r_cfg.battery_depleted_penalty
                continue

            dr, dc = ACTION_DELTAS[a]
            nr, nc = cur_pos[i][0] + dr, cur_pos[i][1] + dc
            if a == ACTION_WAIT:
                proposed[i] = cur_pos[i]
            elif not self.layout.is_free(nr, nc):
                proposed[i] = cur_pos[i]
                r.invalid_moves += 1
                self.total_invalid_moves += 1
                agent_rewards[i] += r_cfg.invalid_move_penalty
            elif (nr, nc) in worker_cells:
                proposed[i] = cur_pos[i]
                hit_human[i] = True
                r.human_collisions += 1
                r.collisions += 1
                self.total_human_collisions += 1
                agent_rewards[i] += r_cfg.human_collision_penalty
            else:
                proposed[i] = (nr, nc)

        # 3. Resolve robot-robot swap conflicts (pairwise head-on)
        collided = [False] * self.n_robots
        for i in range(self.n_robots):
            for j in range(i + 1, self.n_robots):
                if (
                    proposed[i] == cur_pos[j]
                    and proposed[j] == cur_pos[i]
                    and proposed[i] != cur_pos[i]
                ):
                    proposed[i] = cur_pos[i]
                    proposed[j] = cur_pos[j]
                    collided[i] = True
                    collided[j] = True
                    self.total_swap_collisions += 1

        # 4. Resolve robot-robot vertex conflicts iteratively to a fixed point
        changed = True
        while changed:
            changed = False
            cell_claimants: Dict[Coord, List[int]] = {}
            for i, pos in enumerate(proposed):
                cell_claimants.setdefault(pos, []).append(i)
            for pos, claimants in cell_claimants.items():
                if len(claimants) > 1:
                    for idx in claimants:
                        if proposed[idx] != cur_pos[idx]:
                            proposed[idx] = cur_pos[idx]
                            collided[idx] = True
                            self.total_vertex_collisions += 1
                            changed = True

        # 5. Commit positions, update travel/wait/battery/charging, and apply progress shaping
        charger_set = set(self.layout.charger_cells)
        for i, r in enumerate(self.robots):
            moved = proposed[i] != cur_pos[i]
            r.pos = proposed[i]

            if collided[i]:
                r.collisions += 1
                agent_rewards[i] += r_cfg.collision_penalty

            if moved:
                r.travel_distance += 1
                if self.enable_battery:
                    drain = (
                        BATTERY_CARRY_DRAIN
                        if r.carrying_task_id is not None
                        else BATTERY_MOVE_DRAIN
                    )
                    r.battery = max(0.0, r.battery - drain)
            else:
                r.wait_steps += 1
                if self.enable_battery and r.pos not in charger_set:
                    r.battery = max(0.0, r.battery - BATTERY_WAIT_DRAIN)
                if (
                    not collided[i]
                    and not hit_human[i]
                    and not stalled[i]
                    and not (r.pos in charger_set and r.needs_charge)
                    and prev_targets[i] is not None
                ):
                    agent_rewards[i] += r_cfg.idle_wait_penalty

            # Charging at charging bay (must stop/plug in at the bay to recharge)
            if self.enable_battery and (not moved) and r.pos in charger_set and r.battery < BATTERY_MAX:
                r.battery = min(BATTERY_MAX, r.battery + BATTERY_CHARGE_RATE)
                r.charging_steps += 1
                if r.needs_charge:
                    agent_rewards[i] += r_cfg.charging_bonus

            # Progress shaping toward the active target from start of step
            tgt = prev_targets[i]
            if tgt is not None and prev_dists[i] is not None:
                new_d = self.layout.shortest_distance(r.pos, tgt)
                agent_rewards[i] += r_cfg.progress_shaping * float(prev_dists[i] - new_d)

        # 6. Auto-pickup and auto-delivery
        for i, r in enumerate(self.robots):
            if r.carrying_task_id is not None:
                task = self.tasks[r.carrying_task_id]
                if r.pos == task.delivery:
                    task.status = TASK_DONE
                    task.completed_step = self.step_count
                    r.carrying_task_id = None
                    agent_rewards[i] += r_cfg.delivery_bonus
                    if task.is_urgent:
                        agent_rewards[i] += r_cfg.urgent_delivery_bonus
            elif r.assigned_task_id is not None:
                task = self.tasks[r.assigned_task_id]
                if r.pos == task.pickup:
                    task.status = TASK_CARRIED
                    task.picked_step = self.step_count
                    r.assigned_task_id = None
                    r.carrying_task_id = task.task_id
                    agent_rewards[i] += r_cfg.pickup_bonus

        # 7. Advance dynamic human workers AFTER robots commit moves (causal, never stepping onto robots)
        self._step_workers()

        # 8. Release new wave tasks, manage batteries/chargers, & re-assign idle robots
        self._release_and_assign_tasks()

        # 8. Termination / truncation
        all_done = all(t.is_done for t in self.tasks)
        if all_done:
            agent_rewards += r_cfg.team_finish_bonus / float(self.n_robots)

        terminated = bool(all_done)
        truncated = bool((not terminated) and (self.step_count >= self.max_steps))

        self.last_agent_rewards = agent_rewards.copy()
        team_reward = float(np.sum(agent_rewards))

        obs = self._get_obs()
        info: Dict[str, Any] = {
            "agent_rewards": agent_rewards,
            "metrics": self.get_metrics(),
        }
        return obs, team_reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        h, w = self.layout.height, self.layout.width
        max_dist = float(h + w)
        obs = np.zeros((self.n_robots, self.OBS_DIM), dtype=np.float32)

        robot_pos_map: Dict[Coord, int] = {r.pos: r.robot_id for r in self.robots}
        worker_pos_set: Set[Coord] = {w.pos for w in self.workers}
        priorities = {r.robot_id: self._robot_priority_key(r) for r in self.robots}
        charger_set = set(self.layout.charger_cells)
        pinned_robots: Set[Coord] = {
            rb.pos
            for rb in self.robots
            if (self.enable_battery and rb.battery <= 0.0)
            or (self.enable_battery and rb.needs_charge and rb.pos in charger_set)
        }

        n_tasks_f = float(max(1, len(self.tasks)))
        done_cnt = sum(1 for t in self.tasks if t.status == TASK_DONE)
        remaining_frac = (n_tasks_f - done_cnt) / n_tasks_f
        time_left_frac = max(0.0, float(self.max_steps - self.step_count) / float(self.max_steps))

        for i, r in enumerate(self.robots):
            idx = 0
            rr, rc = r.pos
            # 1. Normalized own position (2)
            obs[i, idx] = rr / max(1.0, float(h - 1))
            obs[i, idx + 1] = rc / max(1.0, float(w - 1))
            idx += 2

            # 2. Carrying, urgent, battery, needs_charge (4)
            obs[i, idx] = 1.0 if r.carrying_task_id is not None else 0.0
            tid = r.carrying_task_id if r.carrying_task_id is not None else r.assigned_task_id
            obs[i, idx + 1] = 1.0 if (tid is not None and self.tasks[tid].is_urgent) else 0.0
            obs[i, idx + 2] = np.clip(r.battery / BATTERY_MAX, 0.0, 1.0)
            obs[i, idx + 3] = 1.0 if r.needs_charge else 0.0
            idx += 4

            # 3. Relative vector & BFS distance to current target (3)
            target = self._get_target_for_robot(r)
            if target is not None:
                obs[i, idx] = np.clip((target[0] - rr) / float(h), -1.0, 1.0)
                obs[i, idx + 1] = np.clip((target[1] - rc) / float(w), -1.0, 1.0)
                d_tgt = self.layout.shortest_distance(r.pos, target)
                obs[i, idx + 2] = np.clip(float(d_tgt) / max_dist, 0.0, 1.0)
            idx += 3

            # 4. Relative vector & BFS distance to best available charger (3)
            if self.layout.charger_cells:
                if r.needs_charge and r.assigned_charger is not None:
                    ch = r.assigned_charger
                    d_ch = max(0, self.layout.shortest_distance(r.pos, ch))
                else:
                    ch, d_ch = self._best_available_charger(r)
                obs[i, idx] = np.clip((ch[0] - rr) / float(h), -1.0, 1.0)
                obs[i, idx + 1] = np.clip((ch[1] - rc) / float(w), -1.0, 1.0)
                obs[i, idx + 2] = np.clip(float(d_ch) / max_dist, 0.0, 1.0)
            idx += 3

            # 5. Local 3x3 static obstacle map (9)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = rr + dr, rc + dc
                    obs[i, idx] = 0.0 if self.layout.is_free(nr, nc) else 1.0
                    idx += 1

            # 6. Local 3x3 other-robot priority map (9)
            my_prio = priorities[r.robot_id]
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = rr + dr, rc + dc
                    if (dr, dc) != (0, 0) and (nr, nc) in robot_pos_map:
                        other_id = robot_pos_map[(nr, nc)]
                        obs[i, idx] = 1.0 if priorities[other_id] < my_prio else -1.0
                    idx += 1

            # 7. Local 3x3 dynamic human-worker map (9)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = rr + dr, rc + dc
                    if (nr, nc) in worker_pos_set:
                        obs[i, idx] = 1.0
                    idx += 1

            # 8. 1-step BFS direction hint (N, S, E, W) toward current target (4)
            # If every static-shortest-path step is blocked by a worker or pinned robot,
            # compute a fast dynamic-BFS detour hint around those dynamic obstacles.
            if target is not None and target != r.pos:
                cur_d = self.layout.shortest_distance(r.pos, target)
                dyn_blocked = (worker_pos_set | pinned_robots) - {r.pos, target}
                best_static = []
                unblocked_static = []
                for a in (0, 1, 2, 3):
                    dr, dc = ACTION_DELTAS[a]
                    nr, nc = rr + dr, rc + dc
                    if (
                        self.layout.is_free(nr, nc)
                        and self.layout.shortest_distance((nr, nc), target) < cur_d
                    ):
                        best_static.append(a)
                        if (nr, nc) not in dyn_blocked:
                            unblocked_static.append(a)
                if unblocked_static:
                    for a in unblocked_static:
                        obs[i, idx + a] = 1.0
                elif dyn_blocked:
                    dyn_d = self.layout.dynamic_distances_to(target, dyn_blocked)
                    if r.pos in dyn_d:
                        cd = dyn_d[r.pos]
                        for a in (0, 1, 2, 3):
                            dr, dc = ACTION_DELTAS[a]
                            nxt = (rr + dr, rc + dc)
                            if nxt in dyn_d and dyn_d[nxt] < cd:
                                obs[i, idx + a] = 1.0
                    else:
                        for a in best_static:
                            obs[i, idx + a] = 1.0
                else:
                    for a in best_static:
                        obs[i, idx + a] = 1.0
            idx += 4

            # 9. Distance-2 directional oncoming-robot priority lookahead (N2, S2, E2, W2) (4)
            for a in (0, 1, 2, 3):
                dr, dc = ACTION_DELTAS[a]
                r2, c2 = rr + 2 * dr, rc + 2 * dc
                if (r2, c2) in robot_pos_map:
                    other_id = robot_pos_map[(r2, c2)]
                    obs[i, idx + a] = 1.0 if priorities[other_id] < my_prio else -1.0
            idx += 4

            # 10. Global features (2)
            obs[i, idx] = remaining_frac
            obs[i, idx + 1] = time_left_frac
            idx += 2

            # 11. Normalized robot_id (1)
            obs[i, idx] = float(i) / float(max(1, self.n_robots - 1))

        return np.clip(obs, -1.0, 1.0)

    def get_metrics(self) -> Dict[str, float]:
        n_tasks = max(1, len(self.tasks))
        completed = [t for t in self.tasks if t.is_done]
        urgent_tasks = [t for t in self.tasks if t.is_urgent]
        urgent_done = [t for t in urgent_tasks if t.is_done]

        comp_rate = len(completed) / float(n_tasks)
        urgent_comp_rate = (
            len(urgent_done) / float(len(urgent_tasks)) if urgent_tasks else 1.0
        )

        comp_times = [t.completion_time for t in completed if t.completion_time is not None]
        if comp_times:
            avg_comp_time = float(np.mean(comp_times))
        else:
            avg_comp_time = float(self.max_steps)

        total_travel = float(sum(r.travel_distance for r in self.robots))
        total_wait = float(sum(r.wait_steps for r in self.robots))
        robot_colls = float(self.total_vertex_collisions + self.total_swap_collisions)
        human_colls = float(self.total_human_collisions)
        total_colls = robot_colls + human_colls
        unfinished = float(len(self.tasks) - len(completed))
        battery_stalls = float(sum(r.battery_stalls for r in self.robots))
        charging_steps = float(sum(r.charging_steps for r in self.robots))
        avg_battery = float(np.mean([r.battery for r in self.robots])) if self.robots else 0.0

        return {
            "task_completion_rate": comp_rate,
            "urgent_completion_rate": urgent_comp_rate,
            "avg_task_completion_time": avg_comp_time,
            "total_travel_distance": total_travel,
            "collision_count": total_colls,
            "robot_collisions": robot_colls,
            "human_collisions": human_colls,
            "vertex_collisions": float(self.total_vertex_collisions),
            "swap_collisions": float(self.total_swap_collisions),
            "invalid_moves": float(self.total_invalid_moves),
            "waiting_time": total_wait,
            "unfinished_tasks": unfinished,
            "battery_stalls": battery_stalls,
            "charging_steps": charging_steps,
            "avg_final_battery": avg_battery,
            "episode_steps": float(self.step_count),
        }

    def render(self) -> Optional[str]:
        if self.render_mode != "ansi":
            return None
        grid = [list(row) for row in self.layout.to_raw_rows()]
        for w in self.workers:
            grid[w.pos[0]][w.pos[1]] = "H"
        for r in self.robots:
            grid[r.pos[0]][r.pos[1]] = str(r.robot_id)
        return "\n".join("".join(row) for row in grid)
