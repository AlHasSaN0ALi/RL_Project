"""Unit tests for FleetMind AI v2: 16x16 layouts, 5 robots, battery, workers, and collisions."""

from __future__ import annotations

import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from fleetmind.baselines import GreedyBFSController, RandomController
from fleetmind.config import (
    ACTION_EAST,
    ACTION_NORTH,
    ACTION_SOUTH,
    ACTION_WAIT,
    ACTION_WEST,
    BATTERY_LOW_THRESHOLD,
)
from fleetmind.env import HumanWorker, WarehouseEnv
from fleetmind.layouts import WarehouseLayout, get_layout, list_layouts
from fleetmind.tasks import TASK_CARRIED, TASK_DONE, TASK_PENDING, Task


class TestWarehouseEnvV2(unittest.TestCase):
    def test_gymnasium_check_env_all_layouts(self) -> None:
        for layout_name in list_layouts():
            env = WarehouseEnv(
                layout_name=layout_name,
                n_robots=5,
                n_tasks=10,
                n_workers=2,
                max_steps=80,
            )
            check_env(env, skip_render_check=True)

    def test_layouts_dimensions_and_connectivity(self) -> None:
        for name in list_layouts():
            layout = get_layout(name)
            self.assertEqual(layout.height, 16)
            self.assertEqual(layout.width, 16)
            self.assertGreater(len(layout.pickup_cells), 0)
            self.assertGreater(len(layout.delivery_cells), 0)
            self.assertGreater(len(layout.charger_cells), 0)
            for p in layout.pickup_cells:
                for d in layout.delivery_cells:
                    self.assertGreater(
                        layout.shortest_distance(p, d),
                        0,
                        f"Disconnected pair {p} -> {d} in layout {name}",
                    )
                _, d_ch = layout.nearest_charger(p)
                self.assertGreaterEqual(d_ch, 0)

    def test_custom_layout_roundtrip(self) -> None:
        base = get_layout("fulfillment_aisles")
        rows = base.to_raw_rows()
        custom = WarehouseLayout.from_raw_rows("custom_test", rows)
        env = WarehouseEnv(custom_layout=custom, n_robots=4, n_tasks=6, n_workers=1)
        obs, _ = env.reset(seed=99)
        self.assertEqual(obs.shape, (4, WarehouseEnv.OBS_DIM))

    def test_wall_vertex_swap_and_human_collisions(self) -> None:
        env = WarehouseEnv(
            layout_name="fulfillment_aisles",
            n_robots=2,
            n_tasks=2,
            n_workers=1,
            max_steps=30,
            enable_battery=False,
        )
        env.reset(seed=7)
        # Keep worker stationary by checking step 2 (even step = worker doesn't move)
        env.step_count = 1  # next step is 2 (even -> worker stays put)
        env.robots[0].pos = (1, 1)
        env.robots[1].pos = (1, 3)
        env.workers[0].pos = (1, 5)
        # Vertex collision at (1, 2)
        _, _, _, _, info = env.step([ACTION_EAST, ACTION_WEST])
        self.assertEqual(env.robots[0].pos, (1, 1))
        self.assertEqual(env.robots[1].pos, (1, 3))
        self.assertEqual(info["metrics"]["vertex_collisions"], 2.0)

        # Swap collision between (1, 2) and (1, 3)
        env.step_count = 1
        env.robots[0].pos = (1, 2)
        env.robots[1].pos = (1, 3)
        _, _, _, _, info = env.step([ACTION_EAST, ACTION_WEST])
        self.assertEqual(env.robots[0].pos, (1, 2))
        self.assertEqual(env.robots[1].pos, (1, 3))
        self.assertGreaterEqual(info["metrics"]["swap_collisions"], 1.0)

        # Human worker collision
        env.step_count = 1
        env.robots[0].pos = (1, 4)
        env.robots[1].pos = (1, 1)
        env.workers[0] = HumanWorker(worker_id=0, pos=(1, 5), direction=ACTION_EAST)
        _, _, _, _, info = env.step([ACTION_EAST, ACTION_WAIT])
        self.assertEqual(env.robots[0].pos, (1, 4))
        self.assertGreaterEqual(info["metrics"]["human_collisions"], 1.0)

    def test_battery_drain_and_charging(self) -> None:
        env = WarehouseEnv(
            layout_name="fulfillment_aisles",
            n_robots=1,
            n_tasks=2,
            n_workers=0,
            max_steps=40,
            enable_battery=True,
        )
        env.reset(seed=11)
        charger = env.layout.charger_cells[0]
        env.robots[0].pos = charger
        env.robots[0].battery = BATTERY_LOW_THRESHOLD - 5.0
        env.robots[0].needs_charge = True
        before = env.robots[0].battery
        env.step([ACTION_WAIT])
        self.assertGreater(env.robots[0].battery, before)
        self.assertEqual(env.robots[0].charging_steps, 1)

    def test_pickup_delivery_urgent_and_termination(self) -> None:
        env = WarehouseEnv(
            layout_name="fulfillment_aisles",
            n_robots=1,
            n_tasks=1,
            n_workers=0,
            max_steps=30,
            enable_battery=False,
            staggered_tasks=False,
        )
        env.reset(seed=3)
        env.robots[0].pos = (7, 2)
        env.robots[0].carrying_task_id = None
        env.robots[0].assigned_task_id = None
        env.tasks = [
            Task(
                task_id=0,
                pickup=(7, 3),
                delivery=(7, 4),
                created_step=0,
                priority=1,
                status=TASK_PENDING,
            )
        ]
        env._release_and_assign_tasks()

        _, r1, term1, trunc1, _ = env.step([ACTION_EAST])
        self.assertEqual(env.tasks[0].status, TASK_CARRIED)
        self.assertFalse(term1 or trunc1)
        self.assertGreater(r1, 0.0)

        _, r2, term2, trunc2, info2 = env.step([ACTION_EAST])
        self.assertEqual(env.tasks[0].status, TASK_DONE)
        self.assertTrue(term2)
        self.assertFalse(trunc2)
        self.assertEqual(info2["metrics"]["task_completion_rate"], 1.0)
        self.assertEqual(info2["metrics"]["urgent_completion_rate"], 1.0)

    def test_waiting_robot_reroutes_to_available_charger(self) -> None:
        """If one charger is occupied, a second low-battery robot routes to another free charger."""
        env = WarehouseEnv(
            layout_name="fulfillment_aisles",
            n_robots=2,
            n_tasks=2,
            n_workers=0,
            max_steps=40,
            enable_battery=True,
        )
        env.reset(seed=21)
        c0 = env.layout.charger_cells[0]  # (0, 6)
        # Robot 0 is actively charging at c0
        env.robots[0].pos = c0
        env.robots[0].battery = 30.0
        env.robots[0].needs_charge = True
        env.robots[0].carrying_task_id = None
        env.robots[0].assigned_task_id = None

        # Robot 1 is right next to c0 and also needs charge while other chargers are open
        env.robots[1].pos = (c0[0], c0[1] - 1)
        env.robots[1].battery = 20.0
        env.robots[1].needs_charge = True
        env.robots[1].carrying_task_id = None
        env.robots[1].assigned_task_id = None

        env._assign_chargers()
        self.assertEqual(env.robots[0].assigned_charger, c0)
        self.assertIsNotNone(env.robots[1].assigned_charger)
        self.assertNotEqual(env.robots[1].assigned_charger, c0)
        self.assertIn(env.robots[1].assigned_charger, env.layout.charger_cells)

        # Verify GreedyBFS moves Robot 1 away from occupied c0 toward its open charger
        ctrl = GreedyBFSController()
        obs = env._get_obs()
        actions = ctrl.select_actions(obs, env)
        self.assertEqual(actions[0], ACTION_WAIT)
        self.assertNotEqual(actions[1], ACTION_WAIT)
        env.step(actions)
        self.assertEqual(env.robots[0].pos, c0)
        self.assertNotEqual(env.robots[1].pos, (c0[0], c0[1] - 1))

    def test_idle_robot_vacates_charging_station(self) -> None:
        """A fully-charged idle robot steps off the charging bay instead of blocking it."""
        env = WarehouseEnv(
            layout_name="high_density_bottleneck",
            n_robots=1,
            n_tasks=1,
            n_workers=0,
            max_steps=30,
            enable_battery=True,
            staggered_tasks=False,
        )
        env.reset(seed=5)
        charger = env.layout.charger_cells[1]  # (0, 11)
        env.tasks[0].status = TASK_DONE
        env.tasks[0].completed_step = 1
        env.robots[0].pos = charger
        env.robots[0].battery = 100.0
        env.robots[0].needs_charge = False
        env.robots[0].carrying_task_id = None
        env.robots[0].assigned_task_id = None

        target = env._get_target_for_robot(env.robots[0])
        self.assertIsNotNone(target)
        self.assertNotIn(target, env.layout.charger_cells)

        ctrl = GreedyBFSController()
        actions = ctrl.select_actions(env._get_obs(), env)
        env.step(actions)
        self.assertNotEqual(env.robots[0].pos, charger)

    def test_pibt_idle_robot_yields_to_carrying_robot(self) -> None:
        """An idle robot in a corridor yields via PIBT so a carrying robot never deadlocks."""
        env = WarehouseEnv(
            layout_name="high_density_bottleneck",
            n_robots=2,
            n_tasks=1,
            n_workers=0,
            max_steps=30,
            enable_battery=False,
            staggered_tasks=False,
        )
        env.reset(seed=9)
        env.tasks = [
            Task(
                task_id=0,
                pickup=(0, 8),
                delivery=(0, 15),
                created_step=0,
                priority=1,
                status=TASK_CARRIED,
                assigned_robot=1,
            )
        ]
        env.robots[0].pos = (0, 11)  # Idle robot blocking row 0
        env.robots[0].carrying_task_id = None
        env.robots[0].assigned_task_id = None
        env.robots[1].pos = (0, 10)  # Carrying robot heading East to (0, 15)
        env.robots[1].carrying_task_id = 0
        env.robots[1].assigned_task_id = None

        ctrl = GreedyBFSController()
        actions = ctrl.select_actions(env._get_obs(), env)
        _, _, _, _, info = env.step(actions)
        self.assertEqual(env.robots[1].pos, (0, 11))
        self.assertNotEqual(env.robots[0].pos, (0, 11))
        self.assertEqual(info["metrics"]["collision_count"], 0.0)

    def test_greedy_baseline_and_determinism(self) -> None:
        ctrl = GreedyBFSController()
        env1 = WarehouseEnv(layout_name="cross_dock_hub", n_robots=5, n_tasks=14, max_steps=60)
        env2 = WarehouseEnv(layout_name="cross_dock_hub", n_robots=5, n_tasks=14, max_steps=60)
        o1, _ = env1.reset(seed=1001)
        o2, _ = env2.reset(seed=1001)
        np.testing.assert_array_equal(o1, o2)
        for _ in range(30):
            a1 = ctrl.select_actions(o1, env1)
            a2 = ctrl.select_actions(o2, env2)
            np.testing.assert_array_equal(a1, a2)
            o1, r1, t1, tr1, _ = env1.step(a1)
            o2, r2, t2, tr2, _ = env2.step(a2)
            self.assertAlmostEqual(r1, r2, places=6)
            np.testing.assert_array_equal(o1, o2)
            if t1 or tr1:
                break
        self.assertEqual(env1.get_metrics()["collision_count"], 0.0)
        self.assertEqual(env1.get_metrics()["human_collisions"], 0.0)


if __name__ == "__main__":
    unittest.main()
