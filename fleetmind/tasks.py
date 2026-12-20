"""Task definitions and deterministic wave/priority task generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from fleetmind.layouts import Coord, WarehouseLayout

# Task lifecycle statuses
TASK_UNRELEASED = -1
TASK_PENDING = 0
TASK_ASSIGNED = 1
TASK_CARRIED = 2
TASK_DONE = 3


@dataclass
class Task:
    task_id: int
    pickup: Coord
    delivery: Coord
    created_step: int = 0
    priority: int = 0  # 0 = standard, 1 = urgent/express
    status: int = TASK_PENDING
    assigned_robot: Optional[int] = None
    picked_step: Optional[int] = None
    completed_step: Optional[int] = None

    @property
    def is_done(self) -> bool:
        return self.status == TASK_DONE

    @property
    def is_urgent(self) -> bool:
        return self.priority == 1

    @property
    def completion_time(self) -> Optional[int]:
        if self.completed_step is None:
            return None
        return self.completed_step - self.created_step


def generate_tasks(
    layout: WarehouseLayout,
    n_tasks: int,
    rng: np.random.Generator,
    max_steps: int = 200,
    staggered: bool = True,
    urgent_frac: float = 0.30,
) -> List[Task]:
    """Generate a deterministic list of pickup-and-delivery tasks with waves and priorities.

    - 60% of tasks arrive at step 0 (initial shift wave) so all robots start busy.
    - 40% arrive staggered between step 15 and max_steps // 2 (dynamic order stream).
    - ~30% of tasks are marked urgent (priority=1).
    """
    tasks: List[Task] = []
    pickups = layout.pickup_cells
    deliveries = layout.delivery_cells
    if not pickups or not deliveries:
        raise ValueError(f"Layout '{layout.name}' must contain both pickup and delivery stations.")

    initial_wave = max(1, int(round(0.6 * n_tasks))) if staggered else n_tasks
    max_arrival = max(20, max_steps // 2)

    for tid in range(n_tasks):
        p_idx = int(rng.integers(0, len(pickups)))
        d_idx = int(rng.integers(0, len(deliveries)))
        pickup = pickups[p_idx]
        delivery = deliveries[d_idx]
        attempts = 0
        while (pickup == delivery or layout.shortest_distance(pickup, delivery) < 0) and attempts < len(deliveries):
            d_idx = (d_idx + 1) % len(deliveries)
            delivery = deliveries[d_idx]
            attempts += 1

        if tid < initial_wave:
            created = 0
            status = TASK_PENDING
        else:
            created = int(rng.integers(15, max_arrival + 1))
            status = TASK_UNRELEASED

        priority = 1 if float(rng.random()) < urgent_frac else 0
        tasks.append(
            Task(
                task_id=tid,
                pickup=pickup,
                delivery=delivery,
                created_step=created,
                priority=priority,
                status=status,
            )
        )
    return tasks
