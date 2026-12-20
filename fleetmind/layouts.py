"""Realistic 16x16 warehouse grid layouts with zones and precomputed all-pairs BFS."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

Coord = Tuple[int, int]

# Cell encodings:
#   '.' = free floor / aisle
#   '#' = static shelving rack / pillar / wall
#   'P' = inbound pickup station
#   'D' = outbound delivery / packing dock
#   'C' = robot charging bay
RAW_LAYOUTS: Dict[str, List[str]] = {
    # 1. Classic fulfillment center: inbound left, outbound right, multi-row racks,
    #    1-cell picking aisles, 2-cell central cross-aisle, top/bottom charging bays.
    "fulfillment_aisles": [
        "P.....C..C.....D",
        "................",
        "P..##.##.##.##.D",
        "...##.##.##.##..",
        "P..##.##.##.##.D",
        "...##.##.##.##..",
        "P..##.##.##.##.D",
        "................",
        "................",
        "P..##.##.##.##.D",
        "...##.##.##.##..",
        "P..##.##.##.##.D",
        "...##.##.##.##..",
        "P..##.##.##.##.D",
        "................",
        "P.....C..C.....D",
    ],
    # 2. Cross-dock sorting hub: wide staging zones, structural pillars,
    #    and narrow choke passages between storage wings and dispatch docks.
    "cross_dock_hub": [
        "PP....C..C....DD",
        "................",
        "..###......###..",
        "P.#..........#.D",
        "..#..##..##..#..",
        ".....##..##.....",
        "P..............D",
        "....#......#....",
        "....#......#....",
        "P..............D",
        ".....##..##.....",
        "..#..##..##..#..",
        "P.#..........#.D",
        "..###......###..",
        "................",
        "PP....C..C....DD",
    ],
    # 3. High-density rack warehouse with central dividing firewall and 3 narrow
    #    1-cell doorways — heavy congestion stress test for 5-robot coordination.
    "high_density_bottleneck": [
        "P...C..#...C...D",
        ".......#........",
        "P.##.#.#..##.#.D",
        "..##.#.#..##.#..",
        "P.##.#....##.#.D",
        ".......#........",
        "P.##.#.#..##.#.D",
        "..##.#.#..##.#..",
        ".......#........",
        "P.##.#....##.#.D",
        "..##.#.#..##.#..",
        "P.##.#.#..##.#.D",
        ".......#........",
        "P.##.#....##.#.D",
        ".......#........",
        "P...C..#...C...D",
    ],
}


@dataclass(frozen=True)
class WarehouseLayout:
    """Immutable 2D grid warehouse with precomputed all-pairs static BFS distances."""

    name: str
    height: int
    width: int
    obstacles: np.ndarray  # bool (H, W), True where blocked
    pickup_cells: Tuple[Coord, ...]
    delivery_cells: Tuple[Coord, ...]
    charger_cells: Tuple[Coord, ...]
    free_cells: Tuple[Coord, ...]
    spawn_cells: Tuple[Coord, ...]
    worker_spawn_cells: Tuple[Coord, ...]
    dist_map: np.ndarray  # int16 (H, W, H, W)

    def is_free(self, r: int, c: int) -> bool:
        return 0 <= r < self.height and 0 <= c < self.width and not bool(self.obstacles[r, c])

    def shortest_distance(self, src: Coord, dst: Coord) -> int:
        return int(self.dist_map[src[0], src[1], dst[0], dst[1]])

    def dynamic_distances_to(
        self,
        dst: Coord,
        blocked: set[Coord],
    ) -> Dict[Coord, int]:
        """Fast single-target BFS distances on the 16x16 grid avoiding dynamic obstacles."""
        if not self.is_free(dst[0], dst[1]):
            return {}
        dists: Dict[Coord, int] = {dst: 0}
        q = deque([dst])
        h, w = self.height, self.width
        obs = self.obstacles
        while q:
            r, c = q.popleft()
            d = dists[(r, c)] + 1
            for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                nxt = (nr, nc)
                if (
                    0 <= nr < h
                    and 0 <= nc < w
                    and not obs[nr, nc]
                    and nxt not in blocked
                    and nxt not in dists
                ):
                    dists[nxt] = d
                    q.append(nxt)
        return dists

    def nearest_charger(self, pos: Coord) -> Tuple[Coord, int]:
        """Return (nearest_charger_coord, bfs_distance) or (pos, 0) if none exist."""
        if not self.charger_cells:
            return pos, 0
        best_c = self.charger_cells[0]
        best_d = 9999
        for ch in self.charger_cells:
            d = self.shortest_distance(pos, ch)
            if 0 <= d < best_d:
                best_d = d
                best_c = ch
        return best_c, (best_d if best_d < 9999 else 0)

    def to_raw_rows(self) -> List[str]:
        """Convert layout back to ASCII string rows (for GUI editing / serialization)."""
        pickup_set = set(self.pickup_cells)
        delivery_set = set(self.delivery_cells)
        charger_set = set(self.charger_cells)
        rows: List[str] = []
        for r in range(self.height):
            chars = []
            for c in range(self.width):
                if self.obstacles[r, c]:
                    chars.append("#")
                elif (r, c) in pickup_set:
                    chars.append("P")
                elif (r, c) in delivery_set:
                    chars.append("D")
                elif (r, c) in charger_set:
                    chars.append("C")
                else:
                    chars.append(".")
            rows.append("".join(chars))
        return rows

    @classmethod
    def from_raw_rows(cls, name: str, rows: List[str]) -> "WarehouseLayout":
        if not rows or not rows[0]:
            raise ValueError("Layout rows must be non-empty.")
        h = len(rows)
        w = len(rows[0])
        obstacles = np.zeros((h, w), dtype=bool)
        pickups: List[Coord] = []
        deliveries: List[Coord] = []
        chargers: List[Coord] = []
        free_cells: List[Coord] = []

        for r, row in enumerate(rows):
            if len(row) != w:
                raise ValueError(f"Layout '{name}' row {r} has inconsistent width ({len(row)} != {w}).")
            for c, ch in enumerate(row):
                if ch == "#":
                    obstacles[r, c] = True
                else:
                    free_cells.append((r, c))
                    if ch == "P":
                        pickups.append((r, c))
                    elif ch == "D":
                        deliveries.append((r, c))
                    elif ch == "C":
                        chargers.append((r, c))
                    elif ch != ".":
                        raise ValueError(f"Invalid tile '{ch}' in layout '{name}' at ({r},{c}).")

        special = set(pickups) | set(deliveries) | set(chargers)
        spawn_pool = [cell for cell in free_cells if cell not in special]
        if len(spawn_pool) < 8:
            spawn_pool = list(free_cells)

        # Prefer interior aisles for dynamic human workers
        worker_pool = [
            cell
            for cell in spawn_pool
            if 2 <= cell[0] <= h - 3 and 2 <= cell[1] <= w - 3
        ]
        if len(worker_pool) < 4:
            worker_pool = list(spawn_pool)

        dist_map = _compute_all_pairs_bfs(obstacles)
        return cls(
            name=name,
            height=h,
            width=w,
            obstacles=obstacles,
            pickup_cells=tuple(pickups),
            delivery_cells=tuple(deliveries),
            charger_cells=tuple(chargers),
            free_cells=tuple(free_cells),
            spawn_cells=tuple(spawn_pool),
            worker_spawn_cells=tuple(worker_pool),
            dist_map=dist_map,
        )


def _compute_all_pairs_bfs(obstacles: np.ndarray) -> np.ndarray:
    h, w = obstacles.shape
    dist = np.full((h, w, h, w), -1, dtype=np.int16)
    for sr in range(h):
        for sc in range(w):
            if obstacles[sr, sc]:
                continue
            dist[sr, sc, sr, sc] = 0
            q = deque([(sr, sc)])
            while q:
                r, c = q.popleft()
                d = int(dist[sr, sc, r, c])
                for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and not obstacles[nr, nc]:
                        if dist[sr, sc, nr, nc] == -1:
                            dist[sr, sc, nr, nc] = d + 1
                            q.append((nr, nc))
    return dist


_LAYOUT_CACHE: Dict[str, WarehouseLayout] = {}


def get_layout(name: str) -> WarehouseLayout:
    """Build (or fetch cached) WarehouseLayout by name."""
    if name in _LAYOUT_CACHE:
        return _LAYOUT_CACHE[name]
    if name not in RAW_LAYOUTS:
        raise ValueError(f"Unknown layout '{name}'. Available: {list(RAW_LAYOUTS.keys())}")
    layout = WarehouseLayout.from_raw_rows(name, RAW_LAYOUTS[name])
    _LAYOUT_CACHE[name] = layout
    return layout


def list_layouts() -> List[str]:
    return list(RAW_LAYOUTS.keys())
