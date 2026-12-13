# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shortest paths on an occupancy-grid free-space mask (replacement for the mobility_gen path planner).

The search is Dijkstra over the 8-connected grid of free cells with Euclidean step costs (1 for edge
neighbours, sqrt(2) for diagonal ones), run once from the start cell. The result can then be unrolled to
any reachable end cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

_NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


@dataclass
class GridPaths:
    """Single-source shortest-path tree over a grid.

    Args:
        visited: Boolean grid of cells reachable from the start.
        distance_to_start: Path length [cells] from the start to each cell; ``inf`` where unreachable.
        prev_i: Row index of each cell's predecessor on its shortest path; -1 at the start and unreachable cells.
        prev_j: Column index of each cell's predecessor; -1 at the start and unreachable cells.
    """

    visited: np.ndarray
    distance_to_start: np.ndarray
    prev_i: np.ndarray
    prev_j: np.ndarray

    def unroll_path(self, end: tuple[int, int]) -> np.ndarray:
        """Return the shortest path from the start to ``end`` as an Nx2 array of (row, col) indices.

        Raises:
            ValueError: If ``end`` is not reachable from the start.
        """
        i, j = int(end[0]), int(end[1])
        if not (0 <= i < self.visited.shape[0] and 0 <= j < self.visited.shape[1] and self.visited[i, j]):
            raise ValueError(f"End cell ({i}, {j}) is not reachable from the start.")
        path = [(i, j)]
        while self.prev_i[i, j] >= 0:
            i, j = int(self.prev_i[i, j]), int(self.prev_j[i, j])
            path.append((i, j))
        return np.array(path[::-1], dtype=np.int64)


def generate_paths(start: tuple[int, int], freespace: np.ndarray) -> GridPaths:
    """Run Dijkstra from ``start`` over the free cells of ``freespace``.

    Args:
        start: The (row, col) start cell.
        freespace: 2D array; non-zero cells are traversable.

    Returns:
        The shortest-path tree from ``start``.
    """
    free = np.asarray(freespace) != 0
    h, w = free.shape
    if not (0 <= start[0] < h and 0 <= start[1] < w and free[tuple(start)]):
        raise ValueError("The start cell must be inside the free space.")
    index = np.arange(h * w).reshape(h, w)
    rows, cols, costs = [], [], []
    for di, dj in _NEIGHBOURS:
        # source cells (i, j) whose neighbour (i + di, j + dj) is inside the grid
        i0, i1, j0, j1 = max(0, -di), h - max(0, di), max(0, -dj), w - max(0, dj)
        src = (slice(i0, i1), slice(j0, j1))
        dst = (slice(i0 + di, i1 + di), slice(j0 + dj, j1 + dj))
        ok = free[src] & free[dst]
        a = index[src][ok]
        b = index[dst][ok]
        rows.append(a)
        cols.append(b)
        costs.append(np.full(a.shape, np.hypot(di, dj)))
    graph = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w, h * w))
    s = int(start[0]) * w + int(start[1])
    dist, pred = dijkstra(graph.tocsr(), directed=True, indices=s, return_predecessors=True)
    dist = dist.reshape(h, w)
    visited = np.isfinite(dist)
    if not free[int(start[0]), int(start[1])]:
        visited[:] = False
    pred = pred.reshape(h, w)
    has_prev = pred >= 0
    prev_i = np.where(has_prev, pred // w, -1).astype(np.int64)
    prev_j = np.where(has_prev, pred % w, -1).astype(np.int64)
    return GridPaths(visited=visited, distance_to_start=dist, prev_i=prev_i, prev_j=prev_j)


def compress_path(path: np.ndarray, eps: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Remove collinear intermediate waypoints; the first and last points are always kept.

    Args:
        path: An Nx2 or Nx3 array of waypoints.
        eps: Squared change in step direction below which a point counts as collinear.

    Returns:
        The compressed path and the boolean mask of kept points.
    """
    keep = np.ones((path.shape[0],), dtype=bool)
    if path.shape[0] > 2:
        step_next = path[2:] - path[1:-1]
        step_prev = path[1:-1] - path[:-2]
        keep[1:-1] = np.sum((step_next - step_prev) ** 2, axis=-1) > eps
    return path[keep], keep
