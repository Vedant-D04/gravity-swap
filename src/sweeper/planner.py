"""Path planning for a free flyer in a cluttered module.

1. Occupancy grid: the module at 10 cm resolution, every obstacle grown by the drone's radius plus a
   safety margin, so the drone can be treated as a point.
2. A* over the grid (26-connected, Euclidean cost and heuristic) finds a collision-free route.
3. Line-of-sight shortcutting turns the staircase into a few straight legs.
4. Intercept: debris keeps drifting, so the goal is where the piece WILL be when the drone arrives,
   found by iterating "time to fly there" against "where it is by then" (with wall bounces).
5. The speed profile (in policies.py) is what makes it a low-gravity planner: nothing slows the drone
   down but its own thrusters, so it must start braking at sqrt(2 * a * remaining path) or overshoot.
"""
from __future__ import annotations

import heapq
import itertools
import math

import numpy as np

from sweeper.scene import DRONE_R, OBSTACLES, ROOM_HI, ROOM_LO

RES = 0.10
MARGIN = 0.12   # extra clearance on top of the drone's radius


class Grid:
    def __init__(self, res: float = RES, margin: float = MARGIN):
        self.res = res
        self.clear = DRONE_R + margin
        self.lo = ROOM_LO
        self.shape = tuple(int(round(v)) for v in (ROOM_HI - ROOM_LO) / res)
        idx = np.indices(self.shape).reshape(3, -1).T
        pts = self.lo + (idx + 0.5) * res
        self.free = self._free_points(pts).reshape(self.shape)

    def _free_points(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts)
        ok = np.all((pts > ROOM_LO + self.clear) & (pts < ROOM_HI - self.clear), axis=1)
        for c, s in OBSTACLES:
            d = np.maximum(np.abs(pts - c) - s, 0.0)
            ok &= np.linalg.norm(d, axis=1) > self.clear
        return ok

    def is_free(self, p) -> bool:
        return bool(self._free_points(np.asarray(p, float))[0])

    def cell(self, p):
        i = np.floor((np.asarray(p) - self.lo) / self.res).astype(int)
        return tuple(np.clip(i, 0, np.array(self.shape) - 1))

    def center(self, c):
        return self.lo + (np.asarray(c) + 0.5) * self.res

    def free_cell(self, p):
        """The free grid cell nearest to p (p's own cell if that one is free)."""
        c = self.cell(p)
        if self.free[c]:
            return c
        return self.cell(self.nearest_free(p, cells_only=True))

    def nearest_free(self, p, cells_only: bool = False) -> np.ndarray:
        """The closest point to p that the drone's centre may occupy."""
        p = np.asarray(p, float)
        if not cells_only and self.is_free(p):
            return p
        c = np.array(self.cell(p))
        for r in range(1, 12):
            box = np.indices((2 * r + 1,) * 3).reshape(3, -1).T - r + c
            box = box[np.all((box >= 0) & (box < self.shape), axis=1)]
            box = box[self.free[tuple(box.T)]]
            if len(box):
                pts = self.center(box)
                return pts[np.argmin(np.linalg.norm(pts - p, axis=1))]
        return p

    def line_free(self, a, b) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.linalg.norm(b - a) / (self.res * 0.5)) + 1)
        pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
        return bool(np.all(self._free_points(pts)))


NEIGHBOURS = [d for d in itertools.product((-1, 0, 1), repeat=3) if d != (0, 0, 0)]
STEP = {d: math.sqrt(sum(x * x for x in d)) for d in NEIGHBOURS}


def astar(grid: Grid, start, goal, max_expand: int = 20000) -> list[np.ndarray] | None:
    """Collision-free waypoints from start to goal (both world points), or None."""
    start, goal = np.asarray(start, float), grid.nearest_free(goal)
    if grid.line_free(start, goal):
        return [start, goal]
    s, g = grid.free_cell(start), grid.free_cell(goal)
    free, shape = grid.free, grid.shape

    def h(c):
        return math.dist(c, g)
    openq = [(h(s), 0.0, s)]
    came, cost = {s: None}, {s: 0.0}
    n = 0
    while openq:
        _, gc, c = heapq.heappop(openq)
        if c == g:
            break
        if gc > cost[c] + 1e-9:
            continue
        n += 1
        if n > max_expand:
            return None
        for d in NEIGHBOURS:
            nb = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
            if not (0 <= nb[0] < shape[0] and 0 <= nb[1] < shape[1] and 0 <= nb[2] < shape[2]) or not free[nb]:
                continue
            nc = gc + STEP[d]
            if nc < cost.get(nb, math.inf):
                cost[nb], came[nb] = nc, c
                heapq.heappush(openq, (nc + h(nb), nc, nb))
    if g not in came:
        return None
    cells = []
    c = g
    while c is not None:
        cells.append(c)
        c = came[c]
    pts = [start] + [grid.center(c) for c in reversed(cells[1:-1])] + [goal]
    return shortcut(grid, pts)


def shortcut(grid: Grid, pts: list[np.ndarray]) -> list[np.ndarray]:
    """Greedy line-of-sight smoothing: from each kept point, jump to the farthest visible one."""
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not grid.line_free(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return out


def path_length(pts) -> float:
    return float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])))


def predict(pos, vel, t: float, gravity: float = 0.0, floor: float = 0.02) -> np.ndarray:
    """Where a drifting piece will be after t seconds: straight line, mirrored off the module's walls.
    With gravity, a moving piece falls to the floor; a piece at rest (on the deck, a rack or a pipe) stays put."""
    p = np.asarray(pos, float) + np.asarray(vel, float) * t
    if gravity:
        if np.linalg.norm(vel) < 0.02:
            return np.asarray(pos, float)  # at rest on the floor or on top of something: it stays there
        p[2] = max(floor, pos[2] + vel[2] * t - 0.5 * gravity * t * t)
    lo, hi = ROOM_LO + 0.03, ROOM_HI - 0.03
    for k in range(3):
        span = hi[k] - lo[k]
        q = (p[k] - lo[k]) % (2 * span)
        p[k] = lo[k] + (q if q <= span else 2 * span - q)
    return p


def eta(dist: float, vmax: float, accel: float) -> float:
    """Minimum time to cover dist from rest to rest, with a speed limit and an acceleration limit."""
    d_acc = vmax * vmax / accel
    if dist < d_acc:
        return 2 * math.sqrt(dist / accel)
    return 2 * vmax / accel + (dist - d_acc) / vmax
