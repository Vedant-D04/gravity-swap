"""Policies for the vacuum drone. Each is a class with act(sim) -> None, called at 50 Hz, which
calls sim.command(force, heading).

    planner  A* through the module + intercept prediction + a braking-aware speed profile
    greedy   flies straight at the nearest piece with a PD controller: no map, no prediction
    naive    full thrust straight at the nearest piece, no braking: what Earth intuition does in zero g
"""
from __future__ import annotations

import numpy as np

from sweeper import planner as pl
from sweeper.env import F_MAX
from sweeper.scene import DRONE_MASS, NOZZLE

POLICIES = ["planner", "greedy", "naive"]

# 98 directions: a coarse sphere, for choosing where to park relative to a piece
_g = np.array([(x, y, z) for x in range(-3, 4) for y in range(-3, 4) for z in range(-3, 4) if max(abs(x), abs(y), abs(z)) == 3], float)
_DIRS = _g / np.linalg.norm(_g, axis=1, keepdims=True)


class Planner:
    VMAX = 0.45       # m/s cruise
    ACCEL = 0.35      # m/s^2 planned (well under the thrusters' limit, so there's authority left to correct)
    STANDOFF = 0.24   # m: park the nozzle mouth this far short of the piece and let suction finish
    REPLAN_S = 0.6
    GIVE_UP_S = 20.0  # chasing one piece longer than this: try the others first

    def __init__(self, grid: pl.Grid | None = None):
        self.grid = grid or pl.Grid()
        self.target = None
        self.path: list[np.ndarray] = []
        self.goal = None
        self._next_plan = 0.0
        self.plans = 0
        self.skip: dict[str, float] = {}   # piece -> skip it until this time (it was too hard to reach)
        self._since = 0.0

    def _approach(self, sim, p_debris, from_pos):
        """Where to park the drone's centre so the nozzle faces the piece from close range.

        Candidates on shells around the piece; keep the free ones whose nozzle (pointing at the piece,
        as the attitude controller will turn it) ends up within reach, and take the closest to the drone.
        Pieces wedged against a wall or lying on a rack are reached from above or from the side."""
        best, score = None, np.inf
        for r in (0.40, 0.46, 0.52):
            for u in _DIRS:
                c = p_debris + u * r
                if sim.g and c[2] < 0.30:
                    continue
                h = p_debris - c
                h[2] = np.clip(h[2], -0.5, 0.5)
                axis = h / np.linalg.norm(h)
                mouth = c + NOZZLE[0] * axis
                gap = np.linalg.norm(p_debris - mouth)
                if gap > self.STANDOFF + 0.06 or np.dot(axis, (p_debris - mouth) / max(gap, 1e-9)) < 0.6:
                    continue
                if not self.grid.is_free(c):
                    continue
                s_ = np.linalg.norm(c - from_pos) + 0.5 * abs(u[2])
                if s_ < score:
                    best, score = c, s_
        if best is not None:
            return best
        d = p_debris - from_pos
        d /= max(np.linalg.norm(d), 1e-9)
        return self.grid.nearest_free(p_debris - d * (self.STANDOFF + NOZZLE[0]))

    def _intercept(self, sim, name):
        p, v = sim.debris_state(name)
        t = 0.0
        for _ in range(4):  # fixed point: time to get there <-> where it will be by then
            q = pl.predict(p, v, t, sim.g)
            goal = self._approach(sim, q, sim.pos)
            t = pl.eta(np.linalg.norm(goal - sim.pos) * 1.15, self.VMAX, self.ACCEL)
        return goal, q, t

    def choose(self, sim):
        """Next piece: the one with the shortest planned flight (A* length on the top candidates)."""
        cands = []
        for n in [n for n in sim.remaining() if self.skip.get(n, -1) < sim.time] or sim.remaining():
            goal, q, t = self._intercept(sim, n)
            cands.append((t, n, goal, q))
        cands.sort(key=lambda c: c[0])
        best = None
        for t, n, goal, q in cands[:3]:
            path = pl.astar(self.grid, sim.pos, goal)
            if path is None:
                continue
            L = pl.path_length(path)
            if best is None or L < best[0]:
                best = (L, n, path)
        if best is None:
            return None
        return best[1], best[2]

    def act(self, sim):
        if self.target is not None and self.target in sim.collected:
            self.target = None
        if self.target is not None and sim.time - self._since > self.GIVE_UP_S and len(sim.remaining()) > 1:
            self.skip[self.target] = sim.time + 15.0   # stuck on this one: do the others, come back later
            self.target = None
        if self.target is None or sim.time >= self._next_plan:
            if self.target is None:
                pick = self.choose(sim)
                if pick is None:
                    sim.command(-DRONE_MASS * 1.5 * sim.vel)
                    return
                self.target, self.path = pick
                self._since = sim.time
                sim.status = f"Target: {self.target.split('_')[0]}  ({len(sim.remaining())} left)"
            else:
                goal, _, _ = self._intercept(sim, self.target)
                path = pl.astar(self.grid, sim.pos, goal)
                if path is not None:
                    self.path = path
            self.plans += 1
            self._next_plan = sim.time + self.REPLAN_S
        p, v = sim.pos, sim.vel
        tp, tv = sim.debris_state(self.target)
        # follow the path: aim at the next corner, speed limited by how much path is left to brake on
        while len(self.path) > 2 and np.linalg.norm(self.path[1] - p) < 0.15:
            self.path.pop(1)
        nxt = self.path[1] if len(self.path) > 1 else self.path[0]
        remaining = np.linalg.norm(nxt - p) + pl.path_length(self.path[1:])
        corner = len(self.path) > 2
        # brake for corners too (to a crawl), not only for the goal
        d_next = np.linalg.norm(nxt - p)
        v_goal = np.sqrt(2 * self.ACCEL * max(remaining - 0.02, 0.0))
        v_corner = np.sqrt(0.08 ** 2 + 2 * self.ACCEL * d_next) if corner else np.inf
        speed = min(self.VMAX, v_goal, v_corner)
        dirn = (nxt - p) / max(d_next, 1e-6)
        v_des = dirn * speed
        near = remaining < 0.35
        if near:  # match the piece's drift while the nozzle closes in (in gravity, it is falling or lying still)
            v_des = v_des + (tv if not sim.g else _cap(tv * [1, 1, 0], 0.1))
        f = DRONE_MASS * 2.5 * (v_des - v)
        if remaining < 0.05:
            f += DRONE_MASS * 1.2 * (nxt - p)
        f = _cap(f, DRONE_MASS * 0.9)  # ~0.9 m/s^2 of authority for tracking
        sim.command(f, heading=tp - p)
        self.goal = nxt


class Greedy:
    """No map: PD straight at the nearest piece. Brakes, but cannot see the column or the racks."""
    def __init__(self):
        self.path, self.goal = [], None

    def act(self, sim):
        rem = sim.remaining()
        if not rem:
            sim.command(-DRONE_MASS * 1.5 * sim.vel)
            return
        p, v = sim.pos, sim.vel
        tp = min((sim.debris_state(n)[0] for n in rem), key=lambda q: np.linalg.norm(q - p))
        goal = tp - (tp - p) / max(np.linalg.norm(tp - p), 1e-9) * 0.40
        self.path, self.goal = [p, goal], goal
        f = DRONE_MASS * (0.8 * (goal - p) - 1.6 * v)
        sim.command(_cap(f, DRONE_MASS * 0.9), heading=tp - p)
        sim.status = f"Greedy: nearest piece ({len(rem)} left)"


class Naive:
    """Full thrust at the nearest piece and no braking: on Earth, friction would stop you. Not here."""
    def __init__(self):
        self.path, self.goal = [], None

    def act(self, sim):
        rem = sim.remaining()
        if not rem:
            sim.command(np.zeros(3))
            return
        p = sim.pos
        tp = min((sim.debris_state(n)[0] for n in rem), key=lambda q: np.linalg.norm(q - p))
        d = tp - p
        self.path, self.goal = [p, tp], tp
        sim.command(DRONE_MASS * 0.9 * d / max(np.linalg.norm(d), 1e-9), heading=d)
        sim.status = f"Naive: full thrust at nearest ({len(rem)} left)"


def _cap(f, fmax):
    n = np.linalg.norm(f)
    return f * (fmax / n) if n > fmax else f


def make(name: str):
    return {"planner": Planner, "greedy": Greedy, "naive": Naive}[name]()


assert F_MAX > DRONE_MASS * 0.9 + DRONE_MASS * 1.62  # tracking authority on top of lunar hover
