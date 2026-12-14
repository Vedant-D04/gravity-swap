"""The sweeper simulation: thrusters, attitude hold, suction, and the referee.

The drone is a free body. A policy asks for a force (world frame, N) and a heading; the thrusters
deliver at most F_MAX in total, and reaction wheels turn the drone to face the heading. In lunar
gravity part of the thrust goes to hovering. The nozzle pulls in any debris inside its cone and
range; a piece that reaches the mouth is collected.
"""
from __future__ import annotations

import math
import time

import mujoco
import numpy as np

from sweeper import scene

F_MAX = 24.0          # N, all thrusters together (8 kg drone: 3 m/s^2 in zero g; lunar hover takes 13 N)
SUCK_RANGE = 0.40     # m from the nozzle
SUCK_CONE = math.radians(70)
SUCK_ACCEL = 2.5      # m/s^2 pull on debris inside the cone
COLLECT_R = 0.06      # m: debris this close to the mouth is in the bin
CRASH_SPEED = 0.15    # m/s: touching a wall or rack faster than this is a collision
GRAVITY = {"space": 0.0, "moon": 1.62}


class Sweeper:
    def __init__(self):
        self.model = self.data = None
        self.realtime, self.speed = False, 1.0
        self.on_step = None

    def reset(self, seed: int = 1, n_debris: int = 10, world: str = "space", drift: float = 0.04):
        self.rng = np.random.default_rng(seed)
        self.world, self.g = world, GRAVITY[world]
        if getattr(self, "_key", None) != (n_debris, world):
            lay = scene.build(n_debris, self.rng, self.g)
            self.model = mujoco.MjModel.from_xml_string(lay.xml)
            self.data = mujoco.MjData(self.model)
            self.debris, self._key = lay.debris, (n_debris, world)
            self._orig = (self.model.geom_contype.copy(), self.model.geom_conaffinity.copy(),
                          self.model.geom_rgba.copy(), self.model.body_gravcomp.copy())
        else:  # same world: reuse the model (and the viewer showing it); undo what collecting changed
            m = self.model
            m.geom_contype[:], m.geom_conaffinity[:], m.geom_rgba[:], m.body_gravcomp[:] = (a.copy() for a in self._orig)
            mujoco.mj_resetData(m, self.data)
        self.bid = {n: self.model.body(n).id for n in self.debris}
        self.drone = self.model.body("drone").id
        self.hull = self.model.geom("drone_hull").id
        self.noz = self.model.site("nozzle").id
        self.dadr = {n: self.model.jnt_dofadr[self.model.body_jntadr[b]] for n, b in self.bid.items()}
        self.qadr = {n: self.model.jnt_qposadr[self.model.body_jntadr[b]] for n, b in self.bid.items()}
        self._place_debris(drift)
        self.collected: dict[str, float] = {}
        self.collisions: list[dict] = []
        self.dv = 0.0          # delta-v spent by the thrusters, m/s (hovering included)
        self.force = np.zeros(3)
        self.heading = np.array([1.0, 0, 0])
        self.status = "Ready"
        self._wall = None
        self._touching = False
        mujoco.mj_forward(self.model, self.data)

    def _place_debris(self, drift):
        from sweeper.planner import Grid
        grid = Grid(margin=-scene.DRONE_R + 0.06)  # debris needs only a little room
        start = self.model.body_pos[self.drone]
        for n in self.debris:
            for _ in range(500):
                p = self.rng.uniform(scene.ROOM_LO + 0.2, scene.ROOM_HI - 0.2)
                if grid.is_free(p) and np.linalg.norm(p - start) > 0.8:
                    break
            a = self.qadr[n]
            q = self.rng.normal(size=4)
            self.data.qpos[a:a + 7] = [*p, *(q / np.linalg.norm(q))]
            d = self.dadr[n]
            v = self.rng.normal(size=3)
            self.data.qvel[d:d + 3] = drift * self.rng.uniform(0.3, 1.0) * v / np.linalg.norm(v)
            self.data.qvel[d + 3:d + 6] = self.rng.normal(0, 1.0, 3)

    # ---------- reads ----------
    @property
    def time(self):
        return float(self.data.time)

    @property
    def pos(self):
        return self.data.xpos[self.drone].copy()

    @property
    def vel(self):
        return self.data.qvel[0:3].copy()

    def nozzle(self):
        return self.data.site_xpos[self.noz].copy()

    def debris_state(self, n):
        a, d = self.qadr[n], self.dadr[n]
        return self.data.qpos[a:a + 3].copy(), self.data.qvel[d:d + 3].copy()

    def remaining(self):
        return [n for n in self.debris if n not in self.collected]

    # ---------- stepping ----------
    def command(self, force, heading=None):
        self.force = np.asarray(force, float)
        if heading is not None and np.linalg.norm(heading[:2]) > 1e-6:
            self.heading = np.asarray(heading, float)

    def step(self, n: int = 5):
        m, d = self.model, self.data
        for _ in range(n):
            d.xfrc_applied[:] = 0
            # thrusters: hover first, then whatever the policy asked for, capped at F_MAX in total
            hover = np.array([0, 0, scene.DRONE_MASS * self.g])
            f = hover + self.force
            norm = np.linalg.norm(f)
            if norm > F_MAX:
                f *= F_MAX / norm
            d.xfrc_applied[self.drone, :3] = f
            self.dv += np.linalg.norm(f) / scene.DRONE_MASS * m.opt.timestep
            d.xfrc_applied[self.drone, 3:] = self._attitude()
            self._suction()
            mujoco.mj_step(m, d)
            self._referee()
        if self.on_step:
            self.on_step()
        if self.realtime:
            now = time.monotonic()
            if self._wall is None or now - self._wall > 0.5:
                self._wall = now
            self._wall += n * m.opt.timestep / max(self.speed, 1e-3)
            time.sleep(max(0.0, self._wall - now))

    def _attitude(self):
        """Reaction wheels: keep the drone level and turn the nozzle to face the heading."""
        R = self.data.xmat[self.drone].reshape(3, 3)
        h = self.heading.copy()
        h[2] = np.clip(h[2], -0.5, 0.5)
        x = h / np.linalg.norm(h)
        y = np.cross([0, 0, 1.0], x)
        y /= max(np.linalg.norm(y), 1e-9)
        z = np.cross(x, y)
        want = np.column_stack([x, y, z])
        E = want @ R.T
        err = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        w = self.data.qvel[3:6]
        w_world = R @ w
        I = scene.DRONE_MASS * 0.4 * scene.DRONE_R ** 2
        return I * (12.0 * err - 6.0 * w_world)

    def _suction(self):
        d = self.data
        mouth = d.site_xpos[self.noz]
        axis = d.xmat[self.drone].reshape(3, 3)[:, 0]
        for n in self.remaining():
            b = self.bid[n]
            r = mouth - d.xpos[b]
            dist = np.linalg.norm(r)
            if dist < COLLECT_R:
                self._collect(n)
                continue
            if dist < SUCK_RANGE and np.dot(-r / dist, axis) > math.cos(SUCK_CONE):
                m = self.model.body_mass[b]
                vrel = d.qvel[self.dadr[n]:self.dadr[n] + 3] - d.qvel[0:3]
                d.xfrc_applied[b, :3] += m * (SUCK_ACCEL * r / dist - 2.0 * vrel + np.array([0, 0, self.g]))

    def _collect(self, n):
        self.collected[n] = self.time
        b = self.bid[n]
        for g in range(self.model.ngeom):
            if self.model.geom_bodyid[g] == b:
                self.model.geom_contype[g] = self.model.geom_conaffinity[g] = 0
                self.model.geom_rgba[g, 3] = 0.0
        a, dd = self.qadr[n], self.dadr[n]
        self.data.qpos[a:a + 3] = [0, 0, -10 - len(self.collected)]  # into the bin
        self.data.qvel[dd:dd + 6] = 0
        self.model.body_gravcomp[b] = 1.0

    def _referee(self):
        d = self.data
        touching = False
        for i in range(d.ncon):
            c = d.contact[i]
            if self.hull in (c.geom1, c.geom2):
                touching = True
                if not self._touching:
                    v = float(np.linalg.norm(d.qvel[0:3]))
                    if v > CRASH_SPEED:
                        self.collisions.append({"t": round(self.time, 1), "speed": round(v, 2)})
                    self._touching = True
        if not touching:
            self._touching = False
