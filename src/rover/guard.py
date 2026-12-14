"""Three spheres: remember every floating object, and rescue the ones about to leave the arm's reach.

    inner   the work area around the rover
    middle  might drift away: remember it and keep watching
    outer   about to be lost: stop, grab it, and put it back in the inner sphere

Positions and speeds come from perception.perceive(), so camera tracking can replace
the simulator's true poses without any change here. Only used in zero gravity.
"""
from __future__ import annotations

import math

import numpy as np

from rover import perception
from rover.skills import SkillResult, catch

CENTER = np.array([0.04, 0.02, 0.62])
R_INNER, R_MIDDLE, R_OUTER = 0.28, 0.37, 0.45  # m; about as big as both arms can cover (83% measured, 77% at 0.50)
STILL = 0.002      # m/s; slower than this counts as not moving
SAFE_Z = 0.80      # carry height, above the floating parts
EMPTY_S = 11.0     # with a free hand, rescue anything that would escape sooner than this (Guard.empty_s)
HOLDING_S = 3.5    # with the battery in hand, only put it down for something this urgent
RELEASE_M_S = 0.004  # a released object drifting faster than this was pushed: grab it again
# Cameras can lose sight of a part behind the arm, and its estimated position then jumps, which
# looks like motion. So speeds are measured from clear sightings only, over a window, and a
# rescue starts only if the part stays urgent for several checks in a row.
WINDOW_S = 0.6     # speed = distance moved over about this long, clear sightings only
CONFIRM = 3        # checks in a row (0.1 s apart) an object must be urgent before a rescue
CONFIRM_N = 4        # camera speeds are noisy: only interrupt if the same part looks urgent this many checks in a row
COOLDOWN_S = 4.0     # after a rescue, let the repair carry on this long before interrupting again


class Preempt(Exception):
    def __init__(self, obj):
        super().__init__(obj)
        self.obj = obj


def zone(pos) -> str:
    d = np.linalg.norm(np.asarray(pos) - CENTER)
    return "inner" if d < R_INNER else "middle" if d < R_MIDDLE else "outer" if d < R_OUTER else "lost"


def time_to_exit(pos, vel) -> float:
    """Seconds until an object moving in a straight line leaves the outer sphere."""
    p, v = np.asarray(pos) - CENTER, np.asarray(vel)
    a, b, c = v @ v, p @ v, p @ p - R_OUTER ** 2
    if c >= 0:
        return 0.0
    if a < STILL ** 2:
        return math.inf
    return (-b + math.sqrt(b * b - a * c)) / a


class Guard:
    def __init__(self, sim, active: bool = True, empty_s: float = EMPTY_S):
        self.sim, self.active, self.empty_s = sim, active, empty_s
        self.tracks: dict[str, dict] = {}   # the memory: one record per object
        self.events: list[dict] = []        # what happened, in order
        self.lost: set[str] = set()
        self.tries: dict[str, int] = {}
        self.rescues = 0
        self.holding: str | None = None     # object in the gripper
        self.target: str | None = None      # object the arm is going for
        self.rescuing = False
        self.committed = False              # closing in on an object: too late to stop without knocking it
        self._next = 0.0
        self.seen: dict[str, list] = {}     # obj -> [(t, pos)] clear sightings in the last WINDOW_S
        self.streak: dict[str, int] = {}    # obj -> checks in a row it was urgent
        self._streak: tuple[str | None, int] = (None, 0)
        self._quiet_until = 0.0
        self._nudged: dict[str, float] = {}  # obj -> last time the hand (or what it holds) touched it
        self.update()

    def note(self, what, obj):
        self.events.append({"t": round(self.sim.time, 1), "event": what, "obj": obj})

    # ---------- memory ----------
    def update(self):
        now = self.sim.time
        for name, s in perception.perceive(self.sim).items():
            safe = name == self.holding or s.in_slot is not None
            z = "safe" if safe else zone(s.pos)
            vel = self._speed(name, s, now)
            t = math.inf if safe or vel is None else time_to_exit(s.pos, vel)
            before = self.tracks.get(name, {}).get("zone")
            if t == math.inf and name in self.tracks and vel is None and not safe:
                t = self.tracks[name]["exit_s"]   # not seen clearly: keep the last estimate
            self.streak[name] = self.streak.get(name, 0) + 1 if t < 25.0 else 0  # 25 s: the longest horizon asked (watch)
            self.tracks[name] = {"pos": s.pos, "vel": s.vel if vel is None else vel, "last_seen": s.last_seen, "zone": z, "exit_s": t}
            if z == "lost" and name not in self.lost:
                self.lost.add(name)
                self.note("lost", name)
            elif before and z != before and z in ("middle", "outer"):
                self.note(f"entered {z} sphere", name)
        self.sim.hud["tracks"] = [(n, r["zone"] if n not in self.lost else "lost", r["exit_s"]) for n, r in self.tracks.items()]

    def _speed(self, name, s, now):
        """Velocity from how far the part moved over the last WINDOW_S, using clear sightings only.
        None if there aren't enough of them yet."""
        hist = self.seen.setdefault(name, [])
        t_seen = float(getattr(s, "last_seen", now))
        if not hist or t_seen > hist[-1][0] + 1e-6:   # a new camera measurement (not a guess between frames)
            hist.append((t_seen, np.asarray(s.pos, float)))
        while hist and hist[0][0] < now - WINDOW_S:
            hist.pop(0)
        if len(hist) < 3 or hist[-1][0] - hist[0][0] < WINDOW_S / 2:
            return None
        # median of the speeds between every pair of sightings: one bad sighting can't fake motion
        pairs = [(q - p) / (u - t) for i, (t, p) in enumerate(hist) for u, q in hist[i + 1:] if u - t > 0.05]
        return np.median(pairs, axis=0) if pairs else None

    def urgent(self, within: float, confirm: int = CONFIRM) -> str | None:
        """The object that will escape first, if that is sooner than `within` seconds and it has
        looked that way for `confirm` checks in a row."""
        c = [(r["exit_s"], n) for n, r in self.tracks.items()
             if r["exit_s"] < within and n not in self.lost and self.tries.get(n, 0) < 4
             and (r["zone"] in ("outer", "lost") or self.streak.get(n, 0) >= confirm)]
        return min(c)[1] if c else None

    def tick(self):
        """Called on every control step. May interrupt the arm."""
        if self.sim.time < self._next:
            return
        self._next = self.sim.time + 0.1
        self.update()
        if not self.active or self.rescuing or self.committed:
            return
        obj = self.urgent(HOLDING_S if self.holding else self.empty_s)
        for n in self.tracks:
            if self._touched_by_hand(n):
                self._nudged[n] = self.sim.time
        if obj and self.sim.time - self._nudged.get(obj, -1e9) < 2.0:
            obj = None  # it only moves because the hand (or what the hand carries) just nudged it: don't drop everything
        if not obj or obj == self.target:
            self._streak = (None, 0)
            return
        n = self._streak[1] + 1 if self._streak[0] == obj else 1
        self._streak = (obj, n)
        lost_soon = self.tracks[obj]["exit_s"] < 1.5  # really about to go: no waiting
        if lost_soon or (n >= CONFIRM_N and self.sim.time >= self._quiet_until):
            self._streak = (None, 0)
            raise Preempt(obj)

    def _touched_by_hand(self, obj) -> bool:
        m, d = self.sim.model, self.sim.data
        me = m.body(obj).id
        held = m.body(self.holding).id if self.holding else -1
        for c in d.contact[:d.ncon]:
            a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if me in (a, b):
                other = b if a == me else a
                if other == held or m.body(other).name.startswith("robot/"):
                    return True
        return False

    # ---------- actions ----------
    def release(self, arm, obj, tries=2):
        """Let go without pushing: stop, open slowly, and leave straight up."""
        for i in range(tries):
            arm.wait(0.3)
            for k in range(60):
                arm.grip = 1.0 - (k + 1) / 60
                arm.tick()
            arm.wait(0.1)
            self.seen[obj] = []   # judge its speed only from what is seen after letting go
            arm.wait(WINDOW_S)
            self.update()
            v = self.tracks[obj]["vel"]
            if np.linalg.norm(v) < RELEASE_M_S or i == tries - 1:
                break
            ok, _ = catch._grab(arm, obj, 0.0)  # it got pushed: take hold again
            if not ok:
                break
        self.holding = None
        up = arm.pos + [0, 0, 0.14]
        arm.go(up, tol=0.02, vmax=0.2)

    def rise(self, arm, vmax=0.3):
        p = arm.pos
        if p[2] < SAFE_Z - 0.02:
            arm.go([p[0], p[1], SAFE_Z], tol=0.03, vmax=vmax)

    def parking_spot(self, obj):
        """The roomiest place in the inner sphere, clear of other objects and of the rover's slot."""
        avoid = [r["pos"][:2] for n, r in self.tracks.items() if n != obj and r["zone"] not in ("lost",)]
        avoid.append(self.sim.site_pos("slot_battery")[:2])
        best, room = CENTER, -1.0
        for x in np.arange(0.0, 0.25, 0.03):
            for y in np.arange(-0.14, 0.20, 0.03):
                p = np.array([x, y, 0.64])
                if np.linalg.norm(p - CENTER) > 0.18:
                    continue
                d = min(np.linalg.norm(p[:2] - q) for q in avoid)
                if d > room:
                    best, room = p, d
        return best

    def rescue(self, arm, obj) -> bool:
        """Put down whatever is in hand, fetch obj, and leave it at rest in the inner sphere."""
        self.rescuing = True
        self.tries[obj] = self.tries.get(obj, 0) + 1
        name = obj.replace("_", " ")
        try:
            if self.holding:
                held = self.holding
                self.sim.set_state("REPAIRING", f"Parking the {held.replace('_', ' ')} to save the {name}")
                self.note("parked", held)
                if self.tracks.get(obj, {}).get("exit_s", 0.0) > 4.0:
                    # time enough to put it down somewhere safe first, not wherever the hand happens to be
                    self.rise(arm)
                    spot = self.parking_spot(held)
                    arm.go([spot[0], spot[1], SAFE_Z], tol=0.03, vmax=0.35)
                    arm.go(spot, tol=0.015, vmax=0.3)
                self.release(arm, held, tries=1)
            self.sim.set_state("REPAIRING", f"RESCUE! The {name} is drifting away")
            self.note("rescue started", obj)
            arm.grip = 0.0
            self.rise(arm)
            ok, _ = catch._grab(arm, obj, 0.0)
            if not ok:
                raise catch.Fail("lost_grip")
            self.holding = obj
            self.sim.set_state("REPAIRING", f"Bringing the {name} back")
            arm.wait(0.2)
            self.rise(arm, vmax=0.18)  # pull gently: a fast lift can tear a part out of a shallow grip
            spot = self.parking_spot(obj)
            arm.go([spot[0], spot[1], SAFE_Z], tol=0.03, vmax=0.3)
            arm.go(spot, tol=0.01, vmax=0.3)
            self.release(arm, obj)
            self.rescues += 1
            self.note("rescued", obj)
            return True
        except catch.Fail as e:
            self.note(f"rescue failed: {e}", obj)
            self.holding = None
            arm.grip = 0.0
            return False
        finally:
            self.rescuing = False
            self._quiet_until = self.sim.time + COOLDOWN_S
            self.update()

    def repair_battery(self, jolt=0.0) -> SkillResult:
        """Fit the battery, stopping to rescue anything that is about to escape, then carry on."""
        sim, start = self.sim, self.sim.time
        while True:
            arm = catch.Arm(sim, start + 120)
            self.target = "battery"
            try:
                try:
                    kick = jolt if sim.jolt_until < 0 else 0.0
                    r = catch.replace_battery(sim, kick, arm=arm)
                    return SkillResult(r.ok, r.reason, sim.time - start, r.touched)
                except Preempt as e:
                    self.note("repair interrupted", "battery")
                    self.target = None
                    self.rescue(arm, e.obj)
                    if sim.data.eq_active[sim.model.equality("eq_battery").id]:
                        return SkillResult(True, "done", sim.time - start, ["battery"])  # it was already fitted
                    self.note("repair resumed", "battery")
            except catch.Fail as e:
                return SkillResult(False, str(e), sim.time - start, ["battery"])
            finally:
                self.target = self.holding = None
                self.committed = False

    def watch(self, seconds: float, limit: float = 45.0):
        """Keep objects in reach for at least this long, and until none is about to escape."""
        sim = self.sim
        start = sim.time
        arm = catch.Arm(sim, 1e9)
        self.rescuing = True  # this loop decides by itself; don't interrupt it
        while sim.time < start + seconds or (self.active and sim.time < start + limit and self.urgent(25.0)):
            obj = self.urgent(25.0) if self.active else None
            if obj:
                try:
                    self.rescue(arm, obj)
                except catch.Fail:
                    pass
                self.rescuing = True
                sim.set_state("REPAIRED", "Watching for drifting parts")
            else:
                arm.tick()
        self.rescuing = False
