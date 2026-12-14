"""Catch a part that may be drifting, and seat the battery in the rover. Works on any robot YAML.

Reads parts only through sim.true_pose / sim.believed_rot / sim.slot_error(believed=True):
the simulator's poses by default, the camera estimate with perception="vision".
"""
from __future__ import annotations

import mujoco
import numpy as np

from rover.sim.env import Action
from rover.skills import SkillResult

DT = 0.02
GRASP_UP = 0.006  # hold the battery slightly above its middle
# gripper pointing straight down, fingers closing along world X (the battery's 35 mm side)
GRIP = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
FLIP = np.diag([-1.0, -1.0, 1.0])


class Fail(Exception):
    pass


class Arm:
    """Steers the gripper with velocity control at 50 Hz, keeping it pointed down."""

    def __init__(self, sim, time_limit):
        self.sim, self.deadline = sim, sim.time + time_limit
        m = sim.model
        ids = [m.joint(j).id for j in sim.robot.arm_joints]
        self.vadr = np.array([m.jnt_dofadr[i] for i in ids])
        self.lo = np.array([m.jnt_range[i][0] if m.jnt_limited[i] else -1e3 for i in ids]) + 0.02
        self.hi = np.array([m.jnt_range[i][1] if m.jnt_limited[i] else 1e3 for i in ids]) - 0.02
        self.tcp = m.site("robot/tcp").id
        self.home = np.array(sim.robot.home_rad)
        self.q, self.grip = sim.arm_q(), 0.0  # grip: 0 open, 1 closed
        self.scratch = mujoco.MjData(m)
        self._fk(self.home)
        R = self.scratch.site_xmat[self.tcp].reshape(3, 3)
        self.rot = max((GRIP, GRIP @ FLIP), key=lambda g: np.trace(g.T @ R))  # whichever is nearer home
        self.home_rot = self.rot

    @property
    def pos(self):
        return self.sim.tcp_pose()[0]

    def _fk(self, q):
        d = self.scratch
        d.qpos[:] = self.sim.data.qpos
        d.qpos[self.sim._arm_qadr] = q
        mujoco.mj_kinematics(self.sim.model, d)
        mujoco.mj_comPos(self.sim.model, d)
        return d.site_xpos[self.tcp].copy()

    def toward(self, target, vmax=0.25, feed=None):
        """One control step toward target; feed is the target's own velocity."""
        target = np.asarray(target, float)
        if not np.isfinite(target).all():
            raise Fail("out_of_reach")
        m, d = self.sim.model, self.scratch
        commanded = self._fk(self.q)
        if feed is not None:  # aim ahead by however far the real arm trails its command
            lag = commanded - self.pos
            target = target + lag * min(1.0, 0.03 / max(1e-9, np.linalg.norm(lag)))
        v = 5.0 * (target - commanded)
        n = np.linalg.norm(v)
        if n > vmax:
            v *= vmax / n
        if feed is not None:
            v = v + feed
        R = d.site_xmat[self.tcp].reshape(3, 3)
        w = 1.5 * sum(np.cross(R[:, i], self.rot[:, i]) for i in range(3))
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
        J = np.vstack([jp, jr])[:, self.vadr]
        pinv = J.T @ np.linalg.inv(J @ J.T + 1e-3 * np.eye(6))
        qd = pinv @ np.hstack([v, w])
        qd += (np.eye(len(self.q)) - pinv @ J) @ (self.home - self.q)  # spare joints stay near home
        qd *= min(1.0, 1.5 / max(1e-9, np.abs(qd).max()))
        self.q = np.clip(self.q + qd * DT, self.lo, self.hi)
        self.tick()

    def tick(self):
        if self.sim.time > self.deadline:
            raise Fail("timeout")
        self.sim.step(Action(arm_q=self.q, gripper=self.grip), n=10)
        if self.sim.guard:
            self.sim.guard.tick()  # may interrupt, to rescue something

    def go(self, target, tol=0.006, vmax=0.25, limit=8.0):
        end = self.sim.time + limit
        while np.linalg.norm(self.pos - target) > tol:
            if self.sim.time > end:
                raise Fail("out_of_reach")
            self.toward(target, vmax)

    def wait(self, seconds):
        for _ in range(int(seconds / DT)):
            self.tick()


def held(sim, obj) -> bool:
    """True if at least two parts of the gripper are touching obj and it is between the fingers."""
    m, d = sim.model, sim.data
    target, fingers = m.body(obj).id, set()
    for c in d.contact[:d.ncon]:
        a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if target in (a, b):
            other = b if a == target else a
            if m.body(other).name.startswith("robot/"):
                fingers.add(other)
    return len(fingers) >= 2 and np.linalg.norm(sim.true_pose(obj)[0] - sim.tcp_pose()[0]) < 0.04


def _turn(arm, obj):
    """Turn the gripper so its fingers close across the part's narrow side."""
    R = arm.sim.believed_rot(obj)
    # the direction the fingers close along: the battery's 35 mm side, across the antenna, through the wheel
    close = {"battery": R[:, 0], "antenna": np.cross(R[:, 2], [0, 0, 1]), "spare_wheel": R[:, 2]}.get(obj, R[:, 0])[:2]
    if np.linalg.norm(close) < 0.3:
        return
    cx, cy = close / np.linalg.norm(close)
    g = np.array([[-cy, cx, 0], [cx, cy, 0], [0, 0, -1]], float)
    now = arm.rot
    arm.rot = max((g, g @ FLIP), key=lambda r: np.trace(r.T @ now))


def _grab(arm, obj, jolt) -> tuple[bool, bool]:
    """Match the part's motion from above, close in, and grip. Returns (held, it was drifting)."""
    sim = arm.sim
    arm.rot = arm.home_rot
    _turn(arm, obj)
    offset, steady, jolt_at, drifting = 0.11, 0, None, False
    stall, last = 0, arm.pos
    seen = []
    base = sim.site_pos("robot_base")
    arm.grip = 0.0
    end = sim.time + 12
    while True:
        p, _, vel = sim.true_pose(obj)
        drifting = drifting or np.linalg.norm(vel) > 0.01
        goal = p + [0, 0, offset + GRASP_UP]
        err = np.linalg.norm(arm.pos - goal)
        if jolt and jolt_at is None and err < 0.05:
            sim.jolt(jolt)
            jolt_at, steady = sim.time, 0
            sim.set_state("REPAIRING", f"THRUSTER JOLT! {obj.replace('_', ' ').capitalize()} drifting")
        settling = jolt_at is not None and sim.time < jolt_at + 1.0
        if jolt_at is not None and not settling:
            sim.set_state("REPAIRING", f"Catching the {obj.replace('_', ' ')} mid-air")
        steady = steady + 1 if err < 0.012 and not settling else 0
        if offset > 0 and (steady > 5 or (offset < 0.11 and err < 0.025)):
            offset = max(0.0, offset - 0.16 * DT)
            if sim.guard:
                sim.guard.committed = True
        elif offset == 0 and err < 0.006:
            break
        elif offset == 0 and err < 0.02 and not drifting:
            # a thin part lying on a surface: the fingers touch down before the hand reaches its middle
            stall = stall + 1 if np.linalg.norm(arm.pos - last) < 0.0005 else 0
            if stall > 15:
                break
        last = arm.pos
        if sim.time > end or np.linalg.norm(p - base) > 1.0:
            raise Fail("out_of_reach")
        if offset == 0:
            seen.append(_hand_ref(sim, arm, obj, p))
        arm.toward(goal, vmax=0.5, feed=vel)
    if seen:
        # the last clear look at the part, just before the fingers hide it: where it sits relative to the hand
        refs = seen[-8:]
        sim.grasp_ref = getattr(sim, "grasp_ref", {})
        sim.grasp_ref[obj] = (np.median([r[0] for r in refs], axis=0), refs[-1][1])
    vel = sim.true_pose(obj)[2]
    arm.grip = 1.0
    for k in range(40):  # keep moving with it while the fingers close
        here = arm.pos if k > 15 else sim.true_pose(obj)[0] + [0, 0, GRASP_UP]
        arm.toward(here, vmax=0.1, feed=vel * max(0, 1 - k / 15))
    for _ in range(50):  # give slow fingers up to a second to close
        if held(sim, obj):
            break
        arm.tick()
    ok = held(sim, obj)
    if sim.guard:
        sim.guard.committed = False
        if ok:
            sim.guard.holding = obj
    return ok, drifting


def catch(sim, obj, jolt=0.0, time_limit=60, arm=None) -> SkillResult:
    """Grab obj, whether it is resting or drifting."""
    start = sim.time
    sim.set_state("REPAIRING", f"Reaching for the {obj.replace('_', ' ')}")
    try:
        arm = arm or Arm(sim, time_limit)
        for attempt in range(3):
            ok, drifting = _grab(arm, obj, jolt if attempt == 0 else 0.0)
            if ok:
                name = obj.replace("_", " ").capitalize()
                sim.set_state("REPAIRING", f"{name} caught!" if drifting else f"{name} secured")
                return SkillResult(True, "done", sim.time - start, [obj])
        raise Fail("lost_grip")
    except Fail as e:
        return SkillResult(False, str(e), sim.time - start, [obj])


def _hand_ref(sim, arm, obj, p):
    """(part position, part rotation), both in the gripper's frame."""
    H = sim.data.site("robot/tcp").xmat.reshape(3, 3)
    return H.T @ (np.asarray(p) - arm.pos), H.T @ sim.believed_rot(obj)


def _from_grasp(sim, obj):
    """With camera-only perception, the part is half hidden by the fingers once held, so its orientation
    estimate drifts by 10 degrees or more (more than the slot allows). Its rotation relative to the hand,
    seen just before the fingers closed, stays right, since the part can't turn in a closed grip."""
    if sim.tracker is None or obj not in getattr(sim, "grasp_ref", {}):
        return None
    return sim.grasp_ref[obj]


def _square(R_rel):
    """Closing fingers square a box up against them, so in the hand the battery's axes line up with the
    hand's (to within ~3 degrees, measured). Snap a noisy camera estimate to the nearest such pose."""
    best, score = R_rel, -np.inf
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    P = np.zeros((3, 3))
                    for i, (j, sg) in enumerate(zip(perm, (sx, sy, sz))):
                        P[j, i] = sg
                    if np.linalg.det(P) < 0:
                        continue
                    sc = np.trace(P.T @ R_rel)
                    if sc > score:
                        best, score = P, sc
    return best


def _grip_offset(sim, arm, samples: int = 6, obj: str = "battery") -> np.ndarray:
    """Gripper position minus the part's position, averaged over a few camera frames."""
    offs = []
    for _ in range(samples):
        offs.append(arm.pos - sim.true_pose(obj)[0])
        arm.wait(0.1)
    return np.median(offs, axis=0)


def _press_down(sim, arm, depth=0.012, speed=0.01) -> bool:
    """The camera's depth is a few mm off: lower the battery slowly until the slot takes it or it stops moving."""
    start, z0 = arm.pos.copy(), arm.pos[2]
    stall = 0
    while arm.pos[2] > z0 - depth and stall < 10:
        before = arm.pos[2]
        arm.toward(start - [0, 0, depth + 0.004], vmax=speed)
        if sim.latch_battery():
            return True
        stall = stall + 1 if before - arm.pos[2] < 0.00005 else 0
    arm.go(start, tol=0.003, vmax=0.03, limit=2.0) if np.linalg.norm(arm.pos - start) > 0.003 else None
    return False


def _spiral_search(sim, arm, center, radius=0.025, pitch=0.003, speed=0.03) -> bool:
    """The camera estimate is a few mm off, so feel for the slot the way real robots insert pegs: small circles
    growing outwards (and a little lower each turn) until the slot's magnet catches the battery."""
    sim.set_state("REPAIRING", "Feeling for the slot")
    r, a = 0.0, 0.0
    while r < radius and sim.time < arm.deadline - 0.5:
        a += speed * DT / max(r, 0.002)
        r = pitch * a / (2 * np.pi)
        p = center + [r * np.cos(a), r * np.sin(a), -0.004 * min(1.0, r / radius)]
        arm.toward(p, vmax=0.08)
        if sim.latch_battery():
            return True
    return False


def replace_battery(sim, jolt=0.0, time_limit=60, arm=None, grabbed=False) -> SkillResult:
    """jolt (m/s): kick the station as the arm reaches for the battery. 0 for no kick.
    grabbed: the arm already holds the battery (other policies grasp their own way), so skip the catch."""
    start = sim.time
    arm = arm or Arm(sim, time_limit)
    if not grabbed:
        got = catch(sim, "battery", jolt, arm=arm)
        if not got.ok:
            return got
    if sim.guard:
        sim.guard.holding = "battery"
    slot = sim.site_pos("slot_battery")
    try:
        arm.wait(0.1)
        here = arm.pos
        arm.go([here[0], here[1], max(here[2], slot[2] + 0.12)], tol=0.02, vmax=0.35)
        sim.set_state("REPAIRING", "Carrying it to the rover")
        # turn the hand so the battery ends up level and lined up with its slot (either way round fits)
        hand = sim.data.site("robot/tcp").xmat.reshape(3, 3)
        ref = _from_grasp(sim, "battery")
        if ref is not None:
            bat = hand @ _square(ref[1])
        elif sim.tracker is not None:
            bat = hand @ _square(hand.T @ sim.believed_rot("battery"))
        else:
            bat = sim.believed_rot("battery")
        arm.rot = max((np.eye(3), FLIP), key=lambda r: np.trace(r.T @ bat)) @ bat.T @ hand
        for _ in range(150):
            arm.toward(arm._fk(arm.q))
            if ref is None and sim.slot_error(believed=True)[1] < 3:
                break
            if ref is not None and np.trace(arm.rot.T @ sim.data.site("robot/tcp").xmat.reshape(3, 3)) > 2.998:
                break
        # where the battery sits in the hand: measured once, here, while the cameras can see it.
        # It doesn't move in the grip, so from now on the arm's own joint readings place it exactly.
        hold = _grip_offset(sim, arm)
        arm.go(slot + hold + [0, 0, 0.12], tol=0.01, vmax=0.4)
        arm.go(slot + hold + [0, 0, 0.04], tol=0.006, vmax=0.3)
        if not held(sim, "battery"):
            raise Fail("lost_grip")
        sim.set_state("REPAIRING", "Seating the battery")
        end = sim.time + 6
        while np.linalg.norm(arm.pos - hold - slot) > 0.004 and sim.time < end:
            arm.toward(slot + hold, vmax=0.1)
        if not sim.latch_battery() and not _press_down(sim, arm) and not _spiral_search(sim, arm, slot + hold):
            raise Fail("not_seated")
        if sim.guard:
            sim.guard.holding = None
        arm.grip = 0.0
        arm.wait(0.3)
        arm.go(arm.pos + [0, 0, 0.15], tol=0.03, vmax=0.35)
        if sim.slot_error(believed=True)[0] > 0.008:
            raise Fail("not_seated")
        return SkillResult(True, "done", sim.time - start, ["battery"])
    except Fail as e:
        return SkillResult(False, str(e), sim.time - start, ["battery"])


def stow_part(sim, obj, jolt=0.0, time_limit=60, arm=None, grabbed=False) -> SkillResult:
    """Catch a loose part (antenna, sensor cube, spare wheel), carry it to its spot on the rover and let go there.
    Unlike the battery there is no latch: the part has to stay put on its own, so the arm stops dead before releasing."""
    from rover.sim.env import SLOTS
    start = sim.time
    name = obj.replace("_", " ")
    arm = arm or Arm(sim, time_limit)
    if not grabbed:
        got = catch(sim, obj, jolt, arm=arm)
        if not got.ok:
            return got
    if sim.guard:
        sim.guard.holding = obj
    slot = sim.site_pos(SLOTS[obj])
    try:
        arm.wait(0.1)
        here = arm.pos
        arm.go([here[0], here[1], max(here[2], slot[2] + 0.12)], tol=0.02, vmax=0.35)
        sim.set_state("REPAIRING", f"Carrying the {name} to the rover")
        hold = _grip_offset(sim, arm, obj=obj)
        arm.go(slot + hold + [0, 0, 0.12], tol=0.01, vmax=0.4)
        arm.go(slot + hold + [0, 0, 0.03], tol=0.006, vmax=0.3)
        if not held(sim, obj):
            raise Fail("lost_grip")
        sim.set_state("REPAIRING", f"Placing the {name}")
        if sim.guard:
            sim.guard.committed = True  # a few seconds from done: letting go mid-placement would fling the part
        end = sim.time + 5
        while np.linalg.norm(arm.pos - hold - slot - [0, 0, 0.005]) > 0.004 and sim.time < end:
            arm.toward(slot + hold + [0, 0, 0.005], vmax=0.08)
        arm.wait(0.4)  # stop dead, so the part isn't flung when the fingers open
        sim.dock(obj)  # the dock's magnet takes it, if it is close enough to its spot
        if sim.guard:
            sim.guard.holding = None
            sim.guard.committed = False
        for k in range(60):  # open slowly, so the fingers don't flick it
            arm.grip = 1.0 - (k + 1) / 60
            arm.tick()
        arm.wait(0.3)
        arm.go(arm.pos + [0, 0, 0.12], tol=0.03, vmax=0.15)
        arm.wait(0.5)
        if np.linalg.norm(sim.true_pose(obj)[0] - slot) > 0.03:
            raise Fail("not_placed")
        sim.set_state("REPAIRING", f"{name.capitalize()} in place")
        return SkillResult(True, "done", sim.time - start, [obj])
    except Fail as e:
        return SkillResult(False, str(e), sim.time - start, [obj])
    finally:
        if sim.guard:
            sim.guard.committed = False
