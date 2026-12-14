"""Stream A. The one Sim everything shares: scene + chosen robot + physics switch.

Interface (do not change without telling the team):
    sim = Sim()
    sim.reset(seed=1, physics="space", robot="panda")
    sim.step(action)                  # action = Action(arm_q=..., gripper=0..1) or None
    sim.jolt()                        # thruster jolt on every loose part
    sim.render("front_cam")           # HxWx3 uint8; overview_cam also draws the mission display
    sim.render("top_cam", 320, 240)   # ceiling camera, looking straight down; also "side_cam"
    sim.depth("top_cam", 320, 240)    # HxW distances in metres
    sim.pixel_to_world("top_cam", u, v, depth)   # -> world (x, y, z)
    sim.g_vec                         # (3,) gravity, read it from here, never from XML
    sim.tcp_pose()                    # (pos(3), quat wxyz(4)) of robot/tcp
    sim.true_pose(obj)                # ground truth, ONLY for fake skills / expert recorder
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import mujoco
import numpy as np

from rover import robots
from rover.paths import ASSETS
from rover.sim import hud, scene, space_physics
from rover.sim.fetch_assets import ensure_scene

LATCH_M, LATCH_DEG = 0.008, 10   # how close the battery must be for its slot to hold it
LOOSE = ["battery", "antenna", "sensor_cube", "spare_wheel"]  # + screw_1..3 once A adds them
SLOTS = {"battery": "slot_battery", "antenna": "slot_antenna", "sensor_cube": "slot_sensor", "spare_wheel": "slot_wheel"}


@dataclass
class Action:
    arm_q: np.ndarray | None = None   # joint position targets (rad), len = arm DOF
    gripper: float | None = None      # 0 = open, 1 = closed


class Sim:
    def __init__(self, scene: str = "rover_bench.xml"):
        self.scene_path = ASSETS / scene
        self.lock = threading.Lock()  # the camera renders from another thread
        self.model = self.data = None
        self.robot: robots.RobotSpec | None = None
        self.physics = "earth"
        self.effects: dict = {}
        self._renderer = self._rendered_model = self._depth = None
        self.realtime = False   # True: run at real speed, so people can watch
        self.speed = 1.0        # with realtime: 2.0 runs twice as fast as real time
        self.jolt_other = space_physics.JOLT_OTHER  # the jolt kicks the other part this much harder than the battery
        self.tracker = None
        self.on_step = None     # called every 20 ms of simulated time, e.g. to record video

    # ---------- lifecycle ----------
    def reset(self, seed: int = 0, physics: str = "earth", robot: str = "panda", effects: dict | None = None,
              randomize: bool = False):
        """randomize: move every part a few cm from its usual spot and turn it, differently for each seed."""
        with self.lock:
            if self.robot is None or self.robot.name != robot:
                ensure_scene()
                spec = mujoco.MjSpec.from_file(str(self.scene_path))
                new = robots.load(robot)
                robots.attach(spec, new)
                _add_planner_sensors(spec)
                _add_docks(spec)
                _add_show_cams(spec)
                self.model = spec.compile()
                self.robot = new
            self.data = mujoco.MjData(self.model)
            self.rng = np.random.default_rng(seed)
            self.physics = physics
            self.effects = space_physics.set_world(self.model, self.data, physics, effects)
            self.loose_body_ids = [self.model.body(n).id for n in scene.LOOSE]
            self.jolt_until, self.jolt_dv = -1.0, {}
            self.guard = None
            self.grasp_ref = {}   # part -> where it sat relative to the hand when grasped (camera mode)
            if getattr(self, "tracker", None) is not None:
                self.tracker.close()
            self.tracker = None
            self._wall = None
            self._arm_qadr = [self.model.joint(j).qposadr[0] for j in self.robot.arm_joints]
            self._arm_act = [self.model.actuator(a).id for a in self.robot.arm_actuators]
            self._grip_act = self.model.actuator(self.robot.gripper_actuator).id
            home = np.array(self.robot.home_rad)
            self.data.qpos[self._arm_qadr] = home
            self.data.ctrl[self._arm_act] = home
            self.data.ctrl[self._grip_act] = self.robot.gripper_open
            for name in scene.LOOSE:
                pos, quat = scene.START[physics][name]
                adr = self.model.joint(f"{name}_free").qposadr[0]
                jitter = self.rng.uniform(-0.02, 0.02, 2) if name == "battery" else (0, 0)
                quat = np.array(quat, float) / np.linalg.norm(quat)
                shift = np.array([*jitter, 0.0])
                if randomize and name in scene.PARTS:
                    shift = np.r_[self.rng.uniform(-0.03, 0.03, 2), self.rng.uniform(-0.03, 0.03) if physics == "space" else 0.0]
                    spin = np.zeros(4)
                    axis = self.rng.normal(size=3) if physics == "space" else np.array([0.0, 0.0, 1.0])
                    mujoco.mju_axisAngle2Quat(spin, axis / np.linalg.norm(axis), self.rng.uniform(-np.pi, np.pi) if physics == "space" else self.rng.uniform(-0.6, 0.6))
                    turned = np.zeros(4)
                    mujoco.mju_mulQuat(turned, spin, quat)
                    quat = turned
                self.data.qpos[adr:adr + 3] = np.array(pos) + shift
                self.data.qpos[adr + 3:adr + 7] = quat
            self.hud = {"task": "Replace the rover's battery"}
            self.set_state("BROKEN", "Ready")
            mujoco.mj_forward(self.model, self.data)

    def step(self, action: Action | None = None, n: int = 10):
        with self.lock:
            if action is not None:
                if action.arm_q is not None:
                    self.data.ctrl[self._arm_act] = action.arm_q
                if action.gripper is not None:
                    r = self.robot
                    self.data.ctrl[self._grip_act] = r.gripper_open + action.gripper * (r.gripper_closed - r.gripper_open)
        while n > 0:
            k = min(n, 10)
            with self.lock:
                for _ in range(k):
                    self.data.xfrc_applied[:] = 0.0
                    space_physics.apply_effects(self, self.rng)
                    mujoco.mj_step(self.model, self.data)
            n -= k
            if self.on_step:
                self.on_step()
            if self.realtime:
                now = time.monotonic()
                if self._wall is None or now - self._wall > 0.5:
                    self._wall = now
                self._wall += k * self.model.opt.timestep / max(self.speed, 1e-3)
                time.sleep(max(0.0, self._wall - now))

    def sleep_real(self, seconds: float):
        """With realtime on, wait this long in wall-clock time without stepping (e.g. between runs)."""
        if self.realtime:
            time.sleep(seconds)
            self._wall = None

    def jolt(self, speed: float = space_physics.JOLT_M_S):
        """Thruster kick: sends the battery and one other part drifting outwards at this speed, m/s."""
        from rover.guard import CENTER
        with self.lock:
            other = LOOSE[self.rng.integers(1, len(LOOSE))]
            for name in ("battery", other):
                out = self.data.body(name).xpos - CENTER
                d = out / np.linalg.norm(out) + 0.5 * self.rng.uniform(-1, 1, 3)
                v = speed * (1.0 if name == "battery" else self.jolt_other)
                self.jolt_dv[self.model.body(name).id] = v * d / np.linalg.norm(d)
            self.jolt_until = self.data.time + space_physics.JOLT_S

    # ---------- battery slot and mission display ----------
    def slot_error(self, believed: bool = False):
        """The battery's distance (m) and rotation (deg) from its seat in the rover.
        believed=True: as the robot sees it (cameras, in vision mode); False: the truth, for the
        slot's latch and for scoring."""
        pos, quat, _ = self.true_pose("battery") if believed else self.exact_pose("battery")
        fit = max(abs(quat[0]), abs(quat[3]))  # it fits either way round
        deg = np.degrees(2 * np.arccos(np.clip(fit, 0, 1)))
        return float(np.linalg.norm(pos - self.site_pos("slot_battery"))), float(deg)

    def believed_rot(self, obj: str) -> np.ndarray:
        """3x3 orientation of obj as the robot sees it."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.true_pose(obj)[1])
        return R.reshape(3, 3)

    def latch_battery(self) -> bool:
        """The slot's magnet holds the battery, but only if it is really in place."""
        dist, deg = self.slot_error()
        ok = dist < LATCH_M and deg < LATCH_DEG
        if ok:
            eq = self.model.equality("eq_battery").id
            q = self.data.body("battery").xquat
            self.model.eq_data[eq, 6:10] = (1, 0, 0, 0) if abs(q[0]) > abs(q[3]) else (0, 0, 0, 1)
            self.data.eq_active[eq] = 1
        return ok

    def dock(self, obj: str, tol: float = 0.03) -> bool:
        """The rover's dock (a magnet, like the battery's) holds a part where it was set down, if it is near its spot."""
        if obj == "battery":
            return self.latch_battery()
        if np.linalg.norm(self.exact_pose(obj)[0] - self.site_pos(SLOTS[obj])) > tol:
            return False
        with self.lock:
            eq = self.model.equality(f"eq_{obj}").id
            r, b = self.data.body("rover"), self.data.body(obj)
            R = r.xmat.reshape(3, 3)
            inv, rel = np.zeros(4), np.zeros(4)
            mujoco.mju_negQuat(inv, r.xquat)
            mujoco.mju_mulQuat(rel, inv, b.xquat)
            self.model.eq_data[eq, 0:3] = 0
            self.model.eq_data[eq, 3:6] = R.T @ (b.xpos - r.xpos)
            self.model.eq_data[eq, 6:10] = rel
            self.model.eq_data[eq, 10] = 1
            self.data.eq_active[eq] = 1
        return True

    def storm(self, speed: float = 0.007):
        """Every part starts tumbling slowly in a random direction (a debris field)."""
        with self.lock:
            for name in scene.PARTS:
                v = self.model.joint(f"{name}_free").dofadr[0]
                d = self.rng.normal(size=3)
                self.data.qvel[v:v + 3] = speed * d / np.linalg.norm(d)
                self.data.qvel[v + 3:v + 6] = self.rng.normal(0, 0.4, 3)
        self.set_state("BROKEN", "Debris storm: every part is drifting")

    def knock_out(self, obj: str) -> str:
        """Jeopardize the task: undo a fitted part. Space: its dock lets go and a bump sends it drifting.
        Earth/moon: it is pulled out and left lying beside its slot. Returns what happened, for the log."""
        name = "battery" if obj == "battery" else obj
        with self.lock:
            eq = self.model.equality(f"eq_{name}").id
            self.data.eq_active[eq] = 0
            j = self.model.body(obj).jntadr[0]
            a, v = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
            slot = self.site_pos(SLOTS[obj])
            out = slot[:2] - np.array([-0.32, 0.0])  # away from the robot's base
            out = out / max(1e-9, np.linalg.norm(out))
            if self.physics == "space":
                d = np.r_[0.3 * out, 1.0]  # mostly up, off the rover, and a little outwards
                d /= np.linalg.norm(d)
                self.data.qpos[a:a + 3] += [0, 0, 0.02]
                self.data.qvel[v:v + 3] = 0.012 * d
                self.data.qvel[v + 3:v + 6] = self.rng.normal(0, 0.3, 3)
                how = f"{obj.replace('_', ' ')} knocked out of its slot, drifting"
            else:
                side = np.array([-out[1], out[0]]) * (1 if self.rng.random() < 0.5 else -1)
                self.data.qpos[a:a + 2] = slot[:2] + 0.07 * side
                self.data.qpos[a + 2] += 0.01
                self.data.qvel[v:v + 6] = 0
                how = f"{obj.replace('_', ' ')} pulled out of its slot"
            mujoco.mj_forward(self.model, self.data)
        self.set_state("BROKEN", how.capitalize() + "!")
        return how

    def set_state(self, state: str | None = None, step: str | None = None):
        """Update the mission display and the rover's status light."""
        if step is not None:
            self.hud["step"] = step
        if state is not None:
            self.hud["state"] = state
            color = {"REPAIRED": "green", "REPAIRING": "amber"}.get(state, "red")
            self.model.geom("status_led").matid = self.model.material(color).id

    # ---------- reads ----------
    @property
    def g_vec(self) -> np.ndarray:
        return np.array(self.model.opt.gravity)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self._arm_qadr].copy()

    def tcp_pose(self):
        s = self.data.site("robot/tcp")
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, s.xmat)
        return s.xpos.copy(), q

    def site_pos(self, name: str) -> np.ndarray:
        return self.data.site(name).xpos.copy()

    def true_pose(self, obj: str):
        """Where the robot believes obj is: the simulator's exact pose, or the camera estimate
        when a tracker is set (perception="vision"). Same outputs either way."""
        if self.tracker is not None:
            return self.tracker.pose(obj)
        return self.exact_pose(obj)

    def exact_pose(self, obj: str):
        """Ground truth, for scoring and for the slot's own sensor; policies should use true_pose."""
        b = self.data.body(obj)
        v = self.model.joint(f"{obj}_free").dofadr[0]
        return b.xpos.copy(), b.xquat.copy(), self.data.qvel[v:v + 3].copy()

    def set_obj_pose(self, obj: str, pos, quat=(1, 0, 0, 0)):
        """Teleport a loose part (used by fake skills only)."""
        with self.lock:
            j = self.model.body(obj).jntadr[0]
            a, v = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
            self.data.qpos[a:a + 7] = [*pos, *quat]
            self.data.qvel[v:v + 6] = 0
            mujoco.mj_forward(self.model, self.data)

    def render(self, camera: str | int = -1, width: int = 640, height: int = 480) -> np.ndarray:
        with self.lock:
            r = self._renderer
            if r is None or self._rendered_model is not self.model or (r.width, r.height) != (width, height):
                if r is not None:
                    r.close()
                self._renderer, self._rendered_model = mujoco.Renderer(self.model, height, width), self.model
            name = "robot/wrist_cam" if camera == "wrist_cam" else camera
            cam = name if _has_camera(self.model, name) else -1
            self._renderer.update_scene(self.data, camera=cam)
            if camera == "overview_cam" and self.hud.get("tracks"):
                self._draw_spheres(self._renderer.scene)
            img = self._renderer.render()
            return hud.draw(img, self) if camera == "overview_cam" else img

    def _draw_spheres(self, sc):
        from rover.guard import CENTER, R_INNER, R_MIDDLE, R_OUTER
        for r, rgba in ((R_INNER, (0.2, 1, 0.5, 0.10)), (R_MIDDLE, (1, 0.75, 0.2, 0.07)), (R_OUTER, (1, 0.25, 0.2, 0.07))):
            if sc.ngeom < sc.maxgeom:
                g = sc.geoms[sc.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, r), CENTER, np.eye(3).ravel(), np.array(rgba, np.float32))
                g.category = mujoco.mjtCatBit.mjCAT_DECOR
                sc.ngeom += 1

    def depth(self, camera: str, width: int = 320, height: int = 240) -> np.ndarray:
        """HxW depth image: metres from the camera, measured straight out along its view."""
        with self.lock:
            if self._depth is None or self._depth[0] is not self.model or self._depth[1:3] != (width, height):
                if self._depth is not None:
                    self._depth[3].close()
                r = mujoco.Renderer(self.model, height, width)
                r.enable_depth_rendering()
                self._depth = (self.model, width, height, r)
            r = self._depth[3]
            r.update_scene(self.data, camera="robot/wrist_cam" if camera == "wrist_cam" else camera)
            return r.render().copy()

    def pixel_to_world(self, camera: str, u: float, v: float, depth: float, width: int = 320, height: int = 240) -> np.ndarray:
        """World (x, y, z) of pixel (u right, v down) at the given depth from sim.depth()."""
        f, pos, rot = self._camera(camera, height)
        return pos + rot @ np.array([(u + 0.5 - width / 2) * depth / f, -(v + 0.5 - height / 2) * depth / f, -depth])

    def world_to_pixel(self, camera: str, point, width: int = 320, height: int = 240):
        """Pixel (u, v) and depth where a world point appears."""
        f, pos, rot = self._camera(camera, height)
        x, y, z = rot.T @ (np.asarray(point, float) - pos)
        return width / 2 - 0.5 + f * x / -z, height / 2 - 0.5 - f * y / -z, -z

    def _camera(self, name: str, height: int):
        cam = self.data.camera("robot/wrist_cam" if name == "wrist_cam" else name)
        fovy = float(self.model.cam_fovy[cam.id])
        return height / 2 / np.tan(np.radians(fovy) / 2), cam.xpos.copy(), cam.xmat.reshape(3, 3).copy()


def _has_camera(m, c):
    if isinstance(c, int):
        return True
    try:
        m.camera(c)
        return True
    except KeyError:
        return False


# One shared Sim per process: the simjam-test service and the scene camera both use it.
SIM = Sim()


def _add_show_cams(spec):
    """Extra views for scene-cam (attribute "camera"): diagonal three-quarter views of the workbench."""
    for name, pos in (("diag_cam", (1.30, -1.20, 1.40)), ("diag_cam_left", (-1.05, -1.25, 1.35)),
                      ("close_cam", (0.75, -0.65, 1.05))):
        spec.worldbody.add_camera(name=name, pos=list(pos), mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                                  targetbody="cam_target", fovy=42 if name != "close_cam" else 50)


def _add_docks(spec):
    """An inactive weld per loose part (not the battery, which the scene already has), switched on by Sim.dock()."""
    for obj in SLOTS:
        if obj != "battery":
            spec.add_equality(name=f"eq_{obj}", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                              name1="rover", name2=obj, active=False)


def _add_planner_sensors(spec):
    """What the MPC policy reads from its rollouts: gripper pose, and where each part goes."""
    S, O = mujoco.mjtSensor, mujoco.mjtObj
    spec.add_sensor(name="mpc_tcp_pos", type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_SITE, objname="robot/tcp")
    spec.add_sensor(name="mpc_tcp_x", type=S.mjSENS_FRAMEXAXIS, objtype=O.mjOBJ_SITE, objname="robot/tcp")
    spec.add_sensor(name="mpc_tcp_z", type=S.mjSENS_FRAMEZAXIS, objtype=O.mjOBJ_SITE, objname="robot/tcp")
    for o in LOOSE:
        spec.add_sensor(name=f"mpc_{o}_pos", type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_BODY, objname=o)
