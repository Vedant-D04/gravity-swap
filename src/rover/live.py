"""Watch a run live in MuJoCo's interactive 3D viewer while it is being simulated.

The run happens in a background thread at real speed (or --speed times it). The viewer keeps its own
copy of the state and refreshes it from the simulation about 60 times a second, so you can orbit, pan
and zoom freely (and screen-record) without slowing the run or touching its physics.

    Left-drag: orbit    Right-drag: pan    Scroll: zoom    Double-click a body: track it
    Tab / Shift+Tab: hide or show the side panels    Space: pause the viewer (the run keeps going)

On macOS the viewer must be started with `mjpython` (it comes with the mujoco package) instead of `python`.
"""
from __future__ import annotations

import threading
import time

import mujoco
import numpy as np

from rover.sim.env import SIM

FPS = 60


def _copy_state(src: mujoco.MjData, dst: mujoco.MjData, m: mujoco.MjModel) -> None:
    dst.time = src.time
    dst.qpos[:] = src.qpos
    dst.qvel[:] = src.qvel
    dst.ctrl[:] = src.ctrl
    dst.eq_active[:] = src.eq_active
    dst.mocap_pos[:] = src.mocap_pos
    dst.mocap_quat[:] = src.mocap_quat
    mujoco.mj_forward(m, dst)


def _spheres(scn) -> None:
    """The guard's three spheres (inner / middle / outer), as on the overview camera."""
    from rover.guard import CENTER, R_INNER, R_MIDDLE, R_OUTER
    for r, rgba in ((R_INNER, (0.2, 1, 0.5, 0.08)), (R_MIDDLE, (1, 0.75, 0.2, 0.05)), (R_OUTER, (1, 0.25, 0.2, 0.05))):
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, r), CENTER,
                                np.eye(3).ravel(), np.array(rgba, np.float32))
            scn.ngeom += 1


def watch(job, title, log: list[str], speed: float = 1.0, spheres: bool = True, hold: bool = True):
    """Run job() in a thread and show SIM live until it ends (and, with hold, until the window is closed).

    SIM must already be reset with the robot the job uses, so the viewer can open on its model.
    title: a string, or a one-item list the job may change as it goes.
    log: lines the job appends as stages finish; the last few are shown in the viewer.
    Returns True if the job finished, False if the window was closed first."""
    import mujoco.viewer

    m = SIM.model
    d = mujoco.MjData(m)
    _copy_state(SIM.data, d, m)
    out: dict = {}

    def target():
        try:
            out["result"] = job()
        except BaseException as e:  # shown in the viewer and re-raised below
            out["error"] = e

    SIM.realtime, SIM.speed = True, speed
    th = threading.Thread(target=target, daemon=True)
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        with v.lock():
            v.cam.lookat[:] = (0.05, 0.0, 0.55)
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.3, 140.0, -20.0
        th.start()
        while v.is_running() and (th.is_alive() or hold):
            t0 = time.monotonic()
            if SIM.model is not m:
                break  # the job switched robots: the viewer can show only one model
            with SIM.lock:
                with v.lock():
                    _copy_state(SIM.data, d, m)
            hud = getattr(SIM, "hud", {})
            done = not th.is_alive()
            status = "FINISHED (close the window to exit)" if done else f"t = {SIM.time:5.1f} s"
            with v.lock():
                v.user_scn.ngeom = 0
                if spheres and SIM.physics == "space":
                    _spheres(v.user_scn)
            try:
                v.set_texts([
                    (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                     f"{title[0] if isinstance(title, list) else title}\n{status}", f"\n{hud.get('state', '')}  {hud.get('step', '')}"),
                    (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                     "\n".join(log[-9:]) or "running...", ""),
                ])
            except Exception:  # older mujoco without set_texts
                pass
            v.sync()
            time.sleep(max(0.0, 1 / FPS - (time.monotonic() - t0)))
    SIM.realtime, SIM.speed = False, 1.0
    if "error" in out:
        raise out["error"]
    return not th.is_alive()
