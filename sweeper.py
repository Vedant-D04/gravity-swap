"""Space Sweeper: a free-flying vacuum drone cleans floating debris out of a station module.

    python sweeper.py                              # planner, zero g, seed 1: prints PASS/FAIL
    python sweeper.py --seeds 5                    # 5 different debris fields
    python sweeper.py --policy naive               # Earth intuition in zero g: overshoots and crashes
    python sweeper.py --world moon                 # lunar gravity: debris settles, the drone must hover
    mjpython sweeper.py --live                     # watch it live in MuJoCo's 3D viewer (python on Linux)
    python sweeper.py --video sweep.mp4            # save a video from the corner camera

In the live viewer, the cyan line is the planned path, the orange ball the next waypoint, and the
yellow ball where the target piece is predicted to be.
"""
import argparse
import json
import os
import sys
import time

if sys.platform == "linux" and "--live" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np  # noqa: E402

from sweeper.env import GRAVITY, Sweeper  # noqa: E402
from sweeper.policies import POLICIES  # noqa: E402
from sweeper.run import run  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--policy", default="planner", choices=POLICIES)
ap.add_argument("--world", default="space", choices=list(GRAVITY))
ap.add_argument("--debris", type=int, default=10, help="pieces of debris")
ap.add_argument("--drift", type=float, default=0.04, help="max starting drift speed of the debris, m/s")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--limit", type=float, default=240.0, help="time limit, simulated seconds")
ap.add_argument("--live", action="store_true", help="watch live in MuJoCo's interactive 3D viewer")
ap.add_argument("--speed", type=float, default=1.0, help="playback speed for --live (2 = twice real time)")
ap.add_argument("--video", help="save an mp4 from the corner camera")
ap.add_argument("--json", help="write the results here")
a = ap.parse_args()

sim = Sweeper()
viewer = None
writer = None
board: list[str] = []


def decorate(v):
    """Draw the plan into the viewer: path (cyan), next waypoint (orange), predicted target (yellow)."""
    import mujoco
    scn = v.user_scn
    scn.ngeom = 0
    pol = getattr(sim, "policy", None)
    pts = list(getattr(pol, "path", []) or [])
    if pts:
        pts[0] = sim.pos
    for p, q in zip(pts, pts[1:]):
        if scn.ngeom >= scn.maxgeom:
            break
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array([0.1, 0.9, 1, 0.55], np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008, np.asarray(p, float), np.asarray(q, float))
        scn.ngeom += 1
    marks = []
    if getattr(pol, "goal", None) is not None:
        marks.append((pol.goal, (1, 0.55, 0.1, 0.8), 0.03))
    tgt = getattr(pol, "target", None)
    if tgt and tgt in sim.remaining():
        marks.append((sim.debris_state(tgt)[0], (1, 0.95, 0.2, 0.35), 0.05))
    for p, rgba, r in marks:
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, r), np.asarray(p, float),
                                np.eye(3).ravel(), np.array(rgba, np.float32))
            scn.ngeom += 1


_last_sync = [0.0]


def tick(s):
    if viewer is not None:
        if not viewer.is_running():
            sys.exit("viewer closed")
        now = time.monotonic()
        if now - _last_sync[0] > 1 / 60:
            _last_sync[0] = now
            with viewer.lock():
                decorate(viewer)
            texts(viewer)
            viewer.sync()
    if writer is not None and int(round(s.time * 50)) % 2 == 0:
        renderer.update_scene(s.data, camera="overview")
        writer.append_data(renderer.render())


def texts(v, done=False):
    import mujoco
    m = sim.model
    left = f"SPACE SWEEPER   {a.policy} / {a.world} ({GRAVITY[a.world]:.2f} m/s^2) / seed {cur[0]}"
    left += f"\n{'FINISHED (close the window to exit)' if done else f't = {sim.time:5.1f} s'}"
    right = (f"\n{sim.status}" if m else "")
    stats = (f"collected {len(sim.collected)}/{len(sim.debris)}\ncollisions {len(sim.collisions)}\n"
             f"delta-v {sim.dv:.1f} m/s")
    try:
        v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right),
                     (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPRIGHT, stats, ""),
                     (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                      "\n".join(board[-6:]) or "running...", "")])
    except Exception:
        pass


cur = [a.seed]
results = []
for seed in range(a.seed, a.seed + a.seeds):
    cur[0] = seed
    if a.live and viewer is None:
        import mujoco
        import mujoco.viewer
        sim.reset(seed=seed, n_debris=a.debris, world=a.world, drift=a.drift)
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False, show_right_ui=False)
        with viewer.lock():
            viewer.cam.lookat[:] = (0.0, 0.1, 0.9)
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 5.4, 95.0, -26.0
        sim.realtime, sim.speed = True, a.speed
    if a.video and writer is None:
        import imageio
        import mujoco
        sim.reset(seed=seed, n_debris=a.debris, world=a.world, drift=a.drift)
        renderer = mujoco.Renderer(sim.model, 720, 1280)
        writer = imageio.get_writer(a.video, fps=25, quality=8)
    r = run(sim, a.policy, seed, a.debris, a.world, a.drift, a.limit, on_tick=tick)
    m = r["metrics"]
    print(f"{r['summary']}   (delta-v {m['delta_v_m_s']} m/s, flew {m['path_m']} m, wall {m['wall_s']} s)", flush=True)
    board.append(r["summary"])
    results.append(r)
    if viewer is not None:
        end = time.monotonic() + (2.0 if seed < a.seed + a.seeds - 1 else 0)
        while viewer.is_running() and time.monotonic() < end:
            texts(viewer, done=True)
            viewer.sync()
            time.sleep(1 / 30)

ok = sum(r["passed"] for r in results)
if len(results) > 1:
    print(f"OVERALL {ok}/{len(results)} sweeps passed")
if writer:
    writer.close()
if a.json:
    with open(a.json, "w") as f:
        json.dump(results, f, indent=1)
if viewer is not None:
    print("Done. Close the viewer window to exit.")
    while viewer.is_running():
        texts(viewer, done=True)
        viewer.sync()
        time.sleep(1 / 30)
sys.exit(0 if ok == len(results) else 1)
