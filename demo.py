"""One repair run (or a grid of them), with PASS/FAIL.

    python demo.py                                     # panda, scripted, space, with a jolt
    python demo.py --robot ur5e --physics earth
    python demo.py --robots panda,ur5e --physics earth,space --policy scripted   # the grid
    python demo.py --seeds 3 --video run.mp4            # several seeds, saved as a video
    python demo.py --jolt 0.3                          # a kick too hard to catch: FAIL
    python demo.py --list
"""
import argparse
import os
import sys

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from rover import robots, skills  # noqa: E402
from rover.runner import run_episode, run_grid  # noqa: E402
from rover.sim.env import SIM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--robot", "--robots", dest="robots", default="panda")
ap.add_argument("--physics", default="space", help="earth, moon, space, or a comma list")
ap.add_argument("--policy", default="scripted", choices=skills.POLICIES)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--seeds", type=int, default=1, help="how many seeds to run, starting at --seed")
ap.add_argument("--jolt", type=float, default=0.015, help="kick strength in m/s, space only; 0 for none")
ap.add_argument("--parts", default="battery", help="comma list: battery,antenna,sensor_cube,spare_wheel")
ap.add_argument("--video", help="save an mp4 here")
ap.add_argument("--perception", default="truth", choices=["truth", "vision"], help="vision: estimate positions from the cameras")
ap.add_argument("--no-rescue", action="store_true", help="let drifting objects go, to compare")
ap.add_argument("--no-memory", action="store_true")
ap.add_argument("--list", action="store_true")
a = ap.parse_args()

if a.list:
    print("robots:  ", ", ".join(robots.available()))
    print("policies:", ", ".join(skills.POLICIES))
    print("physics:  earth, moon, space")
    sys.exit(0)

rs, ps = a.robots.split(","), a.physics.split(",")
common = dict(policy=a.policy, jolt=a.jolt, memory=not a.no_memory, rescue=not a.no_rescue, parts=a.parts.split(","), perception=a.perception)
writer = None
if a.video:
    import imageio
    writer = imageio.get_writer(a.video, fps=25, quality=8)
    ticks = 0

    def frame():
        global ticks
        ticks += 1
        if ticks % 2 == 0:
            writer.append_data(SIM.render("overview_cam", 1280, 720))
    SIM.on_step = frame
all_ok = True
seeds = range(a.seed, a.seed + a.seeds)
if len(rs) * len(ps) == 1:
    for seed in seeds:
        r = run_episode(robot=rs[0], physics=ps[0], seed=seed, **common)
        all_ok &= r["passed"]
        print(f"{r['summary']}  (seed {seed})")
        print(r["metrics"])
else:
    for seed in seeds:
        g = run_grid(rs, ps, seed=seed, **common)
        all_ok &= g["passed"]
        print(f"seed {seed}  " + " ".join(f"{p:>8}" for p in ps))
        for rb in rs:
            cells = [next(x for x in g["metrics"]["rows"] if x["robot"] == rb and x["physics"] == p) for p in ps]
            print(f"{rb:7} " + " ".join(f"{('PASS' if c['passed'] else 'FAIL') + ' ' + str(c['seated']) + '/' + str(c['total']):>8}" for c in cells))
    print("OVERALL", "PASS" if all_ok else "FAIL")
if writer:
    writer.close()
sys.exit(0 if all_ok else 1)
