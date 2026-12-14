"""Reset the environment to the start of the mission and show what the robot is facing.

    python reset.py                          # panda, space, seed 1
    python reset.py --physics earth --robot panda
    python reset.py --seed 4 --randomize     # the layout seed 4 gets with mission.py --randomize
    python reset.py --image start.png        # also save a picture of the scene

Every run of mission.py / demo.py starts with exactly this reset, so the same seed always gives the same start.
"""
import argparse
import os
import sys

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np  # noqa: E402

from rover import robots  # noqa: E402
from rover.sim.env import SIM, SLOTS  # noqa: E402
from rover.sim.scene import PARTS  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--robot", default="panda", choices=robots.available())
ap.add_argument("--physics", default="space", choices=["earth", "moon", "space"])
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--randomize", action="store_true")
ap.add_argument("--image", help="save a picture of the reset scene here")
a = ap.parse_args()

SIM.reset(seed=a.seed, physics=a.physics, robot=a.robot, randomize=a.randomize)
print(f"RESET  {a.robot}, {a.physics}, seed {a.seed}" + (", randomized" if a.randomize else ""))
print(f"  state: {SIM.hud.get('state', '')} {SIM.hud.get('step', '')}".rstrip())
print(f"  arm at home, gripper open; tool at {np.round(SIM.tcp_pose()[0], 3).tolist()}")
for p in PARTS:
    pos, _, vel = SIM.exact_pose(p)
    d = np.linalg.norm(pos - SIM.site_pos(SLOTS[p]))
    print(f"  {p:12} at {np.round(pos, 3).tolist()}  {100 * d:4.1f} cm from its slot, moving {100 * np.linalg.norm(vel):.1f} cm/s")
if a.image:
    import imageio
    imageio.imwrite(a.image, SIM.render("overview_cam", 1280, 720))
    print(f"  picture -> {a.image}")
