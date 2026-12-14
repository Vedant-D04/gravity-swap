"""The sweeper's world: a station module (4 m x 3 m x 2.4 m) with racks, a column and a pipe run,
a window onto Earth, a free-flying vacuum drone, and loose debris (bolts, washers, foil, clips).

Layout (m): +X along the module, +Y across it, +Z up. The floor is at z = 0.
Collision groups: walls/obstacles collide with everything; the drone never touches debris (the
nozzle sucks debris in, it doesn't bat it away), so contacts drone<->debris are switched off.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rover.paths import ASSETS
from rover.sim.fetch_assets import ensure_scene

ROOM_LO = np.array([-2.0, -1.5, 0.0])
ROOM_HI = np.array([2.0, 1.5, 2.4])
WALL = 0.08

# Obstacles: axis-aligned boxes (centre, half-size). The planner sees exactly these.
OBSTACLES = [  # racks sit flush in corners, so no piece can hide in a gap the drone can't fit into
    ((0.0, 0.0, 1.2), (0.22, 0.22, 1.2)),          # central column, floor to ceiling
    ((-1.55, 1.15, 0.65), (0.45, 0.35, 0.65)),     # equipment rack
    ((1.55, -1.12, 2.08), (0.45, 0.38, 0.32)),     # stowage locker on the ceiling
    ((-0.9, -0.75, 1.35), (1.1, 0.05, 0.05)),      # pipe run across the module
    ((1.65, 1.15, 0.35), (0.35, 0.35, 0.35)),      # cargo bag
]

DRONE_R = 0.17          # collision radius of the drone
DRONE_MASS = 8.0        # kg
NOZZLE = np.array([0.20, 0.0, 0.0])  # nozzle mouth, in the drone's frame

DEBRIS_KINDS = [  # name, geom xml (body frame), mass kg
    ("bolt", '<geom type="capsule" size="0.014 0.05" material="metal"', 0.06),
    ("washer", '<geom type="cylinder" size="0.04 0.006" material="metal"', 0.03),
    ("foil", '<geom type="box" size="0.06 0.045 0.003" material="foil"', 0.02),
    ("clip", '<geom type="box" size="0.02 0.05 0.014" material="orange"', 0.03),
    ("nut", '<geom type="cylinder" size="0.026 0.016" material="brass"', 0.05),
    ("cap", '<geom type="sphere" size="0.032" material="red"', 0.03),
]


@dataclass
class Layout:
    xml: str
    debris: list[str]


def _xyaxes(pos, target):
    """MuJoCo camera xyaxes for a camera at pos looking at target, with the horizon level."""
    f = np.subtract(target, pos, dtype=float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return " ".join(f"{v:.4f}" for v in (*x, *y))


def _box(pos, size, mat, extra=""):
    return (f'<geom type="box" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" '
            f'size="{size[0]:.3f} {size[1]:.3f} {size[2]:.3f}" material="{mat}" {extra}/>\n')


def build(n_debris: int, rng: np.random.Generator, gravity: float) -> Layout:
    ensure_scene()  # makes the hull/deck/earth textures shared with the workshop scene
    lo, hi, t = ROOM_LO, ROOM_HI, WALL
    cx, cy, cz = (lo + hi) / 2
    sx, sy, sz = (hi - lo) / 2
    W = 'contype="3" conaffinity="3"'
    w = ""
    # shell: floor, ceiling, end walls, and the -Y wall; the +Y wall has a window onto Earth
    w += _box((cx, cy, lo[2] - t), (sx + t, sy + t, t), "deck", W)
    # the ceiling and the -Y wall are in geom group 3, which viewers hide by default: a cutaway, so you
    # can look in from outside. They still collide.
    CUT = W + ' group="3" rgba="0.8 0.8 0.8 0.15"'
    w += _box((cx, cy, hi[2] + t), (sx + t, sy + t, t), "hull", CUT)
    w += _box((lo[0] - t, cy, cz), (t, sy + t, sz + t), "hull", W)
    w += _box((hi[0] + t, cy, cz), (t, sy + t, sz + t), "hull", W)
    w += _box((cx, lo[1] - t, cz), (sx + t, t, sz + t), "hull", CUT)
    win_lo, win_hi = (-1.1, 0.7), (1.1, 1.9)   # window: x range, z range
    yw = hi[1] + t
    w += _box((cx, yw, win_lo[1] / 2), (sx + t, t, win_lo[1] / 2), "hull", W)
    w += _box((cx, yw, (win_hi[1] + hi[2]) / 2 + t / 2), (sx + t, t, (hi[2] - win_hi[1]) / 2 + t / 2), "hull", W)
    w += _box(((lo[0] + win_lo[0]) / 2, yw, cz), ((win_lo[0] - lo[0]) / 2, t, sz), "hull", W)
    w += _box(((hi[0] + win_hi[0]) / 2, yw, cz), ((hi[0] - win_hi[0]) / 2, t, sz), "hull", W)
    w += _box((0, yw, (win_lo[1] + win_hi[1]) / 2), ((win_hi[0] - win_lo[0]) / 2, 0.01, (win_hi[1] - win_lo[1]) / 2), "glass", W)
    for z in (win_lo[1], win_hi[1]):  # glowing window frame
        w += _box((0, hi[1] - 0.005, z), ((win_hi[0] - win_lo[0]) / 2 + 0.02, 0.01, 0.012), "cyan", 'contype="0" conaffinity="0"')
    # floor light strips
    for y in (lo[1] + 0.02, hi[1] - 0.02):
        w += _box((cx, y, 0.01), (sx - 0.1, 0.008, 0.008), "cyan", 'contype="0" conaffinity="0"')
    for i, (c, s) in enumerate(OBSTACLES):
        w += _box(c, s, "rack" if i else "column", W)
    w += '<geom type="mesh" mesh="earth" material="earth" pos="3 16 -2" euler="-28 0 40" contype="0" conaffinity="0"/>\n'

    # the drone: a cube with a nozzle on +X, status ring, and an invisible collision sphere
    z0 = 1.2 if gravity == 0 else 0.6
    drone = (
        f'<body name="drone" pos="-1.4 -0.2 {z0}">\n<freejoint name="drone_free"/>\n'
        f'<geom name="drone_hull" type="sphere" size="{DRONE_R}" mass="{DRONE_MASS}" rgba="0 0 0 0" contype="2" conaffinity="2"/>\n'
        '<geom type="box" size="0.13 0.13 0.13" material="drone" contype="0" conaffinity="0" mass="0"/>\n'
        '<geom type="cylinder" pos="0.16 0 0" euler="0 90 0" size="0.06 0.04" material="dark" contype="0" conaffinity="0" mass="0"/>\n'
        '<geom type="cylinder" pos="0.201 0 0" euler="0 90 0" size="0.045 0.002" material="mouth" contype="0" conaffinity="0" mass="0"/>\n'
        '<geom name="drone_led" type="box" pos="0 0 0.131" size="0.08 0.08 0.003" material="cyan" contype="0" conaffinity="0" mass="0"/>\n'
        '<geom type="box" pos="-0.131 0 0" size="0.003 0.06 0.06" material="dark" contype="0" conaffinity="0" mass="0"/>\n'
        f'<site name="nozzle" pos="{NOZZLE[0]} {NOZZLE[1]} {NOZZLE[2]}" size="0.01" rgba="0 0 0 0"/>\n'
        '<camera name="drone_cam" pos="-0.9 0 0.45" xyaxes="0 -1 0 0.45 0 0.9" mode="track"/>\n'
        '</body>\n')

    names, debris = [], ""
    for i in range(n_debris):
        kind, geom, mass = DEBRIS_KINDS[i % len(DEBRIS_KINDS)]
        name = f"{kind}_{i}"
        names.append(name)
        debris += (f'<body name="{name}" pos="0 0 {-5 - i}"><freejoint name="{name}_free"/>'
                   f'{geom} mass="{mass}" contype="1" conaffinity="1" condim="4" friction="0.6 0.02 0.001"/></body>\n')

    xml = f"""<mujoco model="sweeper">
<compiler angle="degree" assetdir="{ASSETS}" texturedir="{ASSETS}"/>
<option timestep="0.004" integrator="implicitfast" gravity="0 0 {-gravity}"/>
<visual><global offwidth="1280" offheight="720" azimuth="120" elevation="-25"/><quality shadowsize="4096" offsamples="8"/>
<headlight ambient=".35 .35 .37" diffuse=".3 .3 .3" specular=".1 .1 .1"/><map znear="0.01" zfar="60"/></visual>
<asset>
<texture name="stars" type="skybox" builtin="flat" rgb1="0.004 0.006 0.016" rgb2="0.004 0.006 0.016" mark="random" markrgb="0.95 0.97 1" random="0.0015" width="1024" height="1024"/>
<texture name="earth" type="2d" file="textures/earth.png"/><material name="earth" texture="earth" emission="1.7" specular="0" rgba="0.42 0.42 0.42 1"/>
<mesh name="earth" file="earth.obj" inertia="shell"/>
<texture name="hull" type="2d" file="textures/hull.png"/><material name="hull" texture="hull" texrepeat="1.5 1.5" texuniform="true" specular="0.1"/>
<texture name="deck" type="2d" file="textures/deck.png"/><material name="deck" texture="deck" texrepeat="1.5 1.5" texuniform="true" specular="0.3" reflectance="0.08"/>
<material name="glass" rgba="0.55 0.78 1 0.05" specular="1"/>
<material name="column" rgba="0.62 0.65 0.70 1" specular="0.5"/>
<material name="rack" rgba="0.36 0.40 0.46 1" specular="0.3"/>
<material name="drone" rgba="0.93 0.94 0.96 1" specular="0.6" shininess="0.6"/>
<material name="dark" rgba="0.12 0.13 0.15 1"/>
<material name="mouth" rgba="1 0.45 0.1 1" emission="0.8"/>
<material name="cyan" rgba="0.15 0.85 1 1" emission="0.9"/>
<material name="metal" rgba="0.72 0.74 0.78 1" specular="0.9" shininess="0.8"/>
<material name="brass" rgba="0.85 0.68 0.30 1" specular="0.8"/>
<material name="foil" rgba="0.95 0.80 0.35 1" specular="1" shininess="1"/>
<material name="orange" rgba="1 0.5 0.15 1"/>
<material name="red" rgba="0.95 0.2 0.2 1"/>
</asset>
<worldbody>
<light pos="-1 0 2.3" dir="0.1 0 -1" diffuse=".55 .55 .55" castshadow="true" cutoff="80"/>
<light pos="1.2 0 2.3" dir="-0.1 0 -1" diffuse=".45 .45 .45" castshadow="false" cutoff="80"/>
<camera name="overview" pos="0.4 -4.6 3.1" xyaxes="{_xyaxes((0.4, -4.6, 3.1), (0.0, 0.2, 0.9))}"/>
{w}{drone}{debris}</worldbody>
</mujoco>"""
    return Layout(xml, names)
