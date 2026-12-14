# Gravity Swap: robots that work where nothing stays put

Two MuJoCo simulations of robots doing chores on a space station, where every loose part floats away
unless something stops it. Both run on a laptop, both judge every run PASS or FAIL from simulator
ground truth, and both can be watched live in MuJoCo's interactive 3D viewer.

| Station workshop | Space Sweeper |
| --- | --- |
| ![A Panda arm repairing a rover in zero g](docs/img/workshop_live.jpg) | ![A vacuum drone planning a path through the module](docs/img/sweeper_live.jpg) |
| A robot arm replaces a mini-rover's battery and refits its parts while a thruster jolt sends them drifting. A rescue guard interrupts the repair to catch anything about to float out of reach. | A free-flying vacuum drone clears drifting debris from a cluttered module: A* path planning, intercept prediction, and braking that respects momentum. |
| **Panda, full mission: 30 / 30 seeds pass** | **Planner: 30 / 30 in zero g, 30 / 30 on the Moon** |

## Quick start

Needs Python 3.10 or later on macOS or Linux (Windows: use WSL). macOS's built-in `python3` is too old:
`brew install python@3.12` first. `setup.sh` finds a new enough Python, makes `.venv` and installs everything.

```sh
git clone https://github.com/Vedant-D04/gravity-swap && cd gravity-swap
./setup.sh
source .venv/bin/activate
```

Watch them live (on macOS the viewer needs `mjpython`, which comes with the `mujoco` package; on Linux use `python`):

```sh
mjpython mission.py --live                        # the arm: Panda, full repair mission, zero g
mjpython mission.py --live --seeds 5              # five missions back to back in one window
mjpython sweeper.py --live                        # the vacuum drone, zero g
mjpython sweeper.py --live --world moon           # the same planner under lunar gravity
mjpython sweeper.py --live --policy naive         # what "just fly at it" does without friction
```

In the viewer: left-drag to orbit, right-drag to pan, scroll to zoom, double-click a body to follow it.
`--speed 2` plays at twice real time. The first run downloads the robot models from MuJoCo Menagerie
(about a minute).

Without a window, for numbers:

```sh
python mission.py --seeds 10                      # prints PASS/FAIL per stage, then a summary
python sweeper.py --seeds 30 --world moon
python -m pytest -q                               # about a minute
sh scripts/benchmark.sh                           # everything in docs/RESULTS.md
```

## 1. Station workshop: repair in zero g

A Franka Panda (or a UR5e with a Robotiq gripper, or a UFactory xArm7) is bolted to a workbench in a station
workshop with Earth in the window. Gravity can be set to Earth, Moon or space. In space the test is:

1. The arm reaches for the rover's new battery. As the gripper gets there, a **thruster jolt** kicks the
   station and sends the battery and another loose part drifting outwards.
2. The arm catches the battery and seats it (the slot's magnet only latches within 8 mm and 10°).
3. It puts the sensor cube and the antenna back in their docks.
4. Meanwhile a **rescue guard** watches three spheres around the work area. A part in the outer sphere, or
   predicted to leave it soon, preempts the repair: the arm parks what it holds, grabs the drifting part,
   releases it gently (re-grabbing if the release pushed it), and goes back to work.
5. PASS needs every part seated and nothing lost after at least 30 s of drifting.

```
MISSION  repair: scripted on panda, space, truth, seed 1
  [PASS] t= 18.9s  Replace the battery                  seated
  [PASS] t= 28.6s  Put the sensor cube back             seated
  [PASS] t= 63.5s  Put the antenna back                 seated
  [PASS] t= 67.1s  Keep every part within reach         nothing lost (2 rescues)
  [PASS] t= 67.1s  Everything still in place at the end 3/3 parts in place
MISSION PASS: 5/5 stages  (67.5 s simulated, 2 rescues)
```

Turn the guard off (`--no-rescue`) and the same run fails: the jolted part drifts out of reach.

**What's inside**

- **Policies** share one interface (`skill(sim, world, **args) -> SkillResult`), so arms and policies swap freely:
  `scripted` (closed-loop damped-least-squares IK at 50 Hz, leading a drifting part by its velocity),
  `mpc` (MPPI: every 40 ms it rolls out 48 candidate joint plans 0.32 s ahead in a copy of the MuJoCo model and
  executes the weighted best), `openloop` (a baseline that reaches for where the part *was*), and `fake`.
- **Robots are YAML files** (`src/rover/robots/`): adding an arm takes no code.
- **Brain loop** (`src/rover/brain/loop.py`): plan, run a skill, check the result, retry, and redo a finished
  step if something knocked its part back out (`--scenario sabotage`).
- **Perception** (`src/rover/perception/`): optional camera-only mode (`--perception vision` with
  `ROVER_PERCEPTION=vision`): RGB-D rendering from three cameras, instance masks, depth back-projection and a
  Kalman tracker that predicts where each part will be. Experimental, slower, and less reliable than ground truth.
- **Scenarios** (`--scenario`): `repair`, `overhaul` (all four parts, a jolt before each), `sabotage`
  (randomized layout, every fitted part knocked out again), `debris` (everything drifting at once).

## 2. Space Sweeper: path planning without friction

On Earth a robot that stops pushing stops moving. In zero g it keeps going until it hits something, so a
planner has to think about momentum, not just geometry. The sweeper is an 8 kg free-flying drone with
24 N of total thrust, reaction wheels for attitude, and a suction nozzle with a 40 cm, 70° cone.

How the `planner` policy works (`src/sweeper/`):

1. **Occupancy grid**: the module at 10 cm resolution, every obstacle grown by the drone's radius plus 12 cm.
2. **Target choice and intercept**: debris keeps drifting (and bouncing off walls), so for each piece it solves
   "how long to get there" against "where will it be by then", then runs A* on the three cheapest candidates
   and takes the shortest real path.
3. **Where to park**: candidate positions on shells around the piece, keeping only those where the nozzle,
   turned to face the piece, ends up within reach; pieces wedged on top of a rack get approached from above.
4. **A\*** (26-connected) plus line-of-sight shortcutting gives a few straight legs around the column, racks
   and pipe run.
5. **A braking-aware speed profile**: speed is capped at `sqrt(2 a d)` for the remaining path length `d` (and
   slowed for corners), because the only brake is reverse thrust. Near the piece it matches the piece's drift.
6. It replans every 0.6 s, and skips a piece it has chased for 20 s to come back to it later.

Under lunar gravity the same planner adds hover thrust, lets falling debris land (pieces at rest stay where
they are, on the deck, a rack or the pipe), and sweeps them up from 30 cm.

| Policy | Zero g | Moon |
| --- | --- | --- |
| **planner** | **30 / 30** | **30 / 30** |
| greedy: PD straight at the nearest piece, no map | 3 / 10 | 0 / 10 |
| naive: full thrust at the nearest piece, no braking | 0 / 10 | 0 / 10 |

PASS = all 10 pieces in the bin within 240 s, and no contact with the structure faster than 0.15 m/s.

## Results

[docs/RESULTS.md](docs/RESULTS.md) has every number, including what does not work yet: the UR5e and xArm7 fail
the full mission (they seat the battery but lose the antenna or spare wheel), and the MPC policy catches the
battery reliably on Earth but not yet after a jolt in zero g.

## Layout

| Where | What |
| --- | --- |
| [`mission.py`](mission.py), [`demo.py`](demo.py), [`reset.py`](reset.py) | Workshop: long missions with PASS/FAIL per stage, single runs and grids, the starting layout for a seed |
| [`sweeper.py`](sweeper.py) | Space Sweeper: runs, live viewer, video |
| [`src/rover/live.py`](src/rover/live.py) | Live viewer for the workshop (the run steps in a thread; the viewer mirrors it at 60 Hz) |
| [`src/rover/sim/`](src/rover/sim/) | Workshop scene, gravity switch, thruster jolt, docks and latches |
| [`src/rover/guard.py`](src/rover/guard.py) | The three-sphere rescue guard |
| [`src/rover/skills/`](src/rover/skills/) | Policies: `scripted` (catch.py), `mpc`, `openloop`, `fake` |
| [`src/rover/perception/`](src/rover/perception/), [`src/rover/memory/`](src/rover/memory/) | Camera tracking and the memory of where each part is |
| [`src/sweeper/`](src/sweeper/) | Sweeper scene, thrusters and suction, planner, policies |
| [`tests/`](tests/) | Every policy on every arm in Earth and space; the sweeper's planner and baselines |

## Credits and assets

Built by Vedant Desai, starting from a team project with Vaibhav and Julia (the workshop scene, rescue guard and
perception stack began there).

| File | Source | License |
| --- | --- | --- |
| Robot models (downloaded on first run) | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) | See each model's LICENSE |
| `assets/textures/earth_*` | three.js examples, from NASA imagery | MIT |
| Everything else | This repository | Apache-2.0, see [LICENSE](LICENSE) |
