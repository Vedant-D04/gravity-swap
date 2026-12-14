# Results

All runs use exact simulator positions (`--perception truth`, the default). PASS/FAIL is always judged from
the simulator's ground truth. Reproduce everything below with `sh scripts/benchmark.sh` (MuJoCo 4.1.0,
Python 3.13, Linux; measured December 2026).

## Station workshop: arm repairs a rover in zero g

**Repair mission** (`mission.py`): replace the battery, put the sensor cube and antenna back, keep every
part within reach for the whole run, everything in place at the end. A thruster jolt sends parts drifting.

| Arm | Policy | Seeds | Missions passed |
| --- | --- | --- | --- |
| Franka Panda | scripted (closed-loop IK) | 1–30 | **30 / 30** |
| UR5e + Robotiq 2F-85 | scripted | 1–5 | 0 / 5 (antenna not placed, spare wheel drifts away) |
| UFactory xArm7 | scripted | 1–5 | 0 / 5 (antenna out of reach, spare wheel drifts away) |
| Panda / UR5e / xArm7 | MPC | 1 (Panda, xArm7), 1–4 (UR5e) | 0 / 6 (battery grasp missed or antenna not placed) |

**Battery swap only** (`demo.py`, space, with the jolt):

| Arm | scripted | MPC |
| --- | --- | --- |
| Panda | 10 / 10 | 1 / 2 (Earth: 2 / 2) |
| UR5e | 10 / 10 | not run |
| xArm7 | 6 / 10 | 0 / 2 (Earth: 2 / 2) |

**Rescue guard ablation**: with `--no-rescue` the same Panda battery swap fails on seeds 1–3 (0 / 3), because a
jolted part (the antenna or the sensor cube) drifts out of reach. With the guard on it is caught and parked back
in the work area (10 / 10).

**Camera-only mode** (`ROVER_PERCEPTION=vision`, `--perception vision`): the Panda battery swap, seed 1, fails
here (battery not seated, 17 cm off), and fails the same way on the code before this cleanup, so it is not a
regression. It runs about 30x slower than truth mode with software OpenGL. Treat it as experimental.

**Unit tests**: `python -m pytest -q` gives 27 passed, 2 expected failures (documented in
`tests/test_policies.py`), and 6 slow MPC tests skipped unless `RUN_SLOW=1`.

## Space Sweeper: free-flying vacuum drone

10 pieces of drifting debris in a 4 × 3 × 2.4 m module with a column, racks, a locker and a pipe run.
PASS = all 10 collected within 240 s and the drone never touches anything faster than 0.15 m/s.

| Policy | Zero g | Lunar gravity (1.62 m/s²) |
| --- | --- | --- |
| **planner** (A* + intercept + braking profile) | **30 / 30** | **30 / 30** |
| greedy (PD at nearest piece, no map) | 3 / 10 | 0 / 10 |
| naive (full thrust at nearest piece, no braking) | 0 / 10 | 0 / 10 |

Typical planner run (zero g, seed 1): all 10 collected in about 25 s of simulated time, 0 collisions,
about 10 m/s of delta-v. The naive policy burns 4–20 times as much delta-v and hits walls dozens of times,
because nothing but its own thrusters will ever stop it.
