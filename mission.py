"""The long-horizon mission, judged stage by stage.

    python mission.py                                   # panda, scripted, space
    python mission.py --physics earth
    python mission.py --policy mpc --perception vision  # plan with MPC, see only through the cameras
    python mission.py --seeds 5 --randomize             # 5 different starting layouts
    python mission.py --video mission.mp4
    python mission.py --jeopardize                      # knock each part out again after it is fitted: must redo it
    mjpython mission.py --live                          # watch it live in MuJoCo's 3D viewer (python on Linux)
    mjpython mission.py --view                          # run it first, then replay it in the 3D viewer

Stages (space): replace the battery -> put the sensor cube back -> put the antenna back -> keep every part within
reach the whole time (a thruster jolt sends parts drifting; the guard rescues any about to escape).
Each stage prints PASS or FAIL the moment it finishes, judged from the simulator's truth, never from the robot's
own cameras. Exit code 0 only if every stage of every seed passed.
"""
import argparse
import json
import os
import sys

if sys.platform == "linux" and "--live" not in sys.argv and "--view" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")  # off-screen rendering for --video on a machine with no screen
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from rover import robots, skills  # noqa: E402
from rover.runner import MISSION_PARTS, SCENARIOS, run_mission  # noqa: E402
from rover.sim.env import LOOSE, SIM  # noqa: E402
from rover.sim.space_physics import JOLT_M_S  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scenario", default="repair", choices=list(SCENARIOS),
                help="; ".join(f"{k}: {v['about']}" for k, v in SCENARIOS.items()))
ap.add_argument("--list", action="store_true", help="list the scenarios and exit")
ap.add_argument("--robot", "--robots", dest="robot", default="panda", help=f"one arm or a comma list: {', '.join(robots.available())}")
ap.add_argument("--policy", default="scripted", choices=skills.POLICIES)
ap.add_argument("--physics", default="space", choices=["earth", "moon", "space"])
ap.add_argument("--perception", default="truth", choices=["truth", "vision"],
                help="truth (default): the arm reads exact part positions. vision: it steers from the cameras only (experimental)")
ap.add_argument("--parts", help=f"comma list, in order (default: {', '.join(MISSION_PARTS['space'])} in space)")
ap.add_argument("--jolt", type=float, default=None, help=f"thruster kick, m/s (space only; default {JOLT_M_S})")
ap.add_argument("--jolt-other", type=float, default=None,
                help="the other kicked part (antenna, cube or wheel) flies this many times faster than the battery (default 1.25)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--randomize", action="store_true", default=None, help="move and turn every part a little, per seed")
ap.add_argument("--no-rescue", action="store_true")
ap.add_argument("--jeopardize", type=float, nargs="?", const=1.0, default=None,
                help="chance (0-1, default 1 if given) that each part is knocked out again right after it is fitted")
ap.add_argument("--video", help="save an mp4 of the whole mission here")
ap.add_argument("--live", action="store_true", help="watch the mission live in MuJoCo's interactive 3D viewer as it runs")
ap.add_argument("--view", action="store_true", help="afterwards, replay the mission in MuJoCo's 3D viewer")
ap.add_argument("--speed", type=float, default=1.0, help="playback speed for --live and --view (2 = twice real time)")
ap.add_argument("--json", help="write every stage result here")
a = ap.parse_args()
if a.list:
    for k, v in SCENARIOS.items():
        print(f"{k:10} {v['about']}")
    sys.exit(0)

parts = a.parts.split(",") if a.parts else (SCENARIOS[a.scenario].get("parts") or MISSION_PARTS[a.physics])
if set(parts) - set(LOOSE):
    ap.error(f"parts must be among {LOOSE}")

writer = None
if a.video:
    import imageio
    writer = imageio.get_writer(a.video, fps=25, quality=8)
    ticks = [0]

    def frame():
        ticks[0] += 1
        if ticks[0] % 2 == 0:
            writer.append_data(SIM.render("overview_cam", 1280, 720))
    SIM.on_step = frame

track = []  # (seed, sim time, qpos, which welds are on, mission display) every 20 ms, for --view
if a.view:
    prev = SIM.on_step

    def record():
        if prev:
            prev()
        track.append((cur["seed"], SIM.time, SIM.data.qpos.copy(), SIM.data.eq_active.copy(), dict(SIM.hud)))
    SIM.on_step = record


log = []  # (seed, sim time, line) for the 3D replay's overlay
live_lines = []  # lines shown in the live viewer


def show(stage):
    if "event" in stage:
        line = f"[ !! ] t={stage['t']:5.1f}s  {stage['event']}"
    else:
        line = f"[{'PASS' if stage['passed'] else 'FAIL'}] t={stage['t']:5.1f}s  {stage['stage']:36} {stage['reason']}"
    print("  " + line, flush=True)
    log.append((cur["seed"], SIM.time, line))
    live_lines.append(line)


cur = {"seed": a.seed}


arms = a.robot.split(",")
if (a.view or a.live) and len(arms) > 1:
    ap.error("--live and --view show one robot at a time")
if set(arms) - set(robots.available()):
    ap.error(f"robots must be among {robots.available()}")
results = []
scoreboard = []  # one line per finished mission, shown in the live viewer


def run_all():
    for robot, seed in [(r, sd) for r in arms for sd in range(a.seed, a.seed + a.seeds)]:
        cur["seed"] = seed
        print(f"\nMISSION  {a.scenario}: {a.policy} on {robot}, {a.physics}, {a.perception}, seed {seed}" + (", randomized" if a.randomize or SCENARIOS[a.scenario].get("randomize") else ""))
        title[0] = f"{a.scenario.upper()}   {robot} / {a.policy} / {a.physics} / seed {seed}" + \
            (f"   (run {seed - a.seed + 1} of {a.seeds})" if a.seeds > 1 else "")
        live_lines.clear()
        live_lines.extend(scoreboard)
        r = run_mission(on_stage=show, scenario=a.scenario, robot=robot, policy=a.policy, physics=a.physics,
                        perception=a.perception, parts=parts, jolt=a.jolt if a.physics == "space" else 0.0, seed=seed,
                        randomize=a.randomize, rescue=not a.no_rescue, jeopardize=a.jeopardize, jolt_other=a.jolt_other)
        st = r["metrics"]["stages"]
        k = sum(s["passed"] for s in st)
        ok = r["passed"] and k == len(st)
        line = f"MISSION {'PASS' if ok else 'FAIL'}: {k}/{len(st)} stages"
        log.append((seed, SIM.time, line))
        live_lines.append(line)
        scoreboard.append(f"seed {seed}: {line}")
        print(f"{line}  ({r['metrics']['sim_time_s']} s simulated, {r['metrics']['rescues']} rescues)")
        results.append({"robot": robot, "seed": seed, "passed": ok, "stages": st, "metrics": r["metrics"]})
        if a.live and seed < a.seed + a.seeds - 1:
            SIM.sleep_real(2.0)  # a pause between runs, so the result can be read


title = [""]
if a.live:
    from rover import live
    SIM.reset(seed=a.seed, physics=a.physics, robot=arms[0])  # so the viewer opens on this robot's model
    if live.watch(run_all, title, live_lines, speed=a.speed) is False:
        print("viewer closed before the run finished")
        sys.exit(1)
else:
    run_all()
all_ok = bool(results) and all(x["passed"] for x in results)

if len(results) > 1:
    print(f"\nRESULTS  {a.scenario}, {a.policy}, {a.physics}, {a.perception}")
    for r_ in arms:
        mine = [x for x in results if x["robot"] == r_]
        stages = sum(sum(s_["passed"] for s_ in x["stages"]) for x in mine)
        total = sum(len(x["stages"]) for x in mine)
        print(f"  {r_:6} {sum(x['passed'] for x in mine)}/{len(mine)} missions passed   {stages}/{total} stages")
    print(f"OVERALL {sum(x['passed'] for x in results)}/{len(results)} missions passed")
if writer:
    writer.close()
if a.json:
    with open(a.json, "w") as f:
        json.dump(results, f, indent=1, default=str)
if a.view and track:
    import time

    import mujoco
    import mujoco.viewer

    SIM.on_step = None
    m = SIM.model
    d = mujoco.MjData(m)
    print("\n3D replay: drag to orbit, right-drag to pan, scroll to zoom. Close the window to quit; it loops.")
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            t0, w0 = track[0][1], time.monotonic()
            for seed, t, qpos, eq, hud in track:
                if not v.is_running():
                    break
                d.qpos[:], d.eq_active[:] = qpos, eq
                mujoco.mj_forward(m, d)
                lines = [ln for s_, tt, ln in log if s_ == seed and tt <= t + 1e-6]
                try:
                    v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  f"seed {seed}   t={t:.1f}s", f"{hud.get('state', '')}  {hud.get('step', '')}"),
                                 (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                  "mission", "\n".join(lines[-8:]) or "running")])
                except Exception:
                    pass
                v.sync()
                lag = (t - t0) / a.speed - (time.monotonic() - w0)
                if lag > 0:
                    time.sleep(lag)
                elif lag < -0.5:  # too slow to keep up: skip ahead rather than fall behind
                    continue
            time.sleep(2)  # hold the last frame, then play it again
sys.exit(0 if all_ok else 1)
