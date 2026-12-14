"""One episode, and the robots x physics grid. Used by demo.py and mission.py."""
from __future__ import annotations

import time

import numpy as np

from rover import skills as skill_registry
from rover.brain.loop import run_command
from rover.guard import Guard
from rover.memory import Memory
from rover.sim.env import LOOSE, SIM, SLOTS
from rover.sim.space_physics import JOLT_M_S, JOLT_OTHER

DEFAULTS = {
    "robot": "panda",
    "policy": "scripted",
    "physics": "space",
    "jolt": JOLT_M_S,  # m/s, space only; 0 or false for none
    "jolt_other": JOLT_OTHER,  # the other kicked part moves this many times faster than the battery
    "parts": ["battery"],  # any of battery, antenna, sensor_cube, spare_wheel
    "seed": 1,
    "memory": True,
    "rescue": True,
    "perception": "truth",  # truth: the simulator's exact poses; vision: estimated from top_cam + side_cam  # space only: rescue objects about to drift out of reach
    "command": "Replace the rover's battery",
    "randomize": False,  # move and turn every part a little, differently for each seed
    "jeopardize": 0.0,  # chance each part, once fitted, is knocked out again (the brain must notice and redo it)
    "jolt_each": False,  # kick the station before every part, not just the first
    "storm": False,  # space only: every part starts drifting
}

# the long-horizon mission: fix the rover, then put the loose parts back, keeping everything in reach throughout
MISSION_PARTS = {"space": ["battery", "sensor_cube", "antenna"], "earth": ["battery", "sensor_cube", "spare_wheel"],
                 "moon": ["battery", "sensor_cube", "spare_wheel"]}
# long-horizon missions: each is a preset of the options below (any option given explicitly wins)
SCENARIOS = {
    "repair": {"about": "Replace the battery, then put the sensor cube and antenna back. One thruster jolt.",
               "parts": None},
    "overhaul": {"about": "Full overhaul: all four parts, wheel first, battery last. A thruster jolt before every part.",
                 "parts": ["spare_wheel", "antenna", "sensor_cube", "battery"], "jolt_each": True},
    "sabotage": {"about": "Repair, but every fitted part is knocked out again. Memory must notice and redo it.",
                 "parts": None, "jeopardize": 1.0, "randomize": True},
    "debris": {"about": "Debris storm: every part starts drifting. Corral them all and dock them before any escapes.",
               "parts": ["battery", "sensor_cube", "antenna", "spare_wheel"], "storm": True, "jolt": 0.0},
}

STAGE_NAMES = {"battery": "Replace the battery", "sensor_cube": "Put the sensor cube back",
               "antenna": "Put the antenna back", "spare_wheel": "Put the spare wheel back"}

WATCH_S = 30.0  # a space run lasts at least this long, so drifting objects have time to escape


def run_episode(on_stage=None, **overrides) -> dict:
    """on_stage(stage): called as each stage of the task finishes, with its PASS/FAIL judged from the simulator's truth."""
    c = {**DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
    t0 = time.monotonic()
    parts = list(c["parts"])
    if not parts or set(parts) - set(LOOSE):
        raise ValueError(f"parts must be one or more of {LOOSE}")
    jolt = JOLT_M_S if c["jolt"] is True else float(c["jolt"])
    if not 0 <= jolt <= 2:
        raise ValueError("jolt must be between 0 and 2 m/s")
    SIM.reset(seed=int(c["seed"]), physics=c["physics"], robot=c["robot"], randomize=bool(c["randomize"]))
    SIM.jolt_other = float(c["jolt_other"])
    SIM.hud["task"] = c["command"]
    if c["perception"] == "vision":
        from rover.perception.vision import VisionTracker
        SIM.tracker = VisionTracker(SIM, seed=int(c["seed"]))
    elif c["perception"] != "truth":
        raise ValueError("perception must be truth or vision")
    SIM.step(None, n=200)
    if c["storm"] and c["physics"] == "space":
        SIM.storm()
    guard = SIM.guard = Guard(SIM, bool(c["rescue"])) if c["physics"] == "space" else None
    began = SIM.time
    stages, events = [], []

    def finished(step, ok, reason):
        obj = step["args"].get("obj")
        if obj is None:
            return
        if ok is None:  # not a stage: the task was jeopardized
            ev = {"event": reason, "obj": obj, "t": round(SIM.time - began, 1)}
            events.append(ev)
            if on_stage:
                on_stage(ev)
            return
        passed = _truly_seated(obj)
        name = STAGE_NAMES.get(obj, obj) + (" (again)" if step.get("redo") else "")
        stage = {"stage": name, "obj": obj, "passed": passed, "t": round(SIM.time - began, 1),
                 "reason": "seated" if passed else (reason if reason != "done" else "not_seated")}
        if guard:
            stage["lost_so_far"] = sorted(guard.lost)
            stage["rescues_so_far"] = guard.rescues
        stages.append(stage)
        if on_stage:
            on_stage(stage)
    out = run_command(c["command"], SIM, skill_registry.get(c["policy"]), Memory(bool(c["memory"])), parts, jolt, on_step=finished,
                      jeopardize=float(c["jeopardize"]), jolt_each=bool(c["jolt_each"]))
    # the referee: seated or not is judged from the simulator's truth, never from the robot's cameras
    out["seated"] = [o for o in parts if _truly_seated(o)]
    n, total = len(out["seated"]), len(parts)
    if guard:
        if n == total:
            SIM.set_state("REPAIRED", "Watching for drifting parts")
        guard.watch(max(3.0, WATCH_S - (SIM.time - began)))
        out["lost"] = sorted(guard.lost)
        out["seated"] = [o for o in parts if _truly_seated(o)]  # judged again: something may have knocked a part out
        n = len(out["seated"])
    lost = out.get("lost", [])
    if guard:
        keep = {"stage": "Keep every part within reach", "obj": None, "passed": not lost, "t": round(SIM.time - began, 1),
                "reason": f"lost the {', '.join(lost)}" if lost else f"nothing lost ({guard.rescues} rescues)"}
        stages.append(keep)
        if on_stage:
            on_stage(keep)
    if len(parts) > 1 or guard:
        moved = [o for o in parts if o not in out["seated"]]
        final = {"stage": "Everything still in place at the end", "obj": None, "passed": not moved, "t": round(SIM.time - began, 1),
                 "reason": f"{', '.join(moved)} not in place" if moved else f"{n}/{total} parts in place"}
        stages.append(final)
        if on_stage:
            on_stage(final)
    passed = n == total and not lost
    if passed:
        SIM.set_state("REPAIRED", "Rover repaired")
    else:
        why = f"lost the {', '.join(lost)}" if lost else out["failures"][-1]["reason"] if out["failures"] else "not seated"
        SIM.set_state("FAILED", f"Failed: {why.replace('_', ' ')}")
    tag = f"{c['policy']} {c['robot']} {c['physics']}" + (" vision" if c["perception"] == "vision" else "")
    return {
        "passed": passed,
        "summary": f"{'PASS' if passed else 'FAIL'} {tag}: {n}/{total} parts seated" + (f", {len(lost)} lost" if guard else ""),
        "metrics": {"seated": n, "total": total, "battery_error_mm": round(SIM.slot_error()[0] * 1000, 1), "retries": out["retries"], "lost": lost, "rescues": guard.rescues if guard else 0, "sim_time_s": round(SIM.time, 1),
                    "wall_s": round(time.monotonic() - t0, 1), "failures": out["failures"][:5],
                    "events": guard.events[:20] if guard else [], "stages": stages, "jeopardized": events},
        "config": c,
    }


def run_mission(on_stage=None, scenario: str = "repair", **overrides) -> dict:
    """A long-horizon mission (see SCENARIOS), judged stage by stage. Options given explicitly override the scenario's."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
    preset = {k: v for k, v in SCENARIOS[scenario].items() if k != "about"}
    overrides = {**preset, **{k: v for k, v in overrides.items() if v is not None}}
    physics = overrides.get("physics") or DEFAULTS["physics"]
    overrides.setdefault("command", "Fix the rover: replace the battery, then put the loose parts back")
    if not overrides.get("parts"):
        overrides["parts"] = MISSION_PARTS.get(physics, MISSION_PARTS["earth"])
    return run_episode(on_stage=on_stage, **overrides)


def _truly_seated(obj: str) -> bool:
    if obj == "battery":
        return SIM.slot_error()[0] < 0.008
    return float(np.linalg.norm(SIM.exact_pose(obj)[0] - SIM.site_pos(SLOTS[obj]))) < 0.03


def run_grid(robots: list[str], physics: list[str], **overrides) -> dict:
    rows = [run_episode(robot=r, physics=p, **overrides) for r in robots for p in physics]
    passed = all(r["passed"] for r in rows)
    return {
        "passed": passed,
        "summary": " | ".join(r["summary"] for r in rows),
        "metrics": {"rows": [{"robot": r["config"]["robot"], "physics": r["config"]["physics"], "passed": r["passed"],
                              "seated": r["metrics"]["seated"], "total": r["metrics"]["total"]} for r in rows]},
    }
