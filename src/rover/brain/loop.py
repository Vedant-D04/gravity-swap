"""The brain: plan -> run skill -> check -> retry, and redo a finished step whose part was knocked out."""
from __future__ import annotations

from rover import perception
from rover.memory import Memory
from rover.sim.env import SLOTS

MAX_RETRIES = 2
MAX_REDOS = 2  # per part: how many times the brain puts back a part that was knocked out after it was fitted


def rule_plan(command: str, parts: list[str]) -> list[dict]:
    steps = [{"skill": "open_lid", "args": {}}]
    steps += [{"skill": "pick_place", "args": {"obj": o, "target": SLOTS[o]}} for o in parts]
    steps += [{"skill": "close_lid", "args": {}}]
    return steps


def run_command(command: str, sim, skills: dict, mem: Memory, parts: list[str], jolt: float = 0.0, on_step=None,
                jeopardize: float = 0.0, jolt_each: bool = False) -> dict:
    """on_step(step, ok, reason): called once each step is finished for good (after any retries), and with ok=None
    when something knocks a fitted part out.
    jeopardize: chance (0..1) that each part, once fitted, gets knocked out of its slot again. With memory on, the
    brain checks every finished step is still true before going on, notices, and puts the part back."""
    # Track objects continuously while skills run, and keep memory up to date.
    if perception.MODE == "vision":
        perception.get().attach(sim, on_update=lambda o: mem.update_world(o, sim.time, sim))
    mem.update_world(perception.perceive(sim), sim.time, sim)
    mem.start_task(command, rule_plan(command, parts))
    retries = 0
    knocked, redos = set(), {}
    while True:
        if mem.enabled:
            _recheck(sim, mem, redos, on_step)
        step = mem.next_step()
        if step is None:
            break
        extra = {}
        if jolt and sim.physics == "space" and step["skill"] == "pick_place":
            # kick the station as the arm reaches for the first part (jolt_each: for every part)
            extra, jolt = {"jolt": jolt}, (jolt if jolt_each else 0.0)
        obs = perception.perceive(sim)
        mem.update_world(obs, sim.time, sim)
        res = skills[step["skill"]](sim, mem.world, **step["args"], **extra)
        sim.step(None, n=250)  # let things settle 0.5 s
        obs = perception.perceive(sim)
        mem.update_world(obs, sim.time, sim)
        obj = step["args"].get("obj")
        ok = res.ok and (obj is None or perception.is_in_slot(obs, obj))
        if ok:
            mem.mark(step, "done")
            if on_step:
                on_step(step, True, "done")
            if obj and jeopardize and obj not in knocked and sim.rng.random() < jeopardize:
                knocked.add(obj)
                how = sim.knock_out(obj)
                if on_step:
                    on_step(step, None, how)
        elif retries < MAX_RETRIES and mem.enabled:
            retries += 1
            mem.failures.append({"step": step["skill"], "obj": obj, "reason": res.reason})
        else:
            mem.mark(step, "failed", res.reason if not res.ok else "not_in_slot")
            mem.failures.append({"step": step["skill"], "obj": obj, "reason": res.reason})
            if on_step:
                on_step(step, False, res.reason if not res.ok else "not_in_slot")
    obs = perception.perceive(sim)
    mem.update_world(obs, sim.time, sim)
    seated = [o for o in parts if perception.is_in_slot(obs, o)]
    mem.finish_task("done" if len(seated) == len(parts) else "failed")
    return {"seated": seated, "failures": mem.failures, "steps": len(mem.plan), "retries": retries}


def _recheck(sim, mem: Memory, redos: dict, on_step=None):
    """Memory says these parts are done: are they still in their slots? If not, put them back first."""
    obs = perception.perceive(sim)
    mem.update_world(obs, sim.time, sim)
    gone = [s["args"]["obj"] for s in mem.plan if s["status"] == "done" and s["skill"] == "pick_place"
            and not perception.is_in_slot(obs, s["args"]["obj"])]
    gone = [o for o in dict.fromkeys(gone) if redos.get(o, 0) < MAX_REDOS
            and not any(s["status"] in ("todo", "running") and s["args"].get("obj") == o for s in mem.plan)]
    if not gone:
        return
    for o in gone:
        redos[o] = redos.get(o, 0) + 1
    rest = [{"skill": s["skill"], "args": s["args"]} for s in mem.plan if s["status"] in ("todo", "running")]
    redo = [{"skill": "pick_place", "args": {"obj": o, "target": SLOTS[o]}} for o in gone]
    mem.replan(redo + rest, f"{', '.join(gone)} no longer in place: do it again")
    for s in mem.plan:
        if s["status"] == "todo" and s["args"].get("obj") in gone:
            s["redo"] = redos[s["args"]["obj"]]
