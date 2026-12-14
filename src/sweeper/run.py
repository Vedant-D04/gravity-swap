"""One sweep: reset, fly the policy until every piece is in the bin or time runs out, and judge it.

PASS means every piece of debris was collected within the time limit and the drone never hit a
wall, rack or the column faster than CRASH_SPEED.
"""
from __future__ import annotations

import time

import numpy as np

from sweeper import policies
from sweeper.env import CRASH_SPEED, Sweeper

CONTROL_HZ = 50


def run(sim: Sweeper, policy: str = "planner", seed: int = 1, debris: int = 10, world: str = "space",
        drift: float = 0.04, limit_s: float = 240.0, on_tick=None) -> dict:
    t0 = time.monotonic()
    sim.reset(seed=seed, n_debris=debris, world=world, drift=drift)
    pol = policies.make(policy)
    sim.policy = pol
    n_sub = max(1, round(1 / (CONTROL_HZ * sim.model.opt.timestep)))
    travelled, last = 0.0, sim.pos
    sim.status = "Sweeping"
    while sim.remaining() and sim.time < limit_s:
        pol.act(sim)
        sim.step(n_sub)
        travelled += float(np.linalg.norm(sim.pos - last))
        last = sim.pos
        if on_tick:
            on_tick(sim)
    sim.command(np.zeros(3))
    n, total = len(sim.collected), len(sim.debris)
    passed = n == total and not sim.collisions
    why = []
    if n < total:
        why.append(f"{total - n} pieces left")
    if sim.collisions:
        why.append(f"{len(sim.collisions)} collisions (>{CRASH_SPEED} m/s)")
    sim.status = ("ALL CLEAR" if passed else "FAIL: " + ", ".join(why))
    return {
        "passed": passed,
        "summary": f"{'PASS' if passed else 'FAIL'} {policy} {world} seed {seed}: {n}/{total} collected"
                   + (f" in {sim.time:.1f} s" if n == total else "") + f", {len(sim.collisions)} collisions",
        "metrics": {"collected": n, "total": total, "time_s": round(sim.time, 1), "collisions": sim.collisions,
                    "delta_v_m_s": round(sim.dv, 2), "path_m": round(travelled, 2),
                    "replans": getattr(pol, "plans", 0), "wall_s": round(time.monotonic() - t0, 1)},
    }
