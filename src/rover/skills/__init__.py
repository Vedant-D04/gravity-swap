"""Stream B. Skills, grouped by POLICY. Every policy offers the same 5 skills with the same
signature, so robots and policies swap freely:

    def skill(sim, world, **args) -> SkillResult

Policies:
    fake      teleports parts into place; lets the brain + module run end to end before IK works
    scripted  closed-loop catch: tracks the part and leads it by its velocity (the default, the judged run)
    openloop  baseline: looks once, then reaches for where the part WAS (passes Earth, fails a space jolt)
    mpc       sampling MPC (MPPI): plans each move by simulating ahead in MuJoCo; no waypoints
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SkillResult:
    ok: bool                 # the skill thinks it finished
    reason: str              # "done", "lost_grip", "target_moved", "timeout", "ik_fail", "not_implemented"
    duration_s: float = 0.0
    touched: list[str] = field(default_factory=list)


SKILL_NAMES = ["pick_place", "catch_midair", "screw", "open_lid", "close_lid"]


def get(policy: str) -> dict:
    if policy == "fake":
        from rover.skills import fake as m
    elif policy == "scripted":
        from rover.skills import scripted as m
    elif policy == "openloop":
        from rover.skills import openloop as m
    elif policy == "mpc":
        from rover.skills import mpc as m
    else:
        raise ValueError(f"unknown policy {policy!r}; choose one of {POLICIES}")
    return {n: getattr(m, n) for n in SKILL_NAMES}


POLICIES = ["fake", "scripted", "openloop", "mpc"]
