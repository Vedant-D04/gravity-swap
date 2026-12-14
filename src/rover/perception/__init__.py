"""Stream C perception: cameras (RGB-D) -> detector -> 3D localisation -> Kalman tracker ->
trajectory prediction. Same outputs as the old ground-truth stub (perceive / predict / is_in_slot),
so the brain and skills don't change.

    ROVER_PERCEPTION=truth    (default) the simulator's true poses: fast, no rendering needed
    ROVER_PERCEPTION=vision   cameras + detector + tracker, as a real robot would (needs OpenGL; ~4x slower)

Settings (camera names, detector, rate, horizons) are in perception/config.yaml.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from rover.perception.cameras import CameraRig
from rover.perception.detectors import SimSegDetector
from rover.perception.tracker import Tracker, localize, object_catalog
from rover.sim.env import LOOSE, SLOTS

CONFIG = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())
MODE = os.environ.get("ROVER_PERCEPTION", "truth")

SLOT_TOL_M = {"battery": 0.012}  # vision is good to a few mm; other parts use 0.03 until they have real slots
STILL_M_S = 0.03
HELD_M = 0.05
BENCH_TOP = 0.40



@dataclass
class ObjState:
    pos: np.ndarray
    vel: np.ndarray
    last_seen: float
    conf: float
    in_slot: str | None
    status: str = "seen"            # seen | occluded | lost | held
    mode: str = "supported"         # supported | ballistic | drifting
    depth: dict = field(default_factory=dict)   # camera -> median depth of the object's pixels (m)
    cams: list = field(default_factory=list)
    predictions: list = field(default_factory=list)  # [{"in_s", "at_t", "pos"}]


def support_z(p) -> float:
    return BENCH_TOP if abs(p[0]) < 0.5 and abs(p[1]) < 0.4 else 0.0


class Perception:
    def __init__(self, cfg: dict = CONFIG):
        self.cfg = cfg
        self.rig = CameraRig(cfg)
        self.model = None
        self.on_update = None
        self.custom_detector = None   # set_detector(...) to swap in a learned detector (e.g. YOLO)
        self.last_frames = []
        self.last_dets = {}

    def _reset(self, sim):
        self.model = sim.model
        objs = self.cfg.get("objects") or LOOSE
        self.objects = [o for o in objs if _has_body(sim.model, o)]
        cat = {o: object_catalog(sim.model, sim.data, o) for o in self.objects}
        self.half = {o: c[0] for o, c in cat.items()}
        self.offset = {o: c[1] for o, c in cat.items()}
        self.detector = self.custom_detector or SimSegDetector(sim.model, self.objects)
        self.tracker = Tracker(sim.g_vec, support_z)
        self.t0 = sim.time

    def set_detector(self, det):
        self.custom_detector = det
        self.model = None   # rebuild on next update

    def update(self, sim) -> dict[str, ObjState]:
        if self.model is not sim.model or self.tracker is None or (self.tracker.t is not None and sim.time < self.tracker.t) \
                or not np.allclose(self.tracker.g, sim.g_vec):
            self._reset(sim)
        frames = self.rig.capture(sim, with_seg=self.detector.name == "sim_seg",
                                  with_rgb=self.detector.name != "sim_seg" or self.cfg.get("keep_rgb", False))
        dets = {f.cam: [d for d in self.detector.detect(f) if d.mask.sum() >= self.cfg.get("min_pixels", 12)] for f in frames}
        self.last_frames, self.last_dets = frames, dets
        meas = localize(frames, dets, self.half, self.offset)
        self.tracker.update(sim.time, meas, self.half)
        return self.states(sim)

    def states(self, sim) -> dict[str, ObjState]:
        out = {}
        tcp = sim.tcp_pose()[0]
        for o, tr in self.tracker.tracks.items():
            age = sim.time - tr.last_seen
            ahead = max(0.0, sim.time - tr.t)
            pos = self.tracker.predict(tr, ahead) if ahead > 0 else tr.pos.copy()
            status = "seen" if age < 1e-6 else ("lost" if age > 2.0 else "occluded")
            if np.linalg.norm(pos - tcp) < HELD_M:
                status = "held"
            slot = SLOTS.get(o)
            seated = bool(slot) and np.linalg.norm(pos - sim.site_pos(slot)) < SLOT_TOL_M.get(o, 0.03) and np.linalg.norm(tr.vel) < STILL_M_S
            preds = [{"in_s": h, "at_t": round(tr.t + h, 3), "pos": np.round(self.tracker.predict(tr, h), 4).tolist()}
                     for h in self.cfg.get("predict_horizons_s", [0.5, 1.0])]
            conf = float(np.exp(-age / 1.0)) * float(min(1.0, tr.n_seen / 3))
            out[o] = ObjState(pos, tr.vel.copy(), tr.last_seen, round(conf, 3), slot if seated else None,
                              status, tr.mode, dict(tr.depth), list(tr.cams), preds)
        return out

    def attach(self, sim, on_update=None):
        """Track continuously while the sim runs (rate_hz of simulated time)."""
        self.on_update = on_update
        if getattr(sim, "_perception_attached", None) is self:
            return
        prev = sim.on_step
        period = 1.0 / float(self.cfg.get("rate_hz", 10))
        state = {"next": -1.0}

        def tick():
            if prev:
                prev()
            if sim.time + 1e-9 >= state["next"] or (self.tracker is not None and self.tracker.t is not None and sim.time < self.tracker.t):
                state["next"] = sim.time + period
                obs = self.update(sim)
                if self.on_update:
                    self.on_update(obs)
        sim.on_step = tick
        sim._perception_attached = self

    tracker = None


def _has_body(m, name):
    try:
        m.body(name)
        return True
    except KeyError:
        return False


_P = Perception()


def get() -> Perception:
    return _P


def perceive(sim) -> dict[str, ObjState]:
    """Fresh camera update, unless the last one is younger than 1/rate_hz of sim time: then the
    tracks are extrapolated (cameras run at rate_hz, callers may ask far more often)."""
    if MODE == "truth":
        return _truth(sim)
    t = _P.tracker.t if _P.tracker is not None else None
    period = 1.0 / float(_P.cfg.get("rate_hz", 10))
    if t is not None and _P.model is sim.model and 0 <= sim.time - t < period and np.allclose(_P.tracker.g, sim.g_vec):
        return _P.states(sim)
    return _P.update(sim)


def _truth(sim) -> dict[str, ObjState]:
    out = {}
    for o in LOOSE:
        pos, _, vel = sim.exact_pose(o)   # truth mode: the simulator's poses
        exact, exact_vel = pos, vel
        slot = SLOTS.get(o)
        seated = slot and np.linalg.norm(exact - sim.site_pos(slot)) < SLOT_TOL_M.get(o, 0.03) and np.linalg.norm(exact_vel) < 0.02
        out[o] = ObjState(pos, vel, sim.time, 1.0, slot if seated else None)
    return out


def predict(state: ObjState, dt: float) -> np.ndarray:
    for p in state.predictions:
        if abs(p["in_s"] - dt) < 1e-6:
            return np.array(p["pos"])
    if _P.tracker and state.mode:
        for name, tr in _P.tracker.tracks.items():
            if np.allclose(tr.pos, state.pos):
                return _P.tracker.predict(tr, dt)
    return state.pos + state.vel * dt


def is_in_slot(obs: dict[str, ObjState], obj: str) -> bool:
    return obj in obs and obs[obj].in_slot is not None
