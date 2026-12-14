"""Detections from several RGB-D cameras -> one 3D position per object -> Kalman track
(position + velocity) -> physics-aware prediction of where the object will be in X seconds.

Fusion: a camera measures the across-the-image directions well and its own depth direction
poorly (noise, and it only sees the near surface). So each world axis is weighted by how
perpendicular it is to that camera's view: the top camera gives x and y, the side camera z and x.
The near-surface bias is removed by pushing the point half the object's size along the view ray.

Motion model (per object): constant velocity, plus gravity when the object is in free flight.
We run both "supported" (no gravity) and "ballistic" (gravity) predictions and keep whichever
explains the new measurement better. In zero-g both are the same: pure drift.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIGMA_ACC = 1.0      # m/s^2, how hard things can be pushed around (lower = smoother velocity)
SIGMA_MEAS = 0.004   # m, fused position noise
LOST_AFTER_S = 2.0
COAST_S = 0.3        # s of unseen motion we extrapolate before freezing the last estimate


def object_catalog(model, data, name: str):
    """(half sizes, centre offset from the body origin), world axes, in the object's current pose.
    This is the object catalog: what the robot knows about each part's shape before it starts.
    The centre is volume-weighted over every geom the camera can see (visual ones too), since
    that is where the middle of the object's pixels lands."""
    bid = model.body(name).id
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    csum, vsum = np.zeros(3), 0.0
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != bid:
            continue
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        R = data.geom_xmat[g].reshape(3, 3)
        center = data.geom_xpos[g] + R @ c
        half = np.abs(R) @ h
        lo, hi = np.minimum(lo, center - half), np.maximum(hi, center + half)
        if model.geom_contype[g] or model.geom_conaffinity[g] or model.geom_rgba[g, 3] > 0:
            vol = float(np.prod(2 * h))
            csum, vsum = csum + vol * center, vsum + vol
    if not np.isfinite(lo).all():
        return np.full(3, 0.01), np.zeros(3)
    return (hi - lo) / 2, (csum / vsum - data.xpos[bid]) if vsum else np.zeros(3)


def localize(frames, dets_by_cam, half: dict, offset: dict | None = None) -> dict:
    """Per object: fused world position, per-camera depth and pixel counts."""
    per_obj: dict[str, list] = {}
    for fr in frames:
        for d in dets_by_cam.get(fr.cam, []):
            v, u = np.nonzero(d.mask)
            dep = fr.depth[v, u]
            ok = (dep > 0.01) & (dep < 20)
            if ok.sum() < 3:
                continue
            pts = fr.backproject(v[ok], u[ok], dep[ok])
            p = np.median(pts, axis=0)
            vd = fr.view_dir
            h = half.get(d.label, np.full(3, 0.01))
            p = p + vd * float(np.abs(vd) @ h)          # near surface -> centre
            per_obj.setdefault(d.label, []).append((fr.cam, p, vd, int(ok.sum()), float(np.median(dep[ok]))))
    out = {}
    for name, obs in per_obj.items():
        num, den = np.zeros(3), np.zeros(3)
        for _, p, vd, n, _ in obs:
            w = ((1 - np.abs(vd)) ** 2 + 0.02) * min(1.0, n / 150)
            num += w * p
            den += w
        out[name] = {"pos": num / den - (offset or {}).get(name, 0), "depth": {c: round(dd, 4) for c, _, _, _, dd in obs},
                     "pixels": {c: n for c, _, _, n, _ in obs}, "cams": [c for c, *_ in obs]}
    return out


@dataclass
class Track:
    name: str
    x: np.ndarray                 # [px py pz vx vy vz]
    P: np.ndarray
    t: float
    last_seen: float
    half: np.ndarray
    mode: str = "supported"       # supported | ballistic | drifting
    depth: dict = field(default_factory=dict)
    cams: list = field(default_factory=list)
    n_seen: int = 1

    @property
    def pos(self):
        return self.x[:3]

    @property
    def vel(self):
        return self.x[3:]


def _F(dt):
    F = np.eye(6)
    F[:3, 3:] = np.eye(3) * dt
    return F


def _Q(dt):
    q = SIGMA_ACC ** 2
    Q = np.zeros((6, 6))
    Q[:3, :3] = np.eye(3) * dt ** 4 / 4 * q
    Q[:3, 3:] = Q[3:, :3] = np.eye(3) * dt ** 3 / 2 * q
    Q[3:, 3:] = np.eye(3) * dt ** 2 * q
    return Q


def _accel(dt, g):
    return np.concatenate([0.5 * g * dt ** 2, g * dt])


class Tracker:
    def __init__(self, g_vec, support_z=lambda p: 0.0):
        self.g = np.asarray(g_vec, float)
        self.support_z = support_z   # (x, y, z) -> height of the surface under that point
        self.tracks: dict[str, Track] = {}
        self.t = None

    def update(self, t: float, meas: dict, half: dict):
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        R = np.eye(3) * SIGMA_MEAS ** 2
        zero_g = np.linalg.norm(self.g) < 1e-6
        for name, tr in self.tracks.items():
            dt = t - tr.t
            if dt <= 0:
                continue
            F, Q = _F(dt), _Q(dt)
            x_sup = F @ tr.x
            x_bal = x_sup + _accel(dt, self.g)
            m = meas.get(name)
            if m is not None and not zero_g:
                z = m["pos"]
                bal = np.linalg.norm(z - x_bal[:3]) + 0.002 < np.linalg.norm(z - x_sup[:3])
                tr.mode = "ballistic" if bal else "supported"
            elif zero_g:
                tr.mode = "drifting"
            tr.x = x_bal if tr.mode == "ballistic" else x_sup
            tr.P = F @ tr.P @ F.T + Q
            tr.t = t
            if m is None:                       # coasting while hidden: don't fall through the bench,
                floor = self.support_z(tr.pos) + tr.half[2]   # and stop guessing after a moment
                if tr.mode == "ballistic" and tr.x[2] < floor:
                    tr.x[2], tr.x[3:] = floor, 0.0
                if t - tr.last_seen > COAST_S:
                    tr.x[3:] = 0.0
        for name, m in meas.items():
            tr = self.tracks.get(name)
            if tr is None:
                P = np.diag([SIGMA_MEAS ** 2] * 3 + [0.5 ** 2] * 3)
                self.tracks[name] = Track(name, np.concatenate([m["pos"], np.zeros(3)]), P, t, t, half.get(name, np.full(3, .01)),
                                          "drifting" if zero_g else "supported", m["depth"], m["cams"])
                continue
            y = m["pos"] - H @ tr.x
            S = H @ tr.P @ H.T + R
            K = tr.P @ H.T @ np.linalg.inv(S)
            tr.x = tr.x + K @ y
            tr.P = (np.eye(6) - K @ H) @ tr.P
            tr.last_seen, tr.depth, tr.cams, tr.n_seen = t, m["depth"], m["cams"], tr.n_seen + 1
            if tr.mode != "ballistic" and np.linalg.norm(tr.vel) < 0.01:
                tr.x[3:] *= 0.5   # a resting object doesn't creep
        self.t = t

    def predict(self, tr: Track, horizon: float) -> np.ndarray:
        """Where the object will be `horizon` s from its last update."""
        p, v = tr.pos.copy(), tr.vel.copy()
        if tr.mode != "ballistic":
            return p + v * horizon if tr.mode == "drifting" or np.linalg.norm(v) > 0.03 else p
        floor = self.support_z(p) + tr.half[2]
        n = max(1, int(horizon / 0.01))
        h = horizon / n
        for _ in range(n):           # fall until something stops it
            v = v + self.g * h
            p = p + v * h
            if p[2] <= floor:
                p[2], v = floor, np.zeros(3)
        return p
