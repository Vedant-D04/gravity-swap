"""Detectors: image(s) -> per-object pixel masks. All share one interface, so the tracker
doesn't care where detections come from.

- SimSegDetector: MuJoCo's instance segmentation render (the sim's "perfect detector").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    label: str
    cam: str
    mask: np.ndarray   # HxW bool
    score: float = 1.0


class SimSegDetector:
    name = "sim_seg"

    def __init__(self, model, objects: list[str]):
        self.ids = {}
        for o in objects:
            try:
                self.ids[model.body(o).id] = o
            except KeyError:
                pass

    def detect(self, frame) -> list[Detection]:
        out = []
        for bid, name in self.ids.items():
            m = frame.seg == bid
            if m.any():
                out.append(Detection(name, frame.cam, m, 1.0))
        return out
