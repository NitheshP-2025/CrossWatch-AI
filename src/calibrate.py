"""4-point ground homography, speed uncertainty and known-distance check."""
from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Sequence
import numpy as np


def homography(src: Sequence, dst: Sequence) -> np.ndarray:
    """Direct linear transform, src -> dst (>=4 point pairs)."""
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.array(rows, float))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def apply(h: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[pts, np.ones(len(pts))] @ h.T
    return q[:, :2] / q[:, 2:3]


@dataclass
class Calibration:
    site: str
    image_points: list
    world_points: list
    scene: dict
    rules: dict
    H_i2g: np.ndarray   # image px -> ground metres
    H_g2i: np.ndarray   # ground metres -> image px


def load_calib(path: str) -> Calibration:
    d = json.load(open(path))
    h_i2g = homography(d["image_points"], d["world_points"])
    h_g2i = homography(d["world_points"], d["image_points"])
    return Calibration(d.get("site", "site"), d["image_points"], d["world_points"],
                       d["scene"], d.get("rules", {}), h_i2g, h_g2i)


def ground_sigma(h_i2g: np.ndarray, uv, sigma_px: float = 2.0) -> float:
    """Worst-case ground displacement (m) caused by a `sigma_px` pixel error at image point uv."""
    p0 = apply(h_i2g, [uv])[0]
    worst = 0.0
    for dx, dy in ((sigma_px, 0.0), (0.0, sigma_px)):
        p = apply(h_i2g, [(uv[0] + dx, uv[1] + dy)])[0]
        worst = max(worst, float(np.linalg.norm(p - p0)))
    return worst


def check_known_distance(calib: Calibration, uv_a, uv_b, known_m: float) -> float:
    """Relative error of the homography on a distance you measured on site (e.g. with a tape)."""
    a, b = apply(calib.H_i2g, [uv_a, uv_b])
    return float((np.linalg.norm(a - b) - known_m) / known_m)
