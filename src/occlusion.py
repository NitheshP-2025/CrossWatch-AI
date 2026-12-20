"""Rider-eye-view blind zones from large vehicles (ground-plane line of sight with heights)."""
from __future__ import annotations
from typing import Iterable, List, Tuple
import numpy as np
from .geometry import Rect, point_in_rect, rect_from_center, segment_rect_entry

HEIGHTS = {"bus": 3.0, "truck": 3.2, "car": 1.45, "auto": 1.7, "motorcycle": 1.2, "bicycle": 1.2, "person": 1.6}
FOOTPRINT = {"bus": (11.0, 2.6), "truck": (8.0, 2.5), "car": (4.2, 1.8), "auto": (2.7, 1.4),
             "motorcycle": (2.0, 0.8), "bicycle": (1.8, 0.6), "person": (0.5, 0.5)}
OCCLUDERS = {"bus", "truck", "car", "auto"}


def occluders_from_objs(objs, exclude_id=None) -> List[Tuple[Rect, float]]:
    out = []
    for o in objs:
        if o.id == exclude_id or o.cls not in OCCLUDERS:
            continue
        length, width = FOOTPRINT[o.cls]
        out.append((rect_from_center(o.x, o.y, length, width), HEIGHTS[o.cls]))
    return out


def is_hidden(eye, target, occluders: Iterable[Tuple[Rect, float]],
              eye_h: float = 1.2, target_h: float = 1.5) -> bool:
    """True if the sight line eye->top of target passes through an occluder lower than its height."""
    for rect, h_o in occluders:
        if point_in_rect(target, rect):
            continue
        t = segment_rect_entry(eye, target, rect)
        if t is None:
            continue
        line_h = eye_h + (target_h - eye_h) * t
        if line_h < h_o:
            return True
    return False


def blind_mask(eye, occluders, xr=(0, 60), yr=(-3, 10), step=0.5, eye_h=1.2, target_h=1.5):
    xs = np.arange(xr[0], xr[1] + 1e-9, step)
    ys = np.arange(yr[0], yr[1] + 1e-9, step)
    mask = np.zeros((len(ys), len(xs)), bool)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            mask[i, j] = is_hidden(eye, (x, y), occluders, eye_h, target_h)
    return xs, ys, mask
