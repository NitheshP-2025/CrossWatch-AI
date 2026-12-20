"""Post-encroachment time (PET) between vehicles and pedestrians from ground tracks."""
from __future__ import annotations
from typing import Dict, List, Optional


def _cross_time(pts, axis: int, value: float) -> Optional[float]:
    for a, b in zip(pts, pts[1:]):
        va, vb = a[axis], b[axis]
        if (va - value) * (vb - value) <= 0 and va != vb:
            return a[0] + (value - va) / (vb - va) * (b[0] - a[0])
    return None


def _at(pts, t):
    for a, b in zip(pts, pts[1:]):
        if a[0] <= t <= b[0]:
            w = 0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
            return a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2])
    return None


def compute_pet(tracks: Dict[int, dict], scene, thr_s: float = 1.5) -> List[dict]:
    """PET = |time vehicle reaches the crosswalk centre line - time pedestrian reaches the vehicle's lateral position|."""
    out = []
    peds = {i: tr for i, tr in tracks.items() if tr["cls"] == "person" and len(tr["pts"]) > 2}
    for vid, v in tracks.items():
        if v["cls"] == "person" or len(v["pts"]) < 3:
            continue
        t_v = _cross_time(v["pts"], 1, scene.cw_cx)
        if t_v is None:
            continue
        pos = _at(v["pts"], t_v)
        if pos is None:
            continue
        y_v = pos[1]
        for pid, p in peds.items():
            t_p = _cross_time(p["pts"], 2, y_v)
            if t_p is None:
                continue
            pp = _at(p["pts"], t_p)
            if pp is None or not (scene.cw_x0 - 1.5 <= pp[0] <= scene.cw_x1 + 1.5):
                continue
            pet = abs(t_v - t_p)
            out.append({"vehicle": vid, "ped": pid, "pet_s": round(pet, 2), "t": round(min(t_v, t_p), 2),
                        "x": round(scene.cw_cx, 1), "y": round(y_v, 1), "near_miss": pet < thr_s})
    return out
