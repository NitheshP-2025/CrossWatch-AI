"""Frame-by-frame pipeline: detections -> ground objects -> rules -> alerts + KPI accumulators."""
from __future__ import annotations
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List
import numpy as np
from .alerts import Cooldown
from .calibrate import Calibration, apply, ground_sigma
from .conflicts import compute_pet
from .rules import Alert, Obj, RuleConfig, Scene, evaluate


@dataclass
class Result:
    alerts: List[Alert] = field(default_factory=list)
    muted: List[Alert] = field(default_factory=list)
    stepouts: List[dict] = field(default_factory=list)
    arrivals: List[dict] = field(default_factory=list)
    tracks: Dict[int, dict] = field(default_factory=dict)
    speeds: Dict[int, list] = field(default_factory=dict)
    crossing_ids: set = field(default_factory=set)
    conflicts: List[dict] = field(default_factory=list)
    n_frames: int = 0
    wait_frames: int = 0
    hidden_wait_frames: int = 0
    duration_s: float = 0.0
    wall_s: float = 0.0

    def speed_by_track(self) -> Dict[int, float]:
        return {i: float(np.median(v)) for i, v in self.speeds.items() if v}


def objs_from_detections(frames: Iterable[dict], calib: Calibration, window: int = 8, px_sigma: float = 2.0):
    """Estimate ground position, velocity and speed error from image detections."""
    hist: Dict[int, deque] = {}
    for fr in frames:
        t, objs = fr["t"], []
        for d in fr["dets"]:
            x1, y1, x2, y2 = d["bbox"]
            u, v = (x1 + x2) / 2.0, y2
            gx, gy = apply(calib.H_i2g, [(u, v)])[0]
            h = hist.setdefault(d["id"], deque(maxlen=window))
            if h and t - h[-1][0] > 1.0:
                h.clear()
            h.append((t, gx, gy))
            n = len(h)
            if n >= 3:
                ts = np.array([p[0] for p in h]); xs = np.array([p[1] for p in h]); ys = np.array([p[2] for p in h])
                ax, bx = np.polyfit(ts, xs, 1)
                ay, by = np.polyfit(ts, ys, 1)
                px, py = ax * t + bx, ay * t + by
                sp = math.hypot(ax, ay) * 3.6
                denom = math.sqrt(float(((ts - ts.mean()) ** 2).sum()))
                err = ground_sigma(calib.H_i2g, (u, v), px_sigma) / denom * 3.6
                objs.append(Obj(d["id"], d["cls"], float(px), float(py), sp, err, d.get("conf", 0.9), n, float(ax)))
            else:
                objs.append(Obj(d["id"], d["cls"], float(gx), float(gy), 0.0, 99.0, d.get("conf", 0.9), n, 0.0))
        yield t, fr.get("vis", 1.0), objs


def objs_from_truth(frames: Iterable[dict]):
    """Noise-free ground truth (simulation only): used for oracle labels."""
    for fr in frames:
        yield fr["t"], 1.0, [Obj(a["id"], a["cls"], a["x"], a["y"], math.hypot(a["vx"], a["vy"]) * 3.6,
                                 0.5, 0.95, 10, a["vx"]) for a in fr["agents"]]


def run(frame_iter, scene: Scene, cfg: RuleConfig, dispatcher=None, realtime: bool = False) -> Result:
    res, cd = Result(), Cooldown(cfg.cooldown_s)
    prev_x, hidden_last, stepped, arrived = {}, {}, set(), set()
    w0, t0, t_last = time.time(), None, 0.0
    for t, vis, objs in frame_iter:
        if t0 is None:
            t0 = t
        if realtime:
            wait = (t - t0) - (time.time() - w0)
            if wait > 0:
                time.sleep(wait)
        fe = evaluate(t, objs, scene, cfg, vis)
        res.n_frames += 1
        t_last = t
        by_id = {o.id: o for o in objs}
        for o in objs:
            tr = res.tracks.setdefault(o.id, {"cls": o.cls, "pts": []})
            tr["pts"].append((t, o.x, o.y))
            d = scene.cw_x0 - o.x
            if o.cls != "person" and 0 < d < 40 and o.n >= cfg.min_samples and o.err <= cfg.max_speed_err_kmh:
                res.speeds.setdefault(o.id, []).append(o.speed)
        if fe.waiting_ids:
            res.wait_frames += 1
            if any(p in fe.waiting_ids for p, _ in fe.hidden_pairs):
                res.hidden_wait_frames += 1
        res.crossing_ids.update(fe.crossing_ids)
        for pid, _ in fe.hidden_pairs:
            hidden_last[pid] = t
        for pid in fe.crossing_ids:
            if pid in hidden_last and t - hidden_last[pid] <= 2.0 and pid not in stepped:
                stepped.add(pid)
                p = by_id[pid]
                so = {"t": round(t, 2), "ped": pid, "x": round(p.x, 1), "y": round(p.y, 1)}
                res.stepouts.append(so)
                if dispatcher:
                    dispatcher.log("stepout", "STEPOUT", t, "Pedestrian stepped out of a hidden zone", [pid], detail=so)
        for o in objs:
            if o.cls == "person":
                continue
            px = prev_x.get(o.id)
            if px is not None and px < scene.cw_x0 <= o.x and o.id not in arrived and o.n >= cfg.min_samples:
                arrived.add(o.id)
                res.arrivals.append({"id": o.id, "t": round(t, 2), "speed": o.speed, "err": o.err,
                                     "ped_present": bool(fe.crossing_ids)})
            prev_x[o.id] = o.x
        for a in fe.alerts:
            if cd.ready((a.rule, tuple(a.ids[:1])), t):
                (res.muted if a.muted else res.alerts).append(a)
                if dispatcher:
                    dispatcher.send(a)
    res.duration_s = (t_last - t0 + 0.1) if t0 is not None else 0.0
    res.wall_s = time.time() - w0
    res.conflicts = compute_pet(res.tracks, scene, cfg.pet_thr_s)
    return res
