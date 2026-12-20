"""Scene logic and rules R1-R3 (+ low-confidence suppression)."""
from __future__ import annotations
from bisect import bisect_right
from dataclasses import dataclass, field, fields
from statistics import NormalDist
from typing import List, Optional, Tuple
from .geometry import point_in_polygon
from .occlusion import is_hidden, occluders_from_objs

TWO_WHEELERS = {"motorcycle", "bicycle", "scooter"}
_N = NormalDist()


@dataclass
class Obj:
    id: int
    cls: str
    x: float
    y: float
    speed: float = 0.0      # km/h
    err: float = 99.0       # 1-sigma speed error, km/h
    conf: float = 0.9       # detector confidence
    n: int = 0              # samples behind the speed estimate
    vx: float = 0.0         # m/s along +x (direction of travel toward the crosswalk)


@dataclass
class RuleConfig:
    speed_limit_kmh: float = 30.0      # [ASSUMPTION] site limit
    detect_range_m: float = 40.0       # ~14 m/s * 3 s at 50 km/h
    decel_thr: float = 3.4             # m/s^2 comfortable deceleration reference; configurable
    stopped_kmh: float = 3.0
    moving_kmh: float = 10.0
    stop_near_m: float = 12.0
    max_speed_err_kmh: float = 8.0
    min_det_conf: float = 0.4
    min_samples: int = 5
    min_visibility: float = 0.5
    min_confidence: float = 0.7        # P(speed > limit) needed for R1
    eye_height_m: float = 1.2          # [ASSUMPTION] rider eye height
    ped_height_m: float = 1.5
    cooldown_s: float = 4.0
    pet_thr_s: float = 1.5             # [ASSUMPTION] near-miss threshold, calibrate per site

    @classmethod
    def from_dict(cls, d: dict) -> "RuleConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


class Scene:
    def __init__(self, d: dict):
        self.crosswalk = [tuple(p) for p in d["crosswalk"]]
        self.waiting = [[tuple(p) for p in z] for z in d["waiting_zones"]]
        self.lane_edges = list(d["lane_edges"])
        xs = [p[0] for p in self.crosswalk]
        self.cw_x0, self.cw_x1 = min(xs), max(xs)
        self.cw_cx = (self.cw_x0 + self.cw_x1) / 2

    def lane_of(self, y: float) -> int:
        return bisect_right(self.lane_edges, y) - 1

    def in_crosswalk(self, x, y) -> bool:
        return point_in_polygon((x, y), self.crosswalk)

    def in_waiting(self, x, y) -> bool:
        return any(point_in_polygon((x, y), z) for z in self.waiting)


@dataclass
class Alert:
    t: float
    rule: str
    ids: list
    reason: str
    speed_kmh: float = 0.0
    speed_err_kmh: float = 0.0
    confidence: float = 0.0
    detail: dict = field(default_factory=dict)
    muted: bool = False


@dataclass
class FrameEval:
    alerts: List[Alert] = field(default_factory=list)
    hidden_pairs: List[Tuple[int, int]] = field(default_factory=list)  # (person_id, rider_id)
    crossing_ids: List[int] = field(default_factory=list)
    waiting_ids: List[int] = field(default_factory=list)


def required_decel(v_kmh: float, d_m: float) -> float:
    """a = v^2 / (2 d) in m/s^2."""
    v = v_kmh / 3.6
    return v * v / (2.0 * max(d_m, 0.1))


def p_exceeds(speed: float, err: float, limit: float) -> float:
    return _N.cdf((speed - limit) / max(err, 0.5))


def _reliable(o: Obj, cfg: RuleConfig, vis: float) -> bool:
    return (vis >= cfg.min_visibility and o.n >= cfg.min_samples
            and o.err <= cfg.max_speed_err_kmh and o.conf >= cfg.min_det_conf)


def evaluate(t: float, objs: List[Obj], scene: Scene, cfg: RuleConfig, visibility: float = 1.0) -> FrameEval:
    fe = FrameEval()
    peds = [o for o in objs if o.cls == "person"]
    crossing = [p for p in peds if scene.in_crosswalk(p.x, p.y)]
    waiting = [p for p in peds if p not in crossing and scene.in_waiting(p.x, p.y)]
    people = crossing + waiting
    fe.crossing_ids = [p.id for p in crossing]
    fe.waiting_ids = [p.id for p in waiting]
    vehicles = [o for o in objs if o.cls != "person"]
    cands: List[Tuple[Alert, Obj]] = []

    for v in vehicles:
        dist = scene.cw_x0 - v.x
        approaching = 0 < dist <= cfg.detect_range_m and v.vx > 0.5
        # R1: over-speed with people present
        if approaching and people and v.speed > cfg.speed_limit_kmh:
            pr = p_exceeds(v.speed, v.err, cfg.speed_limit_kmh)
            if pr >= cfg.min_confidence:
                cands.append((Alert(t, "R1", [v.id],
                                    f"Over-speed {v.speed:.0f} ± {v.err:.0f} km/h (limit {cfg.speed_limit_kmh:.0f}), "
                                    f"{len(people)} person(s) at crossing, {dist:.0f} m away",
                                    v.speed, v.err, pr, {"dist_m": round(dist, 1), "cls": v.cls}), v))
        # R2: blocked view with people waiting (riders only)
        if approaching and v.cls in TWO_WHEELERS and v.speed >= cfg.moving_kmh and people:
            occ = occluders_from_objs(objs, exclude_id=v.id)
            hidden = [p for p in people if is_hidden((v.x, v.y), (p.x, p.y), occ,
                                                     cfg.eye_height_m, cfg.ped_height_m)]
            for p in hidden:
                fe.hidden_pairs.append((p.id, v.id))
            if hidden:
                cands.append((Alert(t, "R2", [v.id] + [p.id for p in hidden],
                                    f"View blocked: {len(hidden)} person(s) hidden from rider at "
                                    f"{v.speed:.0f} ± {v.err:.0f} km/h, {dist:.0f} m away",
                                    v.speed, v.err, 0.9, {"hidden": len(hidden), "dist_m": round(dist, 1)}), v))

    # R3: multiple threat - pedestrian in crosswalk in front of a stopped vehicle, second vehicle in adjacent lane
    if crossing:
        stopped = [s for s in vehicles if s.speed < cfg.stopped_kmh and s.n >= cfg.min_samples
                   and 0 < scene.cw_x0 - s.x <= cfg.stop_near_m]
        for s in stopped:
            for m in vehicles:
                d = scene.cw_x0 - m.x
                if (m.id == s.id or not (0.5 < d <= cfg.detect_range_m) or m.vx <= 0.5
                        or m.speed < cfg.moving_kmh or abs(scene.lane_of(m.y) - scene.lane_of(s.y)) != 1):
                    continue
                a = required_decel(m.speed, d)
                if a > cfg.decel_thr:
                    cands.append((Alert(t, "R3", [m.id, s.id] + fe.crossing_ids,
                                        f"Multiple threat: pedestrian crossing past stopped {s.cls}; adjacent-lane "
                                        f"{m.cls} at {m.speed:.0f} ± {m.err:.0f} km/h needs {a:.1f} m/s² to stop",
                                        m.speed, m.err, 0.9,
                                        {"required_decel": round(a, 2), "dist_m": round(d, 1), "stopped_id": s.id}), m))

    seen = set()
    for a, v in cands:
        key = (a.rule, a.ids[0])
        if key in seen:
            continue
        seen.add(key)
        if not _reliable(v, cfg, visibility):
            a.detail["suppressed_rule"] = a.rule
            a.reason = f"Low confidence - no alert sent (would be {a.rule}): " + a.reason
            a.rule, a.muted = "LOWCONF", True
        fe.alerts.append(a)
    return fe
