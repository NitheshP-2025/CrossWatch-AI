"""Simulated crossing scenarios. EVERYTHING produced here is SIMULATED and must be reported separately from real results.

Usage: python -m src.sim --out data/sim --labels eval/labels.csv --sample data/sample_clip.mp4 --n 8
Oracle labels = the same rules run on noise-free ground truth, so validation on simulation measures
perception noise (calibration, speed error, dropped detections) - NOT real-world accuracy or rule validity.
"""
from __future__ import annotations
import argparse
import csv
import math
import os
import random
import numpy as np
from .calibrate import apply, load_calib
from .detect_track import save_tracks_json
from .occlusion import FOOTPRINT, HEIGHTS
from .pipeline import objs_from_truth, run
from .rules import RuleConfig, Scene

FPS, DUR, CW_X0 = 10, 10.0, 40.0
LANE0_Y, LANE1_Y = 1.75, 5.25
KINDS = ["baseline", "fast", "hidden", "multi", "empty"]


def _ped(pid, x, y0, y1, t_start, speed=1.3):
    s = 1 if y1 > y0 else -1

    def f(t):
        if t < t_start:
            return x, y0, 0.0, 0.0
        d = speed * (t - t_start)
        if d >= abs(y1 - y0):
            return x, y1, 0.0, 0.0
        return x, y0 + s * d, 0.0, s * speed
    return {"id": pid, "cls": "person", "f": f}


def _veh(vid, cls, y, kmh, t_arr):
    v = kmh / 3.6
    return {"id": vid, "cls": cls, "f": lambda t: (CW_X0 - v * (t_arr - t), y, v, 0.0)}


def _static(vid, cls, x, y):
    return {"id": vid, "cls": cls, "f": lambda t: (x, y, 0.0, 0.0)}


def make_scenario(kind, rng, idx):
    t_arr = rng.uniform(4.5, 7.0)
    ag, main_kmh = [], 0.0
    jit = rng.uniform(-0.3, 0.3)
    if kind == "baseline":
        main_kmh = rng.uniform(15, 27)
        ag = [_veh(1, rng.choice(["motorcycle", "car"]), LANE0_Y + jit, main_kmh, t_arr),
              _ped(2, 42, 8.3, -3.5, t_arr - rng.uniform(1.5, 3.0))]
    elif kind == "fast":
        main_kmh = rng.uniform(35, 60)
        ag = [_veh(1, "motorcycle", LANE0_Y + jit, main_kmh, t_arr), _ped(2, 42, 8.3, -3.5, t_arr + 1.0)]
    elif kind == "hidden":
        main_kmh = rng.uniform(20, 55)
        ag = [_veh(1, "motorcycle", LANE0_Y + jit, main_kmh, t_arr), _static(3, "bus", 33.0, LANE1_Y),
              _ped(2, 42, 8.3, -3.5, t_arr - rng.uniform(0.5, 2.0))]
    elif kind == "multi":
        main_kmh = rng.uniform(30, 55)
        ag = [_veh(1, "motorcycle", LANE0_Y + jit, main_kmh, t_arr), _static(3, "car", 37.0, LANE1_Y),
              _ped(2, 42, 8.3, -3.5, t_arr - rng.uniform(2.0, 4.0))]
    elif kind == "empty":
        main_kmh = rng.uniform(40, 60)
        ag = [_veh(1, "motorcycle", LANE0_Y + jit, main_kmh, t_arr)]
    return {"name": f"{kind}_{idx:02d}", "kind": kind, "agents": ag, "true_speed_kmh": main_kmh}


def frames_of(sc, t_off=0.0, id_off=0):
    out = []
    for i in range(int(DUR * FPS)):
        t = i / FPS
        agents = []
        for a in sc["agents"]:
            x, y, vx, vy = a["f"](t)
            if 0 <= x <= 60 and -3 <= y <= 10:
                agents.append({"id": a["id"] + id_off, "cls": a["cls"], "x": x, "y": y, "vx": vx, "vy": vy})
        out.append({"t": round(t + t_off, 3), "agents": agents})
    return out


def px_per_m(calib, x, y):
    a, b = apply(calib.H_g2i, [(x, y - 0.5), (x, y + 0.5)])
    return float(np.linalg.norm(a - b))


def _bbox(calib, cls, u, v, x, y):
    s = px_per_m(calib, x, y)
    w_m = 0.5 if cls == "person" else FOOTPRINT[cls][1]
    h_m = HEIGHTS[cls]
    return [u - s * w_m / 2, v - s * h_m * 0.8, u + s * w_m / 2, v]


def to_tracks(frames, calib, rng, px_noise=2.0, miss=0.03, meta=None):
    out = []
    for fr in frames:
        dets = []
        for a in fr["agents"]:
            if rng.random() < miss and a["cls"] != "bus":
                continue
            u, v = apply(calib.H_g2i, [(a["x"], a["y"])])[0]
            u, v = u + rng.gauss(0, px_noise), v + rng.gauss(0, px_noise)
            dets.append({"id": a["id"], "cls": a["cls"], "bbox": [round(b, 1) for b in _bbox(calib, a["cls"], u, v, a["x"], a["y"])],
                         "conf": 0.9})
        out.append({"t": fr["t"], "vis": 1.0, "dets": dets})
    return {"meta": dict(meta or {}, source="SIMULATED", fps=FPS), "frames": out}


def oracle_alerts(frames, scene, cfg):
    return run(objs_from_truth(frames), scene, cfg).alerts


def render_video(frames, calib, path, scene, blind_overlay=True, size=(1280, 720)):
    import cv2
    from .occlusion import blind_mask, occluders_from_objs
    from .rules import Obj
    g2i = lambda pts: apply(calib.H_g2i, pts).astype(np.int32)
    bg = np.full((size[1], size[0], 3), (150, 140, 130), np.uint8)
    cv2.fillPoly(bg, [g2i([(0, 10), (60, 10), (60, 7), (0, 7)])], (190, 190, 190))
    cv2.fillPoly(bg, [g2i([(0, 0), (60, 0), (60, -3), (0, -3)])], (190, 190, 190))
    cv2.fillPoly(bg, [g2i([(0, 7), (60, 7), (60, 0), (0, 0)])], (70, 70, 70))
    cv2.polylines(bg, [g2i([(0, 3.5), (60, 3.5)])], False, (200, 200, 200), 1)
    for k in range(8):
        x0 = 40 + k * 0.5
        cv2.fillPoly(bg, [g2i([(x0, 0), (x0 + 0.25, 0), (x0 + 0.25, 7), (x0, 7)])], (235, 235, 235))
    cv2.putText(bg, "SIMULATED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    colors = {"person": (60, 160, 255), "motorcycle": (255, 120, 40), "bus": (60, 200, 60), "car": (200, 80, 200)}
    for fr in frames:
        img = bg.copy()
        if blind_overlay:
            objs = [Obj(a["id"], a["cls"], a["x"], a["y"]) for a in fr["agents"]]
            riders = [a for a in fr["agents"] if a["cls"] == "motorcycle" and a["vx"] > 3 and CW_X0 - a["x"] > 0]
            if riders:
                r = riders[0]
                occ = occluders_from_objs(objs, exclude_id=r["id"])
                if occ:
                    xs, ys, m = blind_mask((r["x"], r["y"]), occ, (max(r["x"], 25), 52), (-3, 10), 0.5)
                    ov = img.copy()
                    for i, j in zip(*np.nonzero(m)):
                        p = g2i([(xs[j], ys[i])])[0]
                        cv2.circle(ov, (int(p[0]), int(p[1])), 3, (0, 0, 255), -1)
                    img = cv2.addWeighted(ov, 0.45, img, 0.55, 0)
        for a in sorted(fr["agents"], key=lambda a: -a["x"]):
            u, v = apply(calib.H_g2i, [(a["x"], a["y"])])[0]
            x1, y1, x2, y2 = [int(z) for z in _bbox(calib, a["cls"], u, v, a["x"], a["y"])]
            cv2.rectangle(img, (x1, y1), (x2, y2), colors.get(a["cls"], (255, 255, 255)), -1 if a["cls"] != "bus" else 2)
            cv2.putText(img, a["cls"], (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        vw.write(img)
    vw.release()


def build_all(out_dir, labels_path, sample_path, calib_path, n_per_kind, seed):
    os.makedirs(out_dir, exist_ok=True)
    calib = load_calib(calib_path)
    scene, cfg = Scene(calib.scene), RuleConfig.from_dict(calib.rules)
    rng = random.Random(seed)
    rows = []
    for kind in KINDS:
        for i in range(n_per_kind):
            sc = make_scenario(kind, rng, i)
            fr = frames_of(sc)
            save_tracks_json(to_tracks(fr, calib, rng, meta={"main_track_id": 1, "duration_s": DUR,
                                                             "true_speed_kmh": sc["true_speed_kmh"]}),
                             os.path.join(out_dir, sc["name"] + ".tracks.json"))
            al = oracle_alerts(fr, scene, cfg)
            rules = sorted({a.rule for a in al})
            base = [sc["name"], None, None, None, round(sc["true_speed_kmh"], 1), 1, DUR]
            if not rules:
                rows.append([sc["name"], "NONE", "", "", round(sc["true_speed_kmh"], 1), 1, DUR])
            for r in rules:
                ts = [a.t for a in al if a.rule == r]
                rows.append([sc["name"], r, round(min(ts), 2), round(max(ts), 2), round(sc["true_speed_kmh"], 1), 1, DUR])
    with open(labels_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "rule", "t_start", "t_end", "true_speed_kmh", "main_track_id", "duration_s"])
        w.writerows(rows)
    if sample_path:  # demo clip: hidden-pedestrian scene then multiple-threat scene, fast rider both times
        r2 = random.Random(7)
        a = make_scenario("hidden", r2, 0); a["agents"][0] = _veh(1, "motorcycle", LANE0_Y, 50, 6.0)
        b = make_scenario("multi", r2, 0); b["agents"][0] = _veh(1, "motorcycle", LANE0_Y, 50, 6.0)
        fr = frames_of(a) + frames_of(b, DUR, 100)
        save_tracks_json(to_tracks(fr, calib, random.Random(8), meta={"main_track_id": 1, "duration_s": 2 * DUR}),
                         os.path.splitext(sample_path)[0] + ".tracks.json")
        render_video(fr, calib, sample_path, scene)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sim")
    ap.add_argument("--labels", default="eval/labels.csv")
    ap.add_argument("--sample", default="data/sample_clip.mp4")
    ap.add_argument("--calib", default="data/calib_siteA.json")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print("label rows:", build_all(a.out, a.labels, a.sample, a.calib, a.n, a.seed))
