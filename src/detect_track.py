"""Detection + tracking. YOLO-nano + ByteTrack via ultralytics (optional dependency).

Tracks JSON format (also produced by src/sim.py):
{"meta": {...}, "frames": [{"t": 0.0, "vis": 1.0, "dets": [{"id": 1, "cls": "motorcycle", "bbox": [x1,y1,x2,y2], "conf": 0.9}]}]}
"""
from __future__ import annotations
import json

# COCO ids -> class names. Auto-rickshaws are not a COCO class: use fine-tuned weights whose
# class names include "auto" / "autorickshaw" (normalised below).
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
ALIASES = {"autorickshaw": "auto", "auto-rickshaw": "auto", "auto_rickshaw": "auto", "rickshaw": "auto",
           "scooter": "motorcycle", "motorbike": "motorcycle", "pedestrian": "person"}
KEEP = {"person", "bicycle", "motorcycle", "car", "bus", "truck", "auto"}


def frame_visibility(gray) -> float:
    """Crude 0..1 visibility score: penalises darkness, glare/washout and flat contrast."""
    import numpy as np
    m, s = float(gray.mean()), float(gray.std())
    bright = 1.0 if 50 <= m <= 205 else max(0.0, 1 - (50 - m) / 50 if m < 50 else 1 - (m - 205) / 50)
    contrast = min(1.0, s / 35.0)
    return round(min(bright, contrast), 3)


def run_yolo(video: str, model: str = "yolov8n.pt", conf: float = 0.3, imgsz: int = 640, stride: int = 1) -> dict:
    import cv2
    from ultralytics import YOLO
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    net = YOLO(model)
    frames = []
    for i, r in enumerate(net.track(source=video, stream=True, persist=True, tracker="bytetrack.yaml",
                                    conf=conf, imgsz=imgsz, verbose=False, vid_stride=stride)):
        dets = []
        b = r.boxes
        if b is not None and b.id is not None:
            names = r.names
            for xyxy, tid, c, k in zip(b.xyxy.tolist(), b.id.int().tolist(), b.conf.tolist(), b.cls.int().tolist()):
                name = ALIASES.get(str(names[k]).lower(), str(names[k]).lower())
                if name in KEEP:
                    dets.append({"id": tid, "cls": name, "bbox": xyxy, "conf": round(c, 3)})
        gray = cv2.cvtColor(r.orig_img, cv2.COLOR_BGR2GRAY)
        frames.append({"t": round(i * stride / fps, 3), "vis": frame_visibility(gray), "dets": dets})
    dur = frames[-1]["t"] + stride / fps if frames else 0.0
    return {"meta": {"source": video, "fps": fps / stride, "duration_s": dur}, "frames": frames}


def load_tracks_json(path: str) -> dict:
    return json.load(open(path))


def save_tracks_json(data: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
