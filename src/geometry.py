"""Small 2-D geometry helpers (ground-plane metres)."""
from typing import Optional, Sequence, Tuple

Point = Tuple[float, float]
Rect = Tuple[float, float, float, float]  # xmin, ymin, xmax, ymax


def point_in_polygon(p: Point, poly: Sequence[Point]) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < xin:
                inside = not inside
    return inside


def rect_from_center(cx: float, cy: float, length: float, width: float) -> Rect:
    """Axis-aligned footprint; `length` runs along x (direction of travel)."""
    return (cx - length / 2, cy - width / 2, cx + length / 2, cy + width / 2)


def point_in_rect(p: Point, r: Rect) -> bool:
    return r[0] <= p[0] <= r[2] and r[1] <= p[1] <= r[3]


def segment_rect_entry(p0: Point, p1: Point, rect: Rect) -> Optional[float]:
    """Liang-Barsky. Fraction t in [0,1] where segment p0->p1 first enters rect, else None."""
    xmin, ymin, xmax, ymax = rect
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, p0[0] - xmin), (dx, xmax - p0[0]), (-dy, p0[1] - ymin), (dy, ymax - p0[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                t0 = max(t0, r)
            else:
                if r < t0:
                    return None
                t1 = min(t1, r)
    return t0
