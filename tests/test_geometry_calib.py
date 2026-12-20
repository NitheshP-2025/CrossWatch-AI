import numpy as np
from src.calibrate import apply, check_known_distance, ground_sigma, homography, load_calib
from src.geometry import point_in_polygon, segment_rect_entry

CALIB = "data/calib_siteA.json"


def test_polygon():
    sq = [(0, 0), (2, 0), (2, 2), (0, 2)]
    assert point_in_polygon((1, 1), sq) and not point_in_polygon((3, 1), sq)


def test_segment_rect():
    assert segment_rect_entry((0, 0), (10, 0), (4, -1, 6, 1)) == 0.4
    assert segment_rect_entry((0, 5), (10, 5), (4, -1, 6, 1)) is None


def test_homography_roundtrip():
    c = load_calib(CALIB)
    g = apply(c.H_i2g, apply(c.H_g2i, [(30, 4)]))[0]
    assert np.allclose(g, (30, 4), atol=1e-6)


def test_homography_exact_on_points():
    src = [(0, 0), (1, 0), (1, 1), (0, 1)]
    dst = [(10, 10), (110, 12), (105, 120), (8, 100)]
    assert np.allclose(apply(homography(src, dst), src), dst, atol=1e-6)


def test_known_distance_and_sigma():
    c = load_calib(CALIB)
    a, b = apply(c.H_g2i, [(30, 0), (30, 7)])
    assert abs(check_known_distance(c, a, b, 7.0)) < 1e-6
    far = ground_sigma(c.H_i2g, apply(c.H_g2i, [(55, 3)])[0])
    near = ground_sigma(c.H_i2g, apply(c.H_g2i, [(10, 3)])[0])
    assert far > near  # error grows with distance from the camera
