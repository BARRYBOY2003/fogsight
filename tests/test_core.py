"""Unit tests for the parts with real logic. Run:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fogsight import homography  # noqa: E402
from fogsight.common import load_config, zone_of_point  # noqa: E402
from fogsight.detector import marker_owner  # noqa: E402
from fogsight.fusion import Detection, Tracker, fuse  # noqa: E402


def det(x, y, cam, conf=0.9, helmet=None):
    return Detection(x, y, conf, cam, "A", 0.0, helmet)


def test_same_person_seen_by_two_cameras_is_merged():
    c = fuse([det(1.0, 1.0, "A1"), det(1.2, 1.1, "A2")], radius=0.5)
    assert len(c) == 1 and c[0].cameras == {"A1", "A2"}
    assert 1.0 < c[0].x < 1.2


def test_two_people_close_together_in_one_camera_stay_two():
    assert len(fuse([det(1.0, 1.0, "A1"), det(1.2, 1.0, "A1")], radius=0.5)) == 2


def test_far_apart_detections_stay_separate():
    assert len(fuse([det(1.0, 1.0, "A1"), det(3.0, 1.0, "A2")], radius=0.5)) == 2


def test_tracker_keeps_ids_and_drops_old_tracks():
    tr = Tracker(gate=1.0, max_age=1.0, min_hits=2, smoothing=1.0)
    assert tr.update(fuse([det(1, 1, "A1")], 0.5), now=0.0) == []          # not confirmed yet
    t = tr.update(fuse([det(1.2, 1, "A1")], 0.5), now=0.1)
    assert len(t) == 1
    tid = t[0].id
    t = tr.update(fuse([det(1.4, 1, "A1")], 0.5), now=0.2)
    assert t[0].id == tid and abs(t[0].x - 1.4) < 1e-9
    assert tr.update([], now=1.5) == []                                       # aged out


def test_helmet_tag_follows_its_track():
    tr = Tracker(min_hits=1, smoothing=1.0)
    tr.update(fuse([det(1, 1, "A1", helmet="H1"), det(3, 3, "A1")], 0.5), now=0.0)
    t = tr.update(fuse([det(1.1, 1, "A1"), det(3, 3.1, "A1")], 0.5), now=0.1)
    assert [x.helmet for x in sorted(t, key=lambda x: x.x)] == ["H1", None]


def test_homography_maps_known_points():
    img = [(100, 400), (500, 400), (450, 200), (150, 200)]
    floor = [(0, 0), (4, 0), (4, 3), (0, 3)]
    H, rmse = homography.compute(img, floor)
    assert rmse < 1e-6
    x, y = homography.apply(H, np.array([[300, 400]]))[0]
    assert abs(x - 2.0) < 1e-6 and abs(y) < 1e-6


def test_marker_belongs_to_smallest_box_containing_it():
    boxes = [(0, 0, 400, 400, 0.9), (100, 100, 200, 300, 0.9)]
    assert marker_owner(boxes, 150, 120) == 1
    assert marker_owner(boxes, 350, 350) == 0
    assert marker_owner(boxes, 500, 500) is None


def test_default_config_loads_and_zones_resolve():
    cfg = load_config()
    assert zone_of_point(cfg, 1, 1) == "A" and zone_of_point(cfg, 7, 1) == "B"
    assert cfg["settings"]["merge_radius_m"] == 0.5
