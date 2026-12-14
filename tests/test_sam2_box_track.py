import importlib.util
import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sam2_box_track import (export_matte_mp4, export_png, fill_holes, frame_span, load_npz, parse_box, save_npz)
from sam2_box_track.synth import SCENES, iou, make_scene
from sam2_box_track.track import resolve_ckpt

HAS_SAM2 = importlib.util.find_spec("sam2") is not None and importlib.util.find_spec("torch") is not None
CKPT = os.environ.get("SAM2_CKPT")


def test_parse_box_ok():
    assert parse_box("0.1,0.2,0.5,0.9") == (0.1, 0.2, 0.5, 0.9)


@pytest.mark.parametrize("bad", ["0.1,0.2,0.5", "0.5,0.2,0.1,0.9", "0.1,0.9,0.5,0.2", "-0.1,0,0.5,0.5", "0,0,1.2,0.5", "a,b,c,d"])
def test_parse_box_rejects(bad):
    with pytest.raises(ValueError):
        parse_box(bad)


def test_frame_span():
    assert frame_span(29.2, 5.6, 30) == (876, 168)
    assert frame_span(0, 0.01, 30) == (0, 1)               # never an empty range
    with pytest.raises(ValueError):
        frame_span(1, 0, 30)


def test_npz_roundtrip(tmp_path):
    a = np.random.default_rng(0).random((3, 8, 10)).astype(np.float32)
    save_npz(str(tmp_path / "a.npz"), a, 24)
    b, fps = load_npz(str(tmp_path / "a.npz"))
    assert fps == 24 and b.shape == a.shape and b.dtype == np.float16 and np.abs(a - b).max() < 1e-3


def test_png_export(tmp_path):
    import cv2
    a = np.zeros((2, 6, 7), np.float32); a[1, 2:4, 2:4] = 1; a[0, 0, 0] = 0.5
    export_png(a, str(tmp_path / "p"))
    assert sorted(os.listdir(tmp_path / "p")) == ["000000.png", "000001.png"]
    p1 = cv2.imread(str(tmp_path / "p" / "000001.png"), cv2.IMREAD_UNCHANGED)
    assert p1.shape == (6, 7) and p1[2, 2] == 255 and p1[0, 0] == 0
    assert cv2.imread(str(tmp_path / "p" / "000000.png"), cv2.IMREAD_UNCHANGED)[0, 0] == 128


def test_matte_mp4(tmp_path):
    import cv2
    a = np.zeros((5, 64, 96), np.float32); a[:, 16:48, 24:72] = 1
    export_matte_mp4(a, str(tmp_path / "m.mp4"), 10)
    cap = cv2.VideoCapture(str(tmp_path / "m.mp4"))
    ok, fr = cap.read()
    assert ok and fr.shape[:2] == (64, 96) and fr[32, 48].mean() > 200 and fr[2, 2].mean() < 40


def test_fill_holes():
    a = np.zeros((1, 40, 40), np.float32); a[0, 5:35, 5:35] = 1; a[0, 15:25, 15:25] = 0
    f = fill_holes(a)
    assert f[0, 20, 20] == 1 and f[0, 2, 2] == 0           # hole filled, outside untouched


@pytest.mark.parametrize("scene", SCENES)
def test_synth_ground_truth(scene):
    fr, gt, boxes = make_scene(scene, n=12, size=(320, 180))
    assert fr.shape == (12, 180, 320, 3) and gt.shape == (12, 180, 320)
    assert gt.any(axis=(1, 2)).all() and len(boxes) == (2 if scene == "two" else 1)
    assert all(parse_box(",".join(map(str, b))) for b in boxes)
    a, b, c = (iou(gt, gt)[0], iou(gt, np.zeros_like(gt))[0], iou(gt, ~gt)[0])
    assert a == 1 and b == 0 and c == 0


def test_occlusion_gt_excludes_pillar():
    fr, gt, _ = make_scene("occlusion", n=30, size=(320, 180))
    assert not gt[:, :, 152:175].any()                      # pillar columns are never ground truth


def test_missing_checkpoint(monkeypatch):
    monkeypatch.delenv("SAM2_CKPT", raising=False)
    with pytest.raises(FileNotFoundError):
        resolve_ckpt(None)


@pytest.mark.skipif(not (HAS_SAM2 and CKPT and os.path.isfile(CKPT)), reason="needs sam2, torch and SAM2_CKPT")
def test_model_tracks_moving_object():
    from sam2_box_track import load_predictor, track_frames
    fr, gt, boxes = make_scene("moving", n=20, size=(640, 360))
    pred, dev = load_predictor(CKPT)
    alpha = track_frames(fr, boxes, pred, dev)
    assert alpha.shape == gt.shape and iou(alpha > 0.5, gt).mean() > 0.8
