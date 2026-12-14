"""Synthetic clips with exact ground-truth masks: moving, scaling, partial occlusion, two objects.

    python -m sam2_box_track.synth two clip.mp4      # writes the clip and prints the --box arguments
"""
from __future__ import annotations

import sys

import cv2
import numpy as np

SCENES = ("moving", "scaling", "occlusion", "two")


def _background(w, h, rng):
    low = cv2.resize(rng.random((6, 8, 3), np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    bg = 70 + 90 * low
    yy, xx = np.mgrid[0:h, 0:w]
    bg += 10 * np.sin((xx + 2 * yy) / 17.0)[..., None]             # fine texture so the background is not flat
    return bg


def _shape_mask(kind, w, h, cx, cy, rx, ry, ang):
    m = np.zeros((h, w), np.uint8)
    if kind == "ellipse":
        cv2.ellipse(m, (round(cx), round(cy)), (max(1, round(rx)), max(1, round(ry))), ang, 0, 360, 1, -1)
    else:
        pts = {"box": [(-1, -1), (1, -1), (1, 1), (-1, 1)], "tri": [(0, -1), (1, 1), (-1, 1)]}[kind]
        a = np.deg2rad(ang)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p = (np.array(pts, np.float32) * [rx, ry]) @ R.T + [cx, cy]
        cv2.fillConvexPoly(m, np.round(p).astype(np.int32), 1)
    return m.astype(bool)


def _paint(img, m, color, w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    stripe = (((xx + yy) // 14) % 2)[..., None] * 38                # stripes give SAM something to see inside the object
    img[m] = (np.array(color, np.float32) + stripe)[m]


def make_scene(name: str, n: int = 60, size=(640, 360), seed: int = 0):
    """Returns frames (n,h,w,3 uint8 BGR), gt (n,h,w bool; union of visible object pixels), boxes (fractions, from frame 0)."""
    w, h = size
    rng = np.random.default_rng(seed)
    bg = _background(w, h, rng)
    t = np.linspace(0, 1, n)
    objs = []                                                       # (kind, color, cx(t), cy(t), rx(t), ry(t), ang(t))
    pillar = None
    if name == "moving":
        objs.append(("ellipse", (40, 120, 235), 0.2 * w + 0.6 * w * t, 0.3 * h + 0.35 * h * t, 0.11 * w + 0 * t, 0.16 * h + 0 * t, 360 * t))
    elif name == "scaling":
        s = 1 + 0.9 * np.sin(np.pi * t)
        objs.append(("box", (170, 150, 20), 0.5 * w + 0.08 * w * t, 0.5 * h + 0 * t, 0.09 * w * s, 0.12 * h * s, 40 * t))
    elif name == "occlusion":
        objs.append(("tri", (170, 40, 190), 0.18 * w + 0.64 * w * t, 0.52 * h + 0 * t, 0.15 * w + 0 * t, 0.22 * h + 0 * t, 0 * t))
        pillar = (round(0.47 * w), 0, round(0.55 * w), h)           # static pillar in front, narrower than the object
    elif name == "two":
        objs.append(("ellipse", (30, 200, 230), 0.15 * w + 0.7 * w * t, 0.3 * h + 0.35 * h * t, 0.09 * w + 0 * t, 0.13 * h + 0 * t, 25 * t))
        objs.append(("tri", (200, 90, 30), 0.85 * w - 0.7 * w * t, 0.3 * h + 0.35 * h * t, 0.08 * w + 0 * t, 0.14 * h + 0 * t, 180 * t))
    else:
        raise ValueError(f"unknown scene {name!r}; choose from {SCENES}")
    noise = rng.normal(0, 3, (n, h, w, 3)).astype(np.float32)
    frames = np.empty((n, h, w, 3), np.uint8)
    gt = np.zeros((n, h, w), bool)
    for i in range(n):
        img = bg.copy()
        for kind, col, cx, cy, rx, ry, ang in objs:
            m = _shape_mask(kind, w, h, cx[i], cy[i], rx[i], ry[i], ang[i])
            _paint(img, m, col, w, h)
            gt[i] |= m
        if pillar:
            x0, y0, x1, y1 = pillar
            img[y0:y1, x0:x1] = 120 + 20 * np.sin(np.arange(y0, y1) / 9.0)[:, None, None]
            gt[i, y0:y1, x0:x1] = False                              # hidden pixels are not part of the ground truth
        frames[i] = np.clip(img + noise[i], 0, 255).astype(np.uint8)
    boxes = []
    for kind, col, cx, cy, rx, ry, ang in objs:                      # one box per object, from its own frame-0 mask
        x, y, bw, bh = cv2.boundingRect(_shape_mask(kind, w, h, cx[0], cy[0], rx[0], ry[0], ang[0]).astype(np.uint8))
        boxes.append((x / w, y / h, (x + bw) / w, (y + bh) / h))
    return frames, gt, boxes


def iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-frame IoU of two N x H x W boolean arrays."""
    inter = (pred & gt).sum(axis=(1, 2)); union = (pred | gt).sum(axis=(1, 2))
    return inter / np.maximum(union, 1)


def write_video(frames: np.ndarray, path: str, fps: int = 30) -> None:
    h, w = frames.shape[1:3]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


if __name__ == "__main__":
    scene, out = sys.argv[1:3]
    fr, _, boxes = make_scene(scene)
    write_video(fr, out)
    print(out, "-", " ".join("--box " + ",".join(f"{v:.3f}" for v in b) for b in boxes))
