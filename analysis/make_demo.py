"""Builds assets/demo.gif and assets/worst.png from out/alpha_*.npz (written by bench.py, 640x360 runs).
Green outline = exact ground truth, orange fill = SAM 2.1 mask (>0.5). Needs OpenCV and ffmpeg."""
import pathlib, shutil, subprocess, sys, tempfile

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from sam2_box_track import fill_holes
from sam2_box_track.synth import SCENES, iou, make_scene

FFMPEG = shutil.which("ffmpeg") or r"C:\ffmpeg\ffmpeg.exe"


def overlay(frame, pred, gt, label, score):
    o = frame.astype(np.float32)
    o[pred] = o[pred] * 0.45 + np.array([36, 102, 231], np.float32) * 0.55          # BGR orange
    o = o.astype(np.uint8)
    cs, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cs, -1, (60, 220, 60), 2, cv2.LINE_AA)
    cv2.rectangle(o, (0, 0), (o.shape[1], 30), (14, 12, 11), -1)
    cv2.putText(o, f"{label}   IoU {score:.2f}", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    return o


data = {}
for sc in SCENES:
    fr, gt, _ = make_scene(sc, 60, (640, 360))
    a = fill_holes(np.load(ROOT / "out" / f"alpha_{sc}.npz")["alpha"].astype(np.float32)) > 0.5
    data[sc] = (fr, gt, a, iou(a, gt))


def grid(i, size, idx=None):
    cells = []
    for sc in SCENES:
        fr, gt, a, s = data[sc]
        k = i if idx is None else idx[sc]
        c = overlay(fr[k], a[k], gt[k], sc, s[k])
        cells.append(cv2.resize(c, size, interpolation=cv2.INTER_AREA))
    return np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])


worst = {sc: int(np.argmin(data[sc][3])) for sc in SCENES}
cv2.imwrite(str(ROOT / "assets" / "worst.png"), grid(0, (640, 360), worst))
with tempfile.TemporaryDirectory() as tmp:
    for j, i in enumerate(range(0, 60, 2)):                      # every 2nd frame keeps the GIF small (sensor noise does not compress)
        cv2.imwrite(f"{tmp}/f{j:03d}.png", grid(i, (400, 225)))
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "10", "-i", f"{tmp}/f%03d.png",
                    "-vf", "split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                    "-loop", "0", str(ROOT / "assets" / "demo.gif")], check=True)
print("worst frames", worst, "gif KB", (ROOT / "assets" / "demo.gif").stat().st_size // 1024)
