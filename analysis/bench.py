"""Benchmark SAM 2.1 box tracking on synthetic clips with exact ground truth.

    SAM2_CKPT=sam2.1_hiera_small.pt python analysis/bench.py            # writes analysis/results.json (~1-2 min on a GPU)

Per scene and resolution: mean/min IoU per frame (with and without hole filling), frames per second of
track_frames() (JPEG write + init_state + propagation, model already loaded; median of REPS) and peak VRAM.
"""
import json, pathlib, platform, subprocess, sys, time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cv2
from sam2_box_track import fill_holes, load_predictor, track_frames
from sam2_box_track.synth import SCENES, iou, make_scene

SIZES = [(640, 360), (1280, 720)]
N, REPS = 60, 3


def smi():
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
    return {"gpu": q[0], "other_processes_vram_mib_before": int(q[1]), "total_vram_mib": int(q[2])}


def main():
    pred, dev = load_predictor()
    R = {"date": time.strftime("%Y-%m-%d"), "python": platform.python_version(), "torch": torch.__version__, "opencv": cv2.__version__,
         "device": dev, "frames_per_clip": N, "reps": REPS, "model": "sam2.1_hiera_small", **smi(), "runs": {}}
    (HERE.parent / "out").mkdir(exist_ok=True)
    first = make_scene("moving", N, SIZES[0])
    track_frames(first[0], first[2], pred, dev)                       # warm-up (cuDNN autotune, allocator)
    for size in SIZES:
        for sc in SCENES:
            fr, gt, boxes = make_scene(sc, N, size)
            times = []
            torch.cuda.reset_peak_memory_stats()
            for _ in range(REPS):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                a = track_frames(fr, boxes, pred, dev)
                torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
            raw, filled = iou(a > 0.5, gt), iou(fill_holes(a) > 0.5, gt)
            R["runs"][f"{size[0]}x{size[1]}/{sc}"] = {
                "iou_per_frame": [round(float(v), 4) for v in raw], "iou_per_frame_filled": [round(float(v), 4) for v in filled],
                "mean_iou": round(float(raw.mean()), 4), "min_iou": round(float(raw.min()), 4), "mean_iou_filled": round(float(filled.mean()), 4),
                "fps": round(N / float(np.median(times)), 2), "seconds_median": round(float(np.median(times)), 3),
                "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20), "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)}
            if size == SIZES[0]:
                np.savez_compressed(HERE.parent / "out" / f"alpha_{sc}.npz", alpha=a.astype(np.float16))
            print(size, sc, {k: v for k, v in R["runs"][f"{size[0]}x{size[1]}/{sc}"].items() if "per_frame" not in k}, flush=True)
    for s in SIZES:
        rs = [R["runs"][f"{s[0]}x{s[1]}/{sc}"] for sc in SCENES]
        R.setdefault("summary", {})[f"{s[0]}x{s[1]}"] = {"mean_iou": round(float(np.mean([r["mean_iou"] for r in rs])), 4),
            "mean_iou_filled": round(float(np.mean([r["mean_iou_filled"] for r in rs])), 4),
            "fps_mean": round(float(np.mean([r["fps"] for r in rs])), 2), "peak_vram_allocated_mib": max(r["peak_vram_allocated_mib"] for r in rs),
            "peak_vram_reserved_mib": max(r["peak_vram_reserved_mib"] for r in rs)}
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R["summary"], indent=1))


if __name__ == "__main__":
    main()
