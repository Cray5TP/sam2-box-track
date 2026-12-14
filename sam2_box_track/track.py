"""Box-prompted video masks with SAM 2.1.

    python -m sam2_box_track.track clip.mp4 2.0 5.0 out.npz --box 0.22,0.02,0.52,0.92 --ckpt sam2.1_hiera_small.pt

Boxes are fractions of the frame (x0,y0,x1,y1, 0..1), given on the first frame of the time range.
Each box is tracked as its own object and the masks are merged (max). The .npz holds
alpha = frames x H x W float16 (0..1) and fps.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

# checkpoint name fragment -> SAM 2.1 config shipped with the sam2 package
CONFIGS = {"hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml", "hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
           "hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml", "hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml"}


def parse_box(s: str) -> tuple[float, float, float, float]:
    """'x0,y0,x1,y1' (fractions of the frame) -> tuple, validated."""
    b = tuple(float(v) for v in s.split(","))
    if len(b) != 4 or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
        raise ValueError(f"box must be x0,y0,x1,y1 in 0..1 with x0<x1 and y0<y1, got {s!r}")
    return b


def frame_span(start: float, dur: float, fps: float) -> tuple[int, int]:
    """Time range in seconds -> (first frame index, frame count) at the given fps."""
    if start < 0 or dur <= 0 or fps <= 0:
        raise ValueError("need start >= 0, dur > 0, fps > 0")
    return round(start * fps), max(1, round(dur * fps))


def read_frames(src: str, start: float, dur: float, size=(1280, 720), fps: int = 30) -> np.ndarray:
    """Decode a time range with ffmpeg, resampled to fps and cover-cropped to size. Returns N x H x W x 3 BGR."""
    w, h = size
    vf = f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", src, "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def resolve_ckpt(ckpt: str | None) -> str:
    ckpt = ckpt or os.environ.get("SAM2_CKPT")
    if not ckpt or not os.path.isfile(ckpt):
        raise FileNotFoundError("SAM 2.1 checkpoint not found: pass --ckpt or set SAM2_CKPT "
                                "(download: https://github.com/facebookresearch/sam2#download-checkpoints)")
    return ckpt


def load_predictor(ckpt: str | None = None, device: str | None = None):
    """Build the SAM 2.1 video predictor. Returns (predictor, device)."""
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    ckpt = resolve_ckpt(ckpt)
    cfg = next((c for k, c in CONFIGS.items() if k in os.path.basename(ckpt)), None)
    if cfg is None:
        raise ValueError(f"cannot infer the model size from {ckpt!r}; keep the official file name (sam2.1_hiera_small.pt ...)")
    device = device or os.environ.get("SAM2_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    return build_sam2_video_predictor(cfg, ckpt, device=device), device


def track_frames(frames: np.ndarray, boxes, pred=None, device: str = "cuda", at: int = 0, ckpt: str | None = None,
                 timings: dict | None = None) -> np.ndarray:
    """Propagate boxes drawn on frame `at` through all frames (forward and backward). Returns N x H x W float32 alpha.
    If `timings` is a dict it receives seconds for the stages: jpeg, init, propagate."""
    import time
    import torch
    T = timings if timings is not None else {}
    t0 = time.perf_counter()
    if pred is None:
        pred, device = load_predictor(ckpt)
    n, h, w = frames.shape[:3]
    tmp = tempfile.mkdtemp(prefix="sam2_")
    try:
        for i, f in enumerate(frames):                      # SAM 2 video input = a folder of numbered JPEGs
            cv2.imwrite(os.path.join(tmp, f"{i:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        T["jpeg"] = time.perf_counter() - t0; t0 = time.perf_counter()
        out = np.zeros((n, h, w), np.float32)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            st = pred.init_state(video_path=tmp, offload_video_to_cpu=True)
            T["init"] = time.perf_counter() - t0; t0 = time.perf_counter()
            for k, (x0, y0, x1, y1) in enumerate(boxes, 1):
                box = np.float32([x0 * w, y0 * h, x1 * w, y1 * h])
                mid = np.float32([[(x0 + x1) / 2 * w, (y0 + 0.4 * (y1 - y0)) * h]])   # one point inside the box, upper part
                pred.add_new_points_or_box(st, frame_idx=at, obj_id=k, box=box, points=mid, labels=np.int32([1]))
            for rev in (False, True):
                for fi, _, logits in pred.propagate_in_video(st, start_frame_idx=at, reverse=rev):
                    out[fi] = np.maximum(out[fi], torch.sigmoid(logits[:, 0].float()).max(0).values.cpu().numpy())
            if device == "cuda":
                torch.cuda.synchronize()
            T["propagate"] = time.perf_counter() - t0
            pred.reset_state(st)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def track(src: str, start: float, dur: float, boxes, size=(1280, 720), fps: int = 30, at: int = 0,
          ckpt: str | None = None, device: str | None = None) -> np.ndarray:
    pred, device = load_predictor(ckpt, device)
    return track_frames(read_frames(src, start, dur, size, fps), boxes, pred, device, at)


def fill_holes(alpha: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """Fill interior holes (a scarf or bag strap that SAM treats as another object). Outer contour and soft edges stay."""
    out = np.empty(alpha.shape, np.float32)
    for i, a in enumerate(alpha.astype(np.float32)):
        solid = np.zeros(a.shape, np.uint8)
        cs, _ = cv2.findContours((a > thresh).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(solid, cs, -1, 1, -1)
        out[i] = np.maximum(a, solid)
    return out


def save_npz(path: str, alpha: np.ndarray, fps: int) -> None:
    np.savez_compressed(path, alpha=alpha.astype(np.float16), fps=fps)


def load_npz(path: str) -> tuple[np.ndarray, int]:
    z = np.load(path)
    return z["alpha"], int(z["fps"])


def export_png(alpha: np.ndarray, folder: str) -> None:
    """One 8-bit grayscale PNG per frame (000000.png ...): white = object."""
    os.makedirs(folder, exist_ok=True)
    for i, a in enumerate(alpha.astype(np.float32)):
        cv2.imwrite(os.path.join(folder, f"{i:06d}.png"), np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))


def export_matte_mp4(alpha: np.ndarray, path: str, fps: int = 30) -> None:
    """Grayscale matte video (white = object), H.264 via ffmpeg when available, else OpenCV mp4v."""
    n, h, w = alpha.shape
    g = np.clip(alpha.astype(np.float32) * 255 + 0.5, 0, 255).astype(np.uint8)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps),
                        "-i", "-", "-vf", "format=yuv420p", "-c:v", "libx264", "-crf", "14", path], input=g.tobytes(), check=True)
        return
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for a in g:
        vw.write(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR))
    vw.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("start", type=float, help="seconds"); ap.add_argument("dur", type=float, help="seconds"); ap.add_argument("out", help=".npz")
    ap.add_argument("--box", action="append", required=True, help="x0,y0,x1,y1 as 0..1 fractions; repeat for several objects")
    ap.add_argument("--size", default="1280x720"); ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--ckpt", help="SAM 2.1 .pt file (or env SAM2_CKPT)"); ap.add_argument("--device", help="cuda or cpu (or env SAM2_DEVICE)")
    ap.add_argument("--no-fill", action="store_true", help="skip interior hole filling")
    ap.add_argument("--png", help="also write a PNG alpha sequence into this folder"); ap.add_argument("--matte", help="also write a grayscale matte .mp4")
    a = ap.parse_args()
    boxes = [parse_box(b) for b in a.box]
    w, h = (int(v) for v in a.size.split("x"))
    alpha = track(a.src, a.start, a.dur, boxes, (w, h), a.fps, ckpt=a.ckpt, device=a.device)
    if not a.no_fill:
        alpha = fill_holes(alpha)
    save_npz(a.out, alpha, a.fps)
    if a.png:
        export_png(alpha, a.png)
    if a.matte:
        export_matte_mp4(alpha, a.matte, a.fps)
    print(a.out, "frames", len(alpha), "covered area % (once per second):", [round(float(c) * 100, 1) for c in (alpha > 0.5).mean(axis=(1, 2))[::a.fps]])


if __name__ == "__main__":
    main()
