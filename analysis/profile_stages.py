"""Where the time goes: JPEG write, init_state (decode + resize + image-feature setup) and propagation, per scene at 1280x720.
    SAM2_CKPT=sam2.1_hiera_small.pt python analysis/profile_stages.py   -> analysis/profile.json"""
import json, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sam2_box_track import load_predictor, track_frames
from sam2_box_track.synth import SCENES, make_scene

pred, dev = load_predictor()
fr, _, bx = make_scene("moving", 60, (640, 360)); track_frames(fr, bx, pred, dev)      # warm-up
gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
out = {"frames": 60, "size": "1280x720", "gpu_util_pct_and_vram_used_mib_before": gpu, "scenes": {}}
for sc in SCENES:
    fr, _, bx = make_scene(sc, 60, (1280, 720)); T = {}
    track_frames(fr, bx, pred, dev, timings=T)
    out["scenes"][sc] = {k: round(v, 2) for k, v in T.items()} | {"propagate_fps": round(60 / T["propagate"], 2)}
    print(sc, out["scenes"][sc], flush=True)
(HERE / "profile.json").write_text(json.dumps(out, indent=1))
