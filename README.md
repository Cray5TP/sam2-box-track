<p align="center"><img src="assets/hero.png" alt="Boxes in, alpha out. 0.99 IoU on three of four synthetic clips, measured." width="100%"></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-191919?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-338ced?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/tests-18_passing_%2B_1_GPU-00a888?style=flat-square" alt="18 tests passing plus 1 GPU test">
  <img src="https://img.shields.io/badge/measured-0.99_IoU_on_3_of_4_clips-e76624?style=flat-square" alt="measured 0.99 IoU on 3 of 4 clips">
</p>

<h1 align="center">🎭 Draw a box on frame 0, get an alpha mask for every frame.<br>0.99 IoU on three clips, 0.51 on the one with an occluder.</h1>

<h3 align="center">A small wrapper around SAM 2.1 video prediction: video + time range + one or more boxes in, per-frame alpha out (.npz, PNG sequence or matte MP4).<br>Measured against exact ground truth on synthetic clips with moving, scaling, occluded and two objects.</h3>

<br>

<table align="center"><tr>
<td align="center" width="33%"><h2>🎯 0.993 to 0.997</h2><b>IoU on moving, scaling and two-object clips</b><br><sub>mean over 60 frames at 1280x720, worst single frame 0.991</sub></td>
<td align="center" width="33%"><h2>💥 0.512</h2><b>IoU when a pillar covers the object</b><br><sub>the mask fades out over 20 frames and never comes back</sub></td>
<td align="center" width="33%"><h2>💾 693 MiB</h2><b>peak VRAM for SAM 2.1 small</b><br><sub>874 MiB reserved; 4 to 7 fps on a GPU that was shared and busy</sub></td>
</tr></table>

<p align="center"><a href="#-install">🚀 Install</a> · <a href="#-results">📊 Results</a> · <a href="#%EF%B8%8F-how-it-works">⚙️ How it works</a> · <a href="#%EF%B8%8F-limits">⚠️ Limits</a> · <a href="README.ko.md">🇰🇷 한국어</a></p>

<p align="center"><img src="assets/results.png" alt="IoU per frame for the four synthetic clips: three stay near 1.0, the occlusion clip falls to 0 by frame 41" width="100%"></p>

<p align="center"><img src="assets/demo.gif" alt="Four synthetic clips with the ground-truth outline in green and the SAM 2.1 mask in orange; the occlusion clip loses its object" width="70%"></p>

## 🙋 New here?

In video editing, you often need to cut a person or object out of every frame, for example to put a title behind someone or let an object pass in front of text. Drawing that outline frame by frame by hand is called rotoscoping and takes hours. `sam2-box-track` lets you draw just a rectangle around the object in the first frame; an AI model called SAM 2.1 then follows the object through the whole clip and produces a "matte" for every frame, a black-and-white picture where white means "this is the object". It is for video editors and VFX artists. The headline "0.99 IoU" is a score from 0 to 1 for how well the AI's cut-out overlaps the true cut-out: 1.0 is a perfect match. It works almost perfectly on clean, simple objects and fails when something passes in front of the object, and this README shows that failure openly.

### 📖 Words used here

- **SAM 2 / SAM 2.1**: "Segment Anything Model 2", a free AI model from Meta that can outline any object in a picture or video.
- **Box / prompt**: the rectangle you draw around the object to tell the AI what to follow. Here a box is given as fractions of the frame (0 to 1).
- **Alpha / matte**: a picture in which each dot says how much of the object is there (0 to 1). Editors use it as a cut-out.
- **Rotoscoping / compositing**: drawing outlines frame by frame by hand; combining several image layers into one.
- **Mask**: a shape that marks which dots belong to the object.
- **IoU (intersection over union)**: how much two shapes overlap, divided by the total area they cover together. 1.0 is identical, 0 means no overlap.
- **Ground truth / synthetic clip**: the exactly known right answer, available because the test videos were drawn by code.
- **Occlusion / occluder**: when something passes in front of the object and hides it.
- **Propagate**: spread the object from the prompted frame forward and backward through the clip.
- **Hole filling**: filling gaps inside the mask, for example a scarf the AI treated as a separate thing.
- **Checkpoint / weights**: the file that holds the trained AI model. It is not included and must be downloaded.
- **GPU / VRAM / CUDA / fp16 / device**: the graphics card, its memory, the technology that lets Python use it, a lower-precision way of calculating that is faster, and which processor does the work.
- **PyTorch / torch**: the free Python library the AI model runs on.
- **ffmpeg / H.264 / MP4 / PNG sequence**: a free video tool, a common video compression, a video file type, and a folder of numbered pictures.
- **.npz / float16 / float32**: a file for saving number arrays, and two ways of storing decimal numbers (smaller or bigger).
- **fps / MiB / GiB**: pictures per second, and sizes of data (a MiB is about a million bytes).
- **Sensor noise / sigma**: random grain added to the test videos to imitate a camera; sigma is how strong it is.
- **Median / warm-up**: the middle of several runs; a practice run that is not counted.
- **CLI / env variable**: a program run by typing a command, and a setting stored by the system (here the checkpoint location).
- **pip / pytest**: Python's installer and its automatic test runner.

## Before → After

<p align="center"><img src="assets/before-after.png" alt="Before and after" width="100%"></p>

Left: four synthetic clips at frame 20 with only the frame-0 box (white). Right: the same frames with the real SAM 2.1 masks (orange) against exact ground truth (green), taken from the committed `assets/demo.gif`. Made with `python analysis/before_after.py` (the SAM 2.1 weights were not re-run on this CPU-only machine).

## 🤔 Why

For a title behind a person, an object passing in front of text or a cut-out, you need a clean per-frame alpha, not a keyframed rotoscope. SAM 2.1 does the hard part; this repo is the glue around it that I use in my own edits: cut a time range out of a video, put one box per object on the first frame, propagate forwards and backwards, merge the objects, fill interior holes, and write the result in a form an editor or compositor can read. It also ships a synthetic benchmark with exact ground truth, so you can see where the tracker holds and where it does not before trusting it on a shot.

| Piece | What it does |
|---|---|
| `track` / `track_frames` | decode a time range with ffmpeg, run the SAM 2.1 video predictor, return `N x H x W` float alpha |
| `parse_box`, `frame_span` | validate `x0,y0,x1,y1` fractions; seconds to (first frame, count) |
| `fill_holes` | fills interior holes (a scarf or strap that SAM treats as another object); outer contour untouched |
| `save_npz`, `export_png`, `export_matte_mp4` | `.npz` (float16 alpha + fps), 8-bit PNG per frame, grayscale H.264 matte |
| `synth.make_scene` | the benchmark clips with exact masks (moving, scaling, occlusion, two) |

## 🚀 Install

<p align="center"><img src="assets/terminal.gif" alt="Generating a synthetic clip, tracking it with two boxes, writing PNG and matte MP4, and running pytest" width="88%"></p>

```sh
git clone https://github.com/Cray5TP/sam2-box-track
cd sam2-box-track
pip install -r requirements.txt            # numpy + opencv-python (ffmpeg must be on PATH)
pip install torch                          # then SAM 2, see https://github.com/facebookresearch/sam2#installation
# download a checkpoint (Apache-2.0, not bundled): https://github.com/facebookresearch/sam2#download-checkpoints
export SAM2_CKPT=/path/to/sam2.1_hiera_small.pt     # or pass --ckpt; keep the official file name
```

```sh
# 2.0 s starting at 29.2 s, two objects, boxes are x0,y0,x1,y1 as fractions of the frame
python -m sam2_box_track.track clip.mp4 29.2 2.0 out.npz --box 0.22,0.02,0.52,0.92 --box 0.52,0.08,0.80,0.92 \
       --png frames/ --matte matte.mp4
```

```python
from sam2_box_track import load_predictor, read_frames, track_frames, fill_holes, load_npz

pred, dev = load_predictor("sam2.1_hiera_small.pt")           # load once, reuse for many clips
frames = read_frames("clip.mp4", start=29.2, dur=2.0, size=(1280, 720), fps=30)
alpha = fill_holes(track_frames(frames, [(0.22, 0.02, 0.52, 0.92)], pred, dev))   # N x H x W, 0..1
alpha, fps = load_npz("out.npz")                              # or read what the CLI wrote
```

`--device cpu` (or `SAM2_DEVICE=cpu`) works but is slow. `--size` is the working resolution (default 1280x720, cover-cropped); the masks come back at that size.

## 📊 Results

All numbers come from `python analysis/bench.py` (raw output: [analysis/results.json](analysis/results.json)) and `python analysis/profile_stages.py` ([analysis/profile.json](analysis/profile.json)). Footage is **synthetic**: a smooth textured background with sensor noise (sigma 3) and striped filled shapes, 60 frames per clip, so the true mask of every frame is exact.

| Clip | What happens | Mean IoU (1280x720) | Worst frame | Mean IoU (640x360) |
|---|---|--:|--:|--:|
| moving | ellipse crosses the frame while rotating a full turn | 0.997 | 0.995 | 0.996 |
| scaling | rotated box grows to 1.9x and shrinks back | 0.996 | 0.994 | 0.995 |
| occlusion | triangle passes behind a narrow pillar (hidden pixels are not ground truth) | **0.512** | **0.000** | 0.509 |
| two | an ellipse and a triangle cross; two boxes, masks merged | 0.993 | 0.991 | 0.986 |

IoU is computed on `alpha > 0.5` against the ground-truth mask. Boxes are the exact frame-0 bounding boxes, and each object also gets one positive point in the upper part of its box.

**How to read the numbers.** IoU: 1.0 is a perfect match, above about 0.9 is a cut-out that most editors would accept without touching, and below about 0.5 means the mask is wrong enough to redo (the occlusion clip, 0.512 on average, is 0 from frame 41 on). The "worst frame" column matters as much as the mean, because one bad frame flickers in the final video. Frames per second: higher is faster, but the speed here was measured on a busy, shared graphics card, so it is a lower bound. VRAM: how much graphics-card memory is needed; about 0.7 GiB is small enough for most cards.

<table><tr>
<td width="50%"><img src="assets/iou_bars.png" alt="Fig. 1 mean IoU per clip at two resolutions"><br><sub><b>Fig. 1</b> Mean IoU per clip. Going from 640x360 to 1280x720 changes it by at most 0.007.</sub></td>
<td width="50%"><img src="assets/speed.png" alt="Fig. 2 time per clip and fps"><br><sub><b>Fig. 2</b> Time per 60-frame clip at 1280x720. 4.1 to 7.0 fps for propagation on a busy, shared GPU: a lower bound, not a speed claim.</sub></td>
</tr><tr>
<td><img src="assets/worst.png" alt="Fig. 3 worst frame of each clip"><br><sub><b>Fig. 3</b> The worst frame of each clip (green = ground truth, orange = mask). In the occlusion clip the object is fully visible again and the mask is gone.</sub></td>
<td><img src="assets/results.png" alt="Fig. 4 IoU per frame"><br><sub><b>Fig. 4</b> IoU per frame, 1280x720. The occlusion IoU starts falling at frame 22 and is 0 from frame 41.</sub></td>
</tr></table>

What the numbers say, without spin:

- **Clean objects are nearly perfect.** Three of four clips are above 0.99 on every frame at 1280x720, through rotation, a 1.9x scale change and two crossing objects. That is the easy case: flat high-contrast shapes on a blurry background.
- **Occlusion breaks it, and it does not recover.** As the triangle slips behind the pillar the mask shrinks (IoU 0.99 at frame 21, 0.53 at frame 30) and is empty from frame 41, although the object is fully visible again on the right side of the pillar. A real shot with a person walking behind a pole would need a second prompt (a new box on a later frame, `at=`), and this repo does not detect the loss for you.
- **Hole filling changed nothing here** (identical IoU to four decimals). The synthetic shapes have no interior holes, so this does not say whether it helps on real footage.
- **Resolution barely matters for quality** on these clips; SAM 2 resizes internally to 1024 px.
- **Speed is not established.** The GPU was at about 97 to 100 percent use by another program and about 11.7 of 12.3 GiB of its memory was already taken before this process started, so the 1.9 to 4.3 fps end to end (JPEG write + init + propagation, 60 frames) and 4.1 to 7.0 fps propagation-only are lower bounds. On an idle card expect much more; I did not measure that.

Measured on one PC: RTX 4070 SUPER (12 GB, shared as above), Python 3.12, PyTorch 2.11 (CUDA 12.8), OpenCV 5.0, SAM 2.1 `hiera_small`, fp16 autocast, 2026-12-14. fps = median of 3 runs after a warm-up run, model already loaded.

## ⚙️ How it works

1. `read_frames` calls ffmpeg for `-ss start -t dur`, resamples to `fps` and cover-crops to `size`.
2. Frames are written as numbered JPEGs into a temporary folder (SAM 2's video input format; removed afterwards).
3. For each box, `add_new_points_or_box` on frame `at` (default 0) with the box and one positive point inside its upper part.
4. The predictor propagates forward, then backward, from `at`; per frame the sigmoid of each object's logits is merged with `max`.
5. `fill_holes` fills the interior of each thresholded contour (outer edge and soft alpha edge are kept), then the result is saved.

```sh
python -m pytest -q tests                  # 18 tests, offline, no torch/SAM 2 needed; the model test is skipped without SAM2_CKPT
SAM2_CKPT=sam2.1_hiera_small.pt python -m pytest -q tests      # 19 tests incl. one real tracking run (needs GPU + sam2)
SAM2_CKPT=sam2.1_hiera_small.pt python analysis/bench.py       # about 20 min on a shared GPU, much less on an idle one
python analysis/profile_stages.py && python analysis/make_demo.py && python assets/src/render.py   # figures need playwright
```

## ⚠️ Limits

- **Synthetic footage only.** I measured no real video. Flat shapes on a smooth background are the easy case for SAM 2; hair, motion blur, thin parts, lookalike objects and camera cuts are not covered.
- **Occlusion is a failure here**, see Results. The tracker returns an empty mask and carries on; you have to notice and re-prompt on a later frame.
- **Boxes come from you.** The benchmark uses the exact ground-truth boxes, so a sloppy box will do worse than these numbers.
- **Speed and VRAM are from one shared GPU** (see above); speed is a lower bound. One model size (small) only; tiny, base+ and large are selected by the checkpoint file name but not measured.
- **No weights bundled.** You download SAM 2.1 yourself; see [CREDITS.md](CREDITS.md). The hole filling rewrites the post-processing that the sam2 build here had skipped (its compiled extension did not import), so results with a fully built sam2 may differ slightly.
- Masks for all frames are held in memory as float32 (1280x720 x 600 frames is about 2 GB); cut long shots into pieces.

## ⭐ If this helped

Star the repo, and open an issue with a clip where it slips.

## 📄 License

MIT. SAM 2 is Apache-2.0 by Meta and is not bundled; see [CREDITS.md](CREDITS.md).
