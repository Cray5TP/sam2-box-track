"""Builds assets/before-after.png from the repo's own synthetic scenes and the real SAM 2.1 output saved in assets/demo.gif.
Before: frame 20 of each clip with only the box you drew on frame 0 (a static box). After: the same frame from assets/demo.gif
(SAM 2.1 mask in orange, exact ground truth in green), produced by analysis/make_demo.py from out/alpha_*.npz.
SAM 2.1 weights are not needed here; the after panel is read from the committed GIF. Run: python analysis/before_after.py"""
import pathlib, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sam2_box_track.synth import SCENES, make_scene

def compose(before, after, cap_b, cap_a, out, W=1600, pad=30):
    """Two labelled panels (Before / After) with a wrapped caption under each, dark background."""
    pw = (W - 3 * pad) // 2
    f = lambda s: ImageFont.load_default(s)
    def wrap(t, font):
        lines, cur = [], ""
        for w in t.split():
            if font.getlength((cur + " " + w).strip()) > pw: lines.append(cur); cur = w
            else: cur = (cur + " " + w).strip()
        return "\n".join(lines + [cur])
    ims = []
    for im in (before, after):
        im = im.convert("RGB"); ims.append(im.resize((pw, round(im.height * pw / im.width)), Image.Resampling.LANCZOS))
    ph = max(i.height for i in ims)
    caps = [wrap(c, f(22)) for c in (cap_b, cap_a)]
    ch = max(c.count("\n") + 1 for c in caps) * 30
    can = Image.new("RGB", (W, pad + 56 + ph + 18 + ch + pad), (28, 30, 34)); d = ImageDraw.Draw(can)
    for i, (im, label, cap) in enumerate(zip(ims, ("Before", "After"), caps)):
        x = pad + i * (pw + pad)
        d.text((x, pad), label, font=f(34), fill=(240, 240, 240))
        can.paste(im, (x, pad + 56))
        d.multiline_text((x, pad + 56 + ph + 18), cap, font=f(22), fill=(175, 180, 190), spacing=6)
    can.save(out)


I, SIZE = 20, (400, 225)                                  # same frame index and cell size as make_demo.py
cells = []
for sc in SCENES:
    fr, gt, boxes = make_scene(sc, 60, (640, 360))
    c = cv2.resize(fr[I], SIZE, interpolation=cv2.INTER_AREA)
    for x0, y0, x1, y1 in boxes:                          # the box given on frame 0, left where it was
        cv2.rectangle(c, (int(x0 * SIZE[0]), int(y0 * SIZE[1])), (int(x1 * SIZE[0]), int(y1 * SIZE[1])), (240, 240, 240), 2)
    cv2.putText(c, sc, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    cells.append(c)
before = Image.fromarray(cv2.cvtColor(np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])]), cv2.COLOR_BGR2RGB))
gif = Image.open(ROOT / "assets" / "demo.gif"); gif.seek(I // 2)      # the GIF keeps every 2nd frame
compose(before, gif.convert("RGB"),
        "Four synthetic clips, frame 20: only the box drawn on frame 0 (white). The objects have moved or grown out of it.",
        "Same frames, real SAM 2.1 output from the GIF: orange = predicted mask, green outline = exact ground truth (written by analysis/make_demo.py).",
        ROOT / "assets" / "before-after.png")
