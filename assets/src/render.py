"""Renders assets/hero.png, results.png, iou_bars.png, speed.png from analysis/results.json + profile.json. Needs playwright."""
import json, pathlib
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
A = HERE.parent
R = json.loads((A.parent / "analysis" / "results.json").read_text())
P = json.loads((A.parent / "analysis" / "profile.json").read_text())
RUNS = {k: v for k, v in R["runs"].items() if k.startswith("1280x720/")}
SC = ["moving", "scaling", "occlusion", "two"]
COL = dict(moving="#e76624", scaling="#338ced", occlusion="#d28e05", two="#00a888")
mean = R["summary"]["1280x720"]["mean_iou"]
good = [RUNS[f"1280x720/{s}"]["mean_iou"] for s in SC if s != "occlusion"]
CSS = "<style>.badge{position:absolute;top:22px;right:26px;font:600 12px 'JetBrains Mono';color:#0b0c0e;background:%s;padding:5px 9px;border-radius:6px}" \
      "h2{font:700 26px Inter;letter-spacing:-.02em}.sub{font:400 15px Inter;color:var(--text-secondary);margin-top:6px}</style>"


def page(w, h, body, extra=""):
    return f'<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="common.css">{CSS % "#00a888"}{extra}</head><body><div class="frame" style="width:{w}px;height:{h}px;padding:34px 40px">{body}</div></body></html>'


def line_chart(w, h):
    x0, y0, x1, y1 = 56, 10, w - 20, h - 34
    n = R["frames_per_clip"]
    s = [f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#444"/>']
    for g in (0, .25, .5, .75, 1):
        y = y1 - g * (y1 - y0)
        s.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#2a2a2a"/><text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#9c9c9c" font-family="JetBrains Mono" font-size="12">{g:.2f}</text>')
    for f in range(0, n, 10):
        x = x0 + f / (n - 1) * (x1 - x0)
        s.append(f'<text x="{x:.1f}" y="{y1 + 20}" text-anchor="middle" fill="#9c9c9c" font-family="JetBrains Mono" font-size="12">{f}</text>')
    for sc in SC:
        pts = " ".join(f"{x0 + i / (n - 1) * (x1 - x0):.1f},{y1 - v * (y1 - y0):.1f}" for i, v in enumerate(RUNS[f"1280x720/{sc}"]["iou_per_frame"]))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{COL[sc]}" stroke-width="3" stroke-linejoin="round"/>')
    return f'<svg width="{w}" height="{h}">{"".join(s)}</svg>'


def legend():
    return "".join(f'<span class="chip" style="margin-right:10px"><span class="dot" style="background:{COL[s]}"></span>{s} <small>{RUNS["1280x720/" + s]["mean_iou"]:.3f}</small></span>' for s in SC)


def bars(w, h):
    s, gw = [], (w - 60) / 4
    for g in (0, .5, 1):
        y = h - 40 - g * (h - 70)
        s.append(f'<line x1="50" y1="{y:.1f}" x2="{w}" y2="{y:.1f}" stroke="#2a2a2a"/><text x="42" y="{y + 4:.1f}" text-anchor="end" fill="#9c9c9c" font-family="JetBrains Mono" font-size="12">{g:.1f}</text>')
    for i, sc in enumerate(SC):
        for j, size in enumerate(("640x360", "1280x720")):
            v = R["runs"][f"{size}/{sc}"]["mean_iou"]; bh = v * (h - 70); x = 60 + i * gw + j * 62
            s.append(f'<rect x="{x:.1f}" y="{h - 40 - bh:.1f}" width="54" height="{bh:.1f}" rx="4" fill="{COL[sc]}" opacity="{.55 if j == 0 else 1}"/>'
                     f'<text x="{x + 27:.1f}" y="{h - 46 - bh:.1f}" text-anchor="middle" fill="#efefef" font-family="JetBrains Mono" font-size="13">{v:.3f}</text>')
        s.append(f'<text x="{60 + i * gw + 58:.1f}" y="{h - 16}" text-anchor="middle" fill="#9c9c9c" font-family="JetBrains Mono" font-size="13">{sc}</text>')
    return f'<svg width="{w}" height="{h}">{"".join(s)}</svg>'


def speed(w, h):
    mx = max(P["scenes"][s]["jpeg"] + P["scenes"][s]["init"] + P["scenes"][s]["propagate"] for s in SC)
    s = []
    for i, sc in enumerate(SC):
        p = P["scenes"][sc]; y = 24 + i * 78; sc_w = (w - 250) / mx
        a, b = (p["jpeg"] + p["init"]) * sc_w, p["propagate"] * sc_w
        s.append(f'<text x="0" y="{y + 20}" fill="#efefef" font-family="JetBrains Mono" font-size="15">{sc}</text>'
                 f'<rect x="120" y="{y}" width="{a:.1f}" height="30" rx="4" fill="#6f6f6f"/><rect x="{120 + a:.1f}" y="{y}" width="{b:.1f}" height="30" rx="4" fill="{COL[sc]}"/>'
                 f'<text x="{120 + a + b + 10:.1f}" y="{y + 21}" fill="#efefef" font-family="JetBrains Mono" font-size="14">{p["propagate_fps"]:.1f} fps</text>')
    return f'<svg width="{w}" height="{h}">{"".join(s)}</svg>'


def vram_line():
    return f'{R["summary"]["1280x720"]["peak_vram_allocated_mib"]} MiB peak allocated by this process ({R["summary"]["1280x720"]["peak_vram_reserved_mib"]} MiB reserved)'


OUT = {
 "hero": (1280, 640, None),
 "results": (1280, 640, page(1280, 640, f'<span class="badge">MEASURED · synthetic clips</span><h2>IoU per frame against exact ground truth</h2><div class="sub">SAM 2.1 small, box prompt on frame 0, 1280x720, {R["frames_per_clip"]} frames per clip. The occlusion clip loses the object when it slips behind the pillar and never gets it back.</div><div style="margin:18px 0 6px">{legend()}</div>{line_chart(1200, 400)}<div class="foot" style="margin-top:2px">frame · IoU of mask > 0.5 vs ground truth · {R["date"]}</div>')),
 "iou_bars": (800, 500, page(800, 500, f'<span class="badge">MEASURED</span><h2>Mean IoU per clip, two resolutions</h2><div class="sub">Light = 640x360, solid = 1280x720. Resolution barely matters.</div><div style="margin-top:18px">{bars(720, 340)}</div>')),
 "speed": (800, 500, page(800, 500, f'<span class="badge" style="background:#d28e05">MEASURED · SHARED GPU</span><h2>Time per 60-frame clip at 1280x720</h2><div class="sub">Grey = JPEG write + init_state, colour = propagation. Another program was using the GPU at about 100% and held {R["other_processes_vram_mib_before"]} of {R["total_vram_mib"]} MiB, so these fps are a lower bound.</div><div style="margin-top:22px">{speed(720, 330)}</div><div class="foot">{vram_line()}</div>')),
}
html = (HERE / "hero.html").read_text(encoding="utf-8")
bars_html = "".join(f'<div><div class="row"><span>{s}</span><b>{RUNS["1280x720/" + s]["mean_iou"]:.3f}</b></div><div class="bar" style="background:{COL[s]};width:{RUNS["1280x720/" + s]["mean_iou"] * 100:.0f}%"></div></div>' for s in SC)
for k, v in dict(BEST=f"{min(good):.2f}", MEAN=f"{mean:.2f}", N=R["frames_per_clip"], BARS=bars_html).items():
    html = html.replace(f"@@{k}@@", str(v))
OUT["hero"] = (1280, 640, html)
with sync_playwright() as p:
    b = p.chromium.launch()
    for name, (w, h, doc) in OUT.items():
        tmp = HERE / f"_{name}.html"; tmp.write_text(doc, encoding="utf-8")
        page_ = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
        page_.goto(tmp.as_uri()); page_.wait_for_load_state("networkidle"); page_.evaluate("document.fonts.ready")
        page_.screenshot(path=str(A / f"{name}.png"), clip={"x": 0, "y": 0, "width": w, "height": h}); page_.close(); tmp.unlink()
        print("wrote", name)
    b.close()
