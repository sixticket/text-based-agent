"""Compose Fig. 1 as one SVG page and print it to PDF with headless Chrome.

Inputs: data/*.json|csv (from extract.py) and renders/*.png (+ anchor json) from blender/*.py.
Outputs: out/fig1.html, out/fig1.pdf, out/fig1.svg, out/fig1_600dpi.png
Run: python build.py
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from svgkit import PT, SVG, esc, text_width  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE / "data"
RND = HERE / "renders"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
ASSET = OUT / "assets"
ASSET.mkdir(exist_ok=True)
NUM = json.load(open(D / "numbers.json"))
VERB = json.load(open(D / "verbatim.json"))

# ---------------------------------------------------------------- design tokens
W, H = 183.0, 170.0
INK, INK2, INK3, RULE, FAINT = "#1F2328", "#57606A", "#8C959F", "#D0D7DE", "#EEF1F4"
BOX_W, BOX_R = 0.5, 1.2  # outlined, round-cornered frames on white; no grey fills behind content


def frame_box(x, y, w, h, sw=BOX_W, r=BOX_R, stroke=None):
    svg.rect(x, y, w, h, fill="#FFFFFF", stroke=stroke or INK, sw=sw, r=r)
COL = {"reactor": "#0072B2", "turbine": "#D55E00", "generator": "#009E73"}
RAMP = {
    "reactor": ["#C6DDF0", "#5A9FD4", "#0072B2", "#003A5D"],
    "turbine": ["#F6D3BC", "#EC925A", "#D55E00", "#6B2E00"],
    "generator": ["#C4E9DC", "#57C4A0", "#009E73", "#00503B"],
}
DIVERGE = ["#2166AC", "#6FA8D6", "#F7F7F7", "#E58B6A", "#B2182B"]
F_LABEL, F_TITLE, F_BODY, F_SMALL, F_TICK, F_MONO = 8.0, 7.0, 6.0, 5.5, 5.5, 5.0
LW_AX, LW_THIN = 0.5, 0.35
MONO = "Menlo"
LH_MONO = 2.05  # mm line pitch for 5 pt mono


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def ramp(name_or_list, t):
    cols = RAMP[name_or_list] if isinstance(name_or_list, str) else name_or_list
    t = float(np.clip(t, 0, 1))
    seg = t * (len(cols) - 1)
    i = min(int(seg), len(cols) - 2)
    f = seg - i
    c = (1 - f) * hex2rgb(cols[i]) + f * hex2rgb(cols[i + 1])
    return "#%02X%02X%02X" % tuple(int(round(v)) for v in c)


svg = SVG(W, H)


# ---------------------------------------------------------------- helpers
def panel_title(x, y, letter, title):
    svg.text(x, y, letter, size=F_LABEL, weight="bold")
    svg.text(x + 4.3, y, title, size=F_TITLE, weight="bold")


class Axes:
    def __init__(self, x, y, w, h, xlim, ylim):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.xlim, self.ylim = xlim, ylim

    def X(self, v):
        return self.x + (np.asarray(v, float) - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def Y(self, v):
        return self.y + self.h - (np.asarray(v, float) - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def frame(self, xticks, yticks, xlabels=None, ylabels=None, xlabel=None, ylabel=None, left=True, bottom=True,
              ylabel_dx=None, tick=1.0):
        if left:
            svg.line(self.x, self.y, self.x, self.y + self.h, INK, LW_AX)
            for v, s in zip(yticks, ylabels or [fmt(v) for v in yticks]):
                yy = float(self.Y(v))
                svg.line(self.x - tick, yy, self.x, yy, INK, LW_AX)
                svg.text(self.x - tick - 0.6, yy + F_TICK * PT * 0.35, s, size=F_TICK, anchor="end", fill=INK)
        if bottom:
            svg.line(self.x, self.y + self.h, self.x + self.w, self.y + self.h, INK, LW_AX)
            for v, s in zip(xticks, xlabels or [fmt(v) for v in xticks]):
                xx = float(self.X(v))
                svg.line(xx, self.y + self.h, xx, self.y + self.h + tick, INK, LW_AX)
                svg.text(xx, self.y + self.h + tick + 2.05, s, size=F_TICK, anchor="middle", fill=INK)
        if xlabel:
            unit_text(self.x + self.w / 2, self.y + self.h + tick + 4.6, xlabel)
        if ylabel:
            dx = ylabel_dx if ylabel_dx is not None else 6.0
            unit_text(self.x - dx, self.y + self.h / 2, ylabel, rotate=-90)


def unit_text(x, y, s, size=F_BODY, anchor="middle", rotate=None, fill=INK):
    """Text with '\u207B\u00B9' rendered as a real superscript (Arial has no superscript minus glyph)."""
    if "\u207B\u00B9" not in s:
        svg.text(x, y, s, size=size, anchor=anchor, rotate=rotate, fill=fill)
        return
    a, b = s.split("\u207B\u00B9", 1)
    up = size * PT * 0.36
    spans = [(a, {}), ("\u22121", dict(size=size * 0.7, dy=f"{-up:.3f}")), (b, dict(dy=f"{up:.3f}"))]
    if rotate is not None:
        svg.begin(transform=f"rotate({rotate} {x:.3f} {y:.3f})")
    svg.rich(x, y, spans, size=size, anchor=anchor)
    if rotate is not None:
        svg.end()


def fmt(v):
    if abs(v - round(v)) < 1e-9:
        s = f"{int(round(v)):,}"
    else:
        s = f"{v:g}"
    return s.replace("-", "−")


def placed_image(name, x, y, w, h, align="center", dpi=900, pad_frac=0.035):
    """Crop a transparent render to its objects (plus a margin that keeps the contact shadow), feather the
    shadow toward the crop edge so it never ends in a hard line, fit into the box and place it.
    Returns a mapper from render-pixel anchors to figure millimetres."""
    src = name if (RND / f"{name}.png").exists() else f"{name}_preview"
    im = Image.open(RND / f"{src}.png").convert("RGBA")
    A = np.asarray(im.getchannel("A"), dtype=np.float32)
    obj = A > 200
    ys, xs = np.where(obj)
    ox0, ox1, oy0, oy1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = int(pad_frac * max(ox1 - ox0, oy1 - oy0))
    bx0, by0 = max(0, ox0 - pad), max(0, oy0 - pad)
    bx1, by1 = min(im.width, ox1 + pad), min(im.height, oy1 + pad)
    crop = im.crop((bx0, by0, bx1, by1))
    arr = np.asarray(crop).astype(np.float32)
    hh, ww = arr.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww]
    d = np.minimum.reduce([xx, ww - 1 - xx, yy, hh - 1 - yy]).astype(np.float32)
    f = np.clip(d / max(1.0, pad * 0.6), 0, 1)
    f = f * f * (3 - 2 * f)
    a = arr[..., 3]
    shadowish = a < 250
    # contact shadows (dark, semi-transparent catcher pixels) printed at 55 % so they ground the object
    # without reading as grey smudges; glass, water and hoses are light and keep their alpha
    lum = arr[..., :3].mean(axis=2)
    catcher = shadowish & (lum < 90)
    arr[..., 3] = np.where(shadowish, a * f * np.where(catcher, 0.55, 1.0), a)
    crop = Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGBA")
    bbox = (bx0, by0, bx1, by1)
    cw, ch = crop.size
    s = min(w / cw, h / ch)
    pw, ph = cw * s, ch * s
    px = x + (w - pw) / 2 if align == "center" else (x if align == "left" else x + w - pw)
    py = y + (h - ph) / 2 if align != "top" else y
    target = (max(1, int(pw / 25.4 * dpi)), max(1, int(ph / 25.4 * dpi)))
    web = crop.resize(target, Image.LANCZOS) if target[0] < cw else crop
    web.save(ASSET / f"{name}.png", optimize=True)
    svg.image(px, py, pw, ph, f"assets/{name}.png")
    anch = json.load(open(RND / f"{src}.json"))

    def m(key):
        ax_, ay_ = anch[key]
        return px + (ax_ - bbox[0]) * s, py + (ay_ - bbox[1]) * s

    if "--anchors" in sys.argv:
        print(name, "box", [round(v, 1) for v in (px, py, pw, ph)],
              {k: tuple(round(v, 1) for v in m(k)) for k in anch if k != "size"})
    return m, (px, py, pw, ph)


def leader(label_xy, anchor_xy, text, anchor="start", color=INK, weight="normal", elbow=None, size=F_SMALL,
           dot=True, lcolor="#7A838D"):
    lx, ly = label_xy
    ax, ay = anchor_xy
    tw = text_width(text, size, weight=weight)
    # leader starts at the text's vertical centre, on the side facing the anchor
    cy = ly - size * PT * 0.34
    if anchor == "start":
        sx = lx - 0.7
    elif anchor == "end":
        sx = lx + 0.7
    else:
        sx = lx
        cy = ly + 0.8 if ay > ly else ly - size * PT - 0.5
    pts = [(sx, cy)]
    if elbow is not None:
        pts.append(elbow)
    pts.append((ax, ay))
    svg.polyline(pts, stroke=lcolor, w=LW_THIN, cap="round")
    if dot:
        svg.circle(ax, ay, 0.34, fill=lcolor)
    svg.text(lx, ly, text, size=size, anchor=anchor, fill=color, weight=weight)
    return tw


def label(text, tx, ty, end, start=None, anchor="start", color=INK, weight="normal", size=F_SMALL, side=None,
          lcolor="#7A838D", dot=True):
    """Text at (tx, ty). Leader from `start` (or an automatic point on the text box) to `end`."""
    w = text_width(text, size, weight=weight)
    x0 = tx if anchor == "start" else (tx - w if anchor == "end" else tx - w / 2)
    cap = size * PT * 0.72
    if start is None:
        side = side or "left"
        if side == "left":
            start = (x0 - 0.6, ty - cap / 2)
        elif side == "right":
            start = (x0 + w + 0.6, ty - cap / 2)
        elif side == "below":
            start = (x0 + w / 2, ty + 0.9)
        elif side == "above":
            start = (x0 + w / 2, ty - cap - 0.7)
    svg.polyline([start, end], stroke=lcolor, w=LW_THIN, cap="round")
    if dot:
        svg.circle(end[0], end[1], 0.34, fill=lcolor)
    svg.text(tx, ty, text, size=size, anchor=anchor, fill=color, weight=weight)


def ortho_label(text, tx, ty, end, anchor="start", color=INK, weight="normal", size=F_SMALL, lcolor="#7A838D"):
    """Label with an orthogonal leader: horizontal out of the text at mid cap height toward end.x, then vertical
    to end.y when the target is above or below. Every leader in panel b follows this rule."""
    w = text_width(text, size, weight=weight)
    x0 = tx if anchor == "start" else (tx - w if anchor == "end" else tx - w / 2)
    my = ty - size * PT * 0.72 / 2
    sx = x0 - 0.7 if end[0] < x0 else x0 + w + 0.7
    pts = [(sx, my), (end[0], my)]
    if abs(end[1] - my) > 0.05:
        pts.append(end)
    svg.polyline(pts, stroke=lcolor, w=LW_THIN, cap="round", join="miter")
    svg.circle(end[0], end[1], 0.34, fill=lcolor)
    svg.text(tx, ty, text, size=size, anchor=anchor, fill=color, weight=weight)


def elbow_label(text, tx, ty, end, color=INK, weight="normal", size=F_SMALL, lcolor="#7A838D"):
    """Left-aligned label with a right-angle leader: out of the label at mid cap height, then up to `end`."""
    w = text_width(text, size, weight=weight)
    my = ty - size * PT * 0.72 / 2
    svg.polyline([(tx + w + 0.7, my), (end[0], my), end], stroke=lcolor, w=LW_THIN, cap="round", join="miter")
    svg.circle(end[0], end[1], 0.34, fill=lcolor)
    svg.text(tx, ty, text, size=size, fill=color, weight=weight)


def mono_block(x, y, lines, size=F_MONO, pitch=LH_MONO, fills=None, weights=None):
    for i, s in enumerate(lines):
        f = (fills or {}).get(i, INK)
        wgt = (weights or {}).get(i, "normal")
        svg.text(x, y + i * pitch, s, size=size, family=MONO, fill=f, weight=wgt)


def colorbar_v(x, y, h, w, cmap, lo, hi, ticks, label, unit_fmt=fmt):
    n = 64
    for k in range(n):
        t0 = k / n
        svg.rect(x, y + h - (k + 1) * h / n, w, h / n + 0.02, fill=ramp(cmap, cval(t0 + 0.5 / n)))
    svg.rect(x, y, w, h, stroke=INK3, sw=0.3)
    for v in ticks:
        yy = y + h - (v - lo) / (hi - lo) * h
        svg.line(x + w, yy, x + w + 0.7, yy, INK, 0.35)
        svg.text(x + w + 1.1, yy + F_TICK * PT * 0.35, unit_fmt(v), size=F_TICK)
    svg.text(x + w + 6.4, y + h / 2, label, size=F_SMALL, fill=INK, anchor="middle", rotate=-90)


def contour_paths(xg, yg, Z, levels):
    fig, ax = plt.subplots()
    cs = ax.contour(xg, yg, Z, levels=sorted(set(levels)))
    segs = {lv: [s for s in cs.allsegs[i] if len(s) > 2] for i, lv in enumerate(cs.levels)}
    plt.close(fig)
    return segs


# ================================================================ PANEL a
def panel_a():
    panel_title(0, 3.4, "a", "Learning before deployment")
    ZY0, ZY1 = 5.6, 38.8
    bxl = 122.5  # deployment boundary: learning happens in the left frame, never in the right one
    FL1, FR0 = BX[1] + BW - 0.25, BX[2] + 0.25  # frame edges share the panel b column grid
    frame_box(0.25, ZY0, FL1 - 0.25, ZY1 - ZY0)
    frame_box(FR0, ZY0, W - 0.25 - FR0, ZY1 - ZY0)
    svg.rich(3.0, 9.7, [("Before deployment", dict(weight="bold")), ("   parameters updated", dict(fill=INK2))],
             size=6.5)
    svg.circle(bxl, 22.2, 1.5, fill="#FFFFFF", stroke=INK, sw=0.5)
    lock(bxl - 0.70, 21.22, 1.7)
    svg.rich(FR0 + 2.75, 9.7, [("Deployment", dict(weight="bold")), ("   parameters fixed", dict(fill=INK2))],
             size=6.5)

    # --- operating record decks
    cards = [("reactor", "Reactor kinetics", "10,000 simulated transients"),
             ("turbine", "Rankine turbine", "10,000 simulated cycles"),
             ("generator", "Hydraulic generator", "10,000 measured operations")]
    CX, CW, CH = 3.0, 33.0, 6.9
    ys = [12.5, 20.1, 27.7]
    for (k, name, sub), y in zip(cards, ys):
        svg.rect(CX + 1.8, y + 1.55, 1.5, 1.5, fill=COL[k], r=0.2)
        svg.text(CX + 4.2, y + 2.95, name, size=F_BODY, weight="bold")
        svg.text(CX + 4.2, y + 5.65, sub, size=F_SMALL, fill=INK2)
    svg.text(CX, 37.4, f"{NUM['train_records']:,} training / {NUM['val_records']:,} validation records",
             size=F_SMALL, fill=INK2)
    # merge bus -> CPT
    bx = 41.0
    for y in ys:
        svg.line(37.2, y + CH / 2, bx, y + CH / 2, INK3, 0.5)
    svg.line(bx, ys[0] + CH / 2, bx, ys[-1] + CH / 2, INK3, 0.5)
    svg.arrow(bx, ys[1] + CH / 2, 44.2, ys[1] + CH / 2, INK3, 0.5, head=1.2)

    tc = json.load(open(D / "training_curves.json"))
    loss_plot(46.0, "Continued pre-training", "operating records as text", tc["cpt"], (0, 360),
              [0, 100, 200, 300], (0.52, 0.615), [0.53, 0.57, 0.61], best=False)
    svg.arrow(80.2, 23.7, 84.0, 23.7, INK3, 0.5, head=1.2)
    loss_plot(85.6, "Supervised fine-tuning", "state + objective → explanation + action", tc["sft"],
              (0, 4700), [0, 2000, 4000], (0.532, 0.588), [0.54, 0.56, 0.58], best=True)

    model_stack()


def lock(x, y, s, color=INK):
    """Padlock glyph, top-left (x, y), height s."""
    bw, bh = s * 0.82, s * 0.58
    svg.path(f"M{x + bw * 0.22:.3f},{y + s * 0.44:.3f} v{-s * 0.14:.3f} a{bw * 0.28:.3f},{bw * 0.28:.3f} 0 0 1 "
             f"{bw * 0.56:.3f},0 v{s * 0.14:.3f}", stroke=color, w=0.7)
    svg.rect(x, y + s * 0.42, bw, bh, fill=color, r=0.35)


def loss_plot(x0, title, sub, st, xlim, xticks, ylim, yticks, best):
    svg.text(x0, 12.5, title, size=F_BODY, weight="bold")
    svg.text(x0, 15.3, sub, size=F_SMALL, fill=INK2)
    ax = Axes(x0 + 7.2, 17.8, 26.4, 12.0, xlim, ylim)
    ev = np.array(st["eval"], float)
    pts = list(zip(ax.X(ev[:, 0]), ax.Y(ev[:, 1])))
    svg.polyline(pts, stroke=INK, w=0.8)
    if best:
        bs = [e for e in st["eval"] if e[0] == st["best_step"]][0]
        bx_, by_ = float(ax.X(bs[0])), float(ax.Y(bs[1]))
        svg.circle(bx_, by_, 0.6, fill=INK)
        svg.text(bx_ + 0.6, by_ - 1.6, "selected", size=5.0, anchor="end", fill=INK2)
    else:
        for p in pts:
            svg.circle(p[0], p[1], 0.36, fill=INK)
    ax.frame(xticks, yticks, xlabel="Step", ylabel="Validation loss",
             ylabels=[f"{v:.2f}" for v in yticks], ylabel_dx=6.3)


def model_stack():
    act = json.load(open(D / "activations.json"))
    L16 = np.array(act["depths"][16])  # 3 x 32, rows reactor, turbine, generator
    x0, yb, Wp, gap = 132.6, 32.0, 12.8, 0.465
    ddx, ddy = 3.2, -2.0
    n, L = 32, 16
    ytop_plate = yb - (n - 1) * gap
    cxm = x0 + Wp / 2 + ddx / 2
    svg.text(cxm, 12.9, "identifier + state + objective", size=F_SMALL, anchor="middle")
    svg.arrow(cxm, 13.7, cxm, ytop_plate + ddy - 0.35, INK, 0.5, head=1.0)
    for i in range(n):
        y = yb - i * gap
        hl = (i + 1) == L  # the read-out layer stays in register with the stack; only its edges darken
        e = 0.22 if not hl else 0.30
        svg.polygon([(x0, y), (x0 + Wp, y), (x0 + Wp, y + e), (x0, y + e)], fill="#C3CAD2" if not hl else INK)
        svg.polygon([(x0 + Wp, y), (x0 + Wp + ddx, y + ddy), (x0 + Wp + ddx, y + ddy + e), (x0 + Wp, y + e)],
                    fill="#A9B1BA" if not hl else INK)
        svg.polygon([(x0, y), (x0 + Wp, y), (x0 + Wp + ddx, y + ddy), (x0 + ddx, y + ddy)],
                    fill="#FFFFFF", stroke="#9AA3AD" if not hl else INK, sw=0.25 if not hl else 0.45)
    svg.arrow(cxm, yb + 0.7, cxm, 34.5, INK, 0.5, head=1.0)
    svg.text(cxm, 36.9, "explanation + action", size=F_SMALL, anchor="middle")
    for i, lab in ((0, "1"), (15, "16"), (31, "32")):
        y = yb - i * gap
        svg.text(x0 - 0.8, y + 0.45, lab, size=5.0, anchor="end", fill=INK2)
    svg.text(x0 - 0.8, ytop_plate - 1.9, "layer", size=5.0, anchor="end", fill=INK2)

    # flat read-out of layer 16: domain-mean standardized activations of 32 fixed channels
    hx, hy, hw, rh = 157.2, 20.6, 23.2, 1.9
    yl = yb - (L - 1) * gap
    kx_end = hx - 1.9 - 1.0  # leaders stop short of the row keys
    svg.line(x0 + Wp + ddx + 0.3, yl + ddy + 0.15, kx_end, hy + rh / 2 - 0.6, INK3, 0.35, dash="0.8,0.6")
    svg.line(x0 + Wp + 0.3, yl + 0.15, kx_end, hy + 2.5 * rh + 0.6, INK3, 0.35, dash="0.8,0.6")
    svg.text(hx, hy - 3.3, "Layer 16 activations", size=F_BODY, weight="bold")
    svg.text(hx, hy - 1.1, "domain means, 32 channels", size=5.0, fill=INK2)
    cw = hw / 32
    for r, k in enumerate(["reactor", "turbine", "generator"]):
        for c in range(32):
            t = (np.clip(L16[r, c], -2, 2) + 2) / 4
            svg.rect(hx + c * cw, hy + r * rh, cw + 0.015, rh + 0.015, fill=ramp(DIVERGE, t))
        svg.rect(hx - 1.9, hy + r * rh + rh / 2 - 0.6, 1.2, 1.2, fill=COL[k], r=0.2)
    svg.rect(hx, hy, hw, 3 * rh, stroke=INK, sw=0.4)
    kx, ky, kw = hx + 4.2, hy + 3 * rh + 1.8, 14.0
    for j in range(40):
        svg.rect(kx + j * kw / 40, ky, kw / 40 + 0.02, 0.95, fill=ramp(DIVERGE, (j + 0.5) / 40))
    svg.rect(kx, ky, kw, 0.95, stroke=INK3, sw=0.3)
    for v, s_ in ((-2, "\u22122"), (0, "0"), (2, "+2")):
        svg.text(kx + (v + 2) / 4 * kw, ky + 2.95, s_, size=5.0, anchor="middle", fill=INK2)
    svg.text(kx + kw + 1.0, ky + 0.95, "SD", size=5.0, fill=INK2)


# ================================================================ PANEL b
BX = [0.0, 62.0, 124.0]
BW = 59.0


def panel_b():
    y0 = 39.6
    panel_title(0, y0 + 3.4, "b", "One interface, three physical systems")
    heads = [("reactor", "Reactor kinetics", "Simulation, PyRK point kinetics"),
             ("turbine", "Rankine turbine", "Simulation, IAPWS-IF97 steam cycle"),
             ("generator", "Hydraulic generator", "Hardware, recirculating testbed")]
    for (k, name, sub), x in zip(heads, BX):
        svg.rect(x, y0 + 5.45, 1.55, 1.55, fill=COL[k], r=0.2)
        svg.text(x + 2.6, y0 + 7.0, name, size=F_BODY, weight="bold")
        svg.text(x + 2.6, y0 + 9.9, sub, size=F_SMALL, fill=INK2)
    global BOTTOM_ROW
    ry0, ry1 = y0 + 11.2, y0 + 35.5
    BOTTOM_ROW = ry1 + 2.3
    reactor_render(BX[0], ry0, BW, ry1 - ry0)
    rankine_render(BX[1], ry0, BW, ry1 - ry0)
    hydro_render(BX[2], ry0, BW, ry1 - ry0)
    cy = y0 + 40.5
    chips(cy)
    my = cy + chips.height + 0.35
    reactor_map(BX[0], my)
    turbine_map(BX[1], my)
    generator_map(BX[2], my)


def reactor_render(x, y, w, h):
    # the module is slender: stand it at the right of the column, taller than the other renders
    m, (px, py, pw, ph) = placed_image("reactor", x + 35.5, y - 5.8, w - 39.8, h + 5.8, align="right")
    lx = px - 3.0
    acc = COL["reactor"]
    Y = lambda f: py + f * ph  # noqa: E731
    mid = F_SMALL * PT * 0.36
    rx, ry = m("crdm_top")
    ortho_label("Control rod drives", lx, Y(0.236), (rx - 0.4, ry + 0.9), anchor="end", color=acc, weight="bold")
    ortho_label("Containment", lx, Y(0.425), (px + 0.9, Y(0.425) - mid), anchor="end")
    sx, sy = m("sg")
    ortho_label("Helical steam generator", lx, Y(0.535), (sx - 1.2, Y(0.535) - mid), anchor="end")
    qx, qy = m("riser")
    ortho_label("Riser", lx, Y(0.645), (qx - 0.2, Y(0.645) - mid), anchor="end")
    cx, cy = m("core")
    ortho_label("Core", lx, Y(0.785), (cx - 1.0, Y(0.785) - mid), anchor="end")


BOTTOM_ROW = 92.9


def rankine_render(x, y, w, h):
    m, (px, py, pw, ph) = placed_image("rankine", x, y, w, h)
    acc = COL["turbine"]
    fx, fy = m("fuel_valve")
    elbow_label("Fuel flow", x + 0.3, BOTTOM_ROW, (fx, fy + 1.4), color=acc, weight="bold")
    wx, wy = m("fw_pump")
    label("Feedwater flow", wx - 3.5, BOTTOM_ROW, (wx, wy + 0.2), start=(wx, BOTTOM_ROW - 2.3), color=acc,
          weight="bold")
    k = ph / 29.6
    tx, ty = m("turbine")
    label("Turbine", tx, ty - 6.4 * k, (tx, ty - 0.3), anchor="middle", side="below")
    gx, gy = m("generator")
    label("Generator", gx, gy - 6.6 * k, (gx, gy - 0.5), anchor="middle", side="below")
    cx, cy = m("condenser")
    ortho_label("Condenser", cx + 6.2, BOTTOM_ROW, (cx + 3.5, cy + 0.2))


def hydro_render(x, y, w, h):
    m, (px, py, pw, ph) = placed_image("hydro", x, y, w, h)
    acc = COL["generator"]
    pxp, pyp = m("pump")
    elbow_label("Pump PWM", x + 1.5, BOTTOM_ROW, (pxp, pyp + 0.9), color=acc, weight="bold")
    Y = lambda f: py + f * ph  # noqa: E731
    rx, ry = m("reservoir")
    label("Reservoir", rx - 2.6, ry + 0.7, (rx + 0.3, ry), anchor="end", side="right")
    fx, fy = m("flow")
    label("Flow", fx - 3.0, BOTTOM_ROW, (fx, fy + 0.9), start=(fx - 0.6, BOTTOM_ROW - 2.1))
    qx, qy = m("pressure")
    label("Pressure", qx + 1.5, Y(0.331), (qx, qy - 0.6), anchor="middle", start=(qx, Y(0.331) + 0.9))
    ix, iy = m("pi")
    label("Raspberry Pi", ix + 2.4, Y(0.452), (ix + 0.8, iy - 0.3), anchor="middle", start=(ix + 0.8, Y(0.452) + 0.9))
    lx, ly = m("load")
    label("47 \u03A9 load", lx + 1.2, Y(0.331), (lx, ly - 0.5), anchor="middle", start=(lx, Y(0.331) + 0.9))
    tx, ty = m("turbine")
    label("Turbine\u2013generator", tx - 2.5, BOTTOM_ROW, (tx, ty + 0.6), start=(tx + 0.5, BOTTOM_ROW - 2.1))


def chips(y):
    V = VERB
    r, t, g = V["reactor"], V["turbine"], V["generator_b"]
    gp = g["prompt"].split("\n")
    items = [
        ("reactor", r["prompt"].split("\n"),
         [ln for ln in r["response"].split("\n") if ln.startswith(("Reactivity:", "Duration:"))]),
        ("turbine", t["prompt"].split("\n"),
         [ln for ln in t["response"].split("\n") if ln.startswith(("Fuel Flow:", "Feedwater Flow:"))]),
        ("generator", [gp[0], gp[1], "[...]", gp[-1]],
         [ln for ln in g["response"].split("\n") if ln.startswith("Pump PWM:")]),
    ]
    nprompt = max(len(p) for _, p, _ in items)
    y1 = y + 3.2
    ysep = y1 + (nprompt - 1) * LH_MONO + 1.05
    yr0 = ysep + 2.25
    h = yr0 + LH_MONO + 1.6 - y
    chips.height = h
    for (k, prompt, resp), x in zip(items, BX):
        frame_box(x + 0.25, y, BW - 0.5, h)
        tx = x + 2.2
        fills = {i: (INK3 if s_ == "[...]" else INK) for i, s_ in enumerate(prompt)}
        mono_block(tx, y1, prompt, fills=fills)
        svg.text(x + BW - 2.0, y1, "prompt", size=5.0, anchor="end", fill=INK2)
        svg.line(tx, ysep, x + BW - 2.0, ysep, "#D0D6DC", 0.35, dash="0.8,0.6")
        mono_block(tx, yr0, resp, fills={i: COL[k] for i in range(len(resp))},
                   weights={i: "bold" for i in range(len(resp))})
        svg.text(x + BW - 2.0, yr0, "response", size=5.0, anchor="end", fill=INK2)
        # the same ring (same radius and weight) marks this request in the operating map below
        svg.circle(x + BW - 2.0 - text_width("response", 5.0) - 2.3, yr0 - 0.62, 1.05, fill="none", stroke=INK, sw=0.6)


def cval(t):
    """Point and colour-bar value: start the ramp above the palest tint so low targets stay visible on grey."""
    return 0.15 + 0.85 * float(np.clip(t, 0, 1))


def contour_labels(ax, segs, target, unit="MW"):
    """Value labels for iso-power contours. The target contour is labelled in bold ink and placed first; grey
    labels that would collide with an already placed label are dropped. Contours that end inside the plot
    get their label just beyond their end instead of on the top edge."""
    placed = []

    def put(x, y, txt, bold):
        w = text_width(txt, 5.0, weight="bold" if bold else "normal")

        def clash(xc):
            return [p for p in placed if abs(p[1] - y) < 1.6 and abs(p[0] - xc) < (w + p[2]) / 2 + 1.2]

        xc = x
        for _ in range(8):  # nudge a grey label sideways, away from the label it collides with
            hit = clash(xc)
            if not hit:
                break
            px_, _, pw_ = hit[0]
            need = (w + pw_) / 2 + 1.2 - abs(px_ - xc) + 0.05
            xc += need if xc >= px_ else -need
        if clash(xc) or abs(xc - x) > 2.0:
            return False
        placed.append((xc, y, w))
        svg.text(xc, y, txt, size=5.0, anchor="middle", fill=INK if bold else INK2, weight="bold" if bold else "normal")
        return True

    order = sorted(segs, key=lambda lv: abs(lv - target) > 1e-6)
    for lvl in order:
        ss = segs[lvl]
        if not ss:
            continue
        top = max(ss, key=lambda s_: s_[:, 1].max())
        k = int(np.argmax(top[:, 1]))
        xx, yy = float(ax.X(top[k, 0])), float(ax.Y(top[k, 1]))
        bold = abs(lvl - target) < 1e-6
        txt = f"{lvl:.0f}"
        if yy > ax.y + 2.0:
            put(xx, yy - 1.0, txt, bold)
        else:
            put(xx, ax.y - 0.8, txt, bold)
    svg.text(ax.x + ax.w + 0.6, ax.y - 0.8, unit, size=5.0, fill=INK2)


def reactor_map(x, y):
    acc = COL["reactor"]
    ax = Axes(x + 9.0, y + 3.3, 38.0, 15.0, (-1450, 0), (0, 42))
    env = np.array(json.load(open(D / "reactor_envelope.json")))
    pts = [(float(ax.X(a)), float(ax.Y(b))) for a, b in env]
    svg.polygon(pts, fill="none", stroke=RULE, sw=0.5)
    mp = json.load(open(D / "reactor_map.json"))
    P = np.array(mp["P"])
    ins = np.array(mp["inside"]).astype(bool)
    Pm = np.where(ins, P, np.nan)
    tgt = VERB["reactor"]["target"]
    lv = [v for v in (25, 50, 100, 150, 200) if abs(v - tgt) > 5]
    segs = contour_paths(mp["x"], mp["y"], Pm, lv + [tgt])
    clip = svg.clip_rect(ax.x, ax.y, ax.w, ax.h)
    svg.begin(clip=clip)
    for lvl, ss in segs.items():
        hl = abs(lvl - VERB["reactor"]["target"]) < 1e-6
        for s in ss:
            svg.polyline(list(zip(ax.X(s[:, 0]), ax.Y(s[:, 1]))), stroke="#4B535C" if hl else "#A3AAB2",
                         w=0.7 if hl else 0.35, dash=None if hl else None)
    a = pd.read_csv(D / "reactor_actions.csv")
    a = a[a.pyrk_status == "success"]
    lo, hi = 20, 240
    order = np.argsort(a.P_target_MW.values)
    for i in order:
        rr = a.iloc[i]
        svg.circle(float(ax.X(rr.llm_reactivity_pcm)), float(ax.Y(rr.llm_duration_s)), 0.21,
                   fill=ramp("reactor", cval((rr.P_target_MW - lo) / (hi - lo))))
    svg.end()
    contour_labels(ax, segs, tgt)
    # highlighted example
    ex = VERB["reactor"]
    ex_x, ex_y = float(ax.X(ex["rho"])), float(ax.Y(ex["dur"]))
    svg.circle(ex_x, ex_y, 1.05, fill="none", stroke=INK, sw=0.6)
    ax.frame([-1200, -800, -400, 0], [0, 20, 40], xlabel="Reactivity (pcm)", ylabel="Duration (s)")
    colorbar_v(ax.x + ax.w + 2.6, ax.y + 1.5, ax.h - 1.5, 1.4, "reactor", lo, hi, [20, 120, 240], "Target (MW)")
    return ax


def turbine_map(x, y):
    ax = Axes(x + 9.0, y + 3.3, 38.0, 15.0, (2.4, 10.2), (38, 160))
    mp = json.load(open(D / "turbine_map.json"))
    xg, yg = np.array(mp["x"]), np.array(mp["y"])
    P = np.array(mp["P"])
    F = np.array(mp["feasible"]).astype(bool)
    # feasible wedge = two rays from the origin clipped to the plotted box
    rq, rh = mp["ratio_quality"], mp["ratio_hmax"]  # fuel/feedwater limits
    wedge = []
    for yy in np.linspace(38, 160, 60):
        wedge.append((float(ax.X(np.clip(rq * yy, 2.4, 10.2))), float(ax.Y(yy))))
    for yy in np.linspace(160, 38, 60):
        wedge.append((float(ax.X(np.clip(rh * yy, 2.4, 10.2))), float(ax.Y(yy))))
    clip = svg.clip_rect(ax.x, ax.y, ax.w, ax.h)
    svg.begin(clip=clip)
    svg.polygon(wedge, fill="none", stroke=RULE, sw=0.5)
    Pm = np.where(F, P, np.nan)
    tgt = VERB["turbine"]["target"]
    lv = [v for v in (75, 100, 150, 200) if abs(v - tgt) > 5]
    segs = contour_paths(xg, yg, Pm, lv + [tgt])
    for lvl, ss in segs.items():
        hl = abs(lvl - VERB["turbine"]["target"]) < 1e-6
        for s in ss:
            svg.polyline(list(zip(ax.X(s[:, 0]), ax.Y(s[:, 1]))), stroke="#4B535C" if hl else "#A3AAB2",
                         w=0.7 if hl else 0.35)
    g = pd.read_csv(D / "turbine_actions.csv")
    ok = g[g.sim_status == "success"]
    bad = g[g.sim_status != "success"]
    lo, hi = 60, 225
    for _, rr in ok.sort_values("P_target_MW").iterrows():
        svg.circle(float(ax.X(rr.llm_Fuel_Flow_kg_s)), float(ax.Y(rr.llm_Feedwater_Flow_kg_s)), 0.24,
                   fill=ramp("turbine", cval((rr.P_target_MW - lo) / (hi - lo))))
    svg.end()
    for _, rr in bad.iterrows():
        cx, cy = float(ax.X(rr.llm_Fuel_Flow_kg_s)), float(ax.Y(rr.llm_Feedwater_Flow_kg_s))
        d = 0.3
        svg.line(cx - d, cy - d, cx + d, cy + d, INK2, 0.35)
        svg.line(cx - d, cy + d, cx + d, cy - d, INK2, 0.35)
    nbad = len(bad)
    # key sits in the empty infeasible corner, with a short leader up to the cluster of crosses
    kx_, ky_ = float(ax.X(10.1)), float(ax.Y(108))
    cxs, cys = float(ax.X(bad.llm_Fuel_Flow_kg_s.median())), float(ax.Y(bad.llm_Feedwater_Flow_kg_s.median()))
    svg.text(kx_, ky_, f"\u00D7 invalid ({nbad})", size=5.0, anchor="end", fill=INK2)
    svg.line(cxs, ky_ - 2.3, cxs, cys + 0.9, "#7A838D", LW_THIN)
    contour_labels(ax, segs, tgt)
    ex = VERB["turbine"]
    svg.circle(float(ax.X(ex["fuel"])), float(ax.Y(ex["water"])), 1.05, fill="none", stroke=INK, sw=0.6)
    ax.frame([3, 6, 9], [50, 100, 150], xlabel="Fuel flow (kg s⁻¹)", ylabel="Feedwater (kg s⁻¹)")
    colorbar_v(ax.x + ax.w + 2.6, ax.y + 1.5, ax.h - 1.5, 1.4, "turbine", lo, hi, [60, 150, 225], "Target (MW)")


def generator_map(x, y):
    ax = Axes(x + 9.0, y + 3.3, 38.0, 15.0, (0, 102), (-1.0, 14.5))
    c = pd.read_csv(D / "generator_corpus.csv")
    r = pd.read_csv(D / "generator_run.csv")
    clip = svg.clip_rect(ax.x, ax.y, ax.w, ax.h)
    svg.begin(clip=clip)
    for _, rr in c.iterrows():
        svg.circle(float(ax.X(rr.pwm)), float(ax.Y(rr.power_mW)), 0.16, fill="#D3D8DE")
    lo, hi = 0.0, 12.0
    for _, rr in r.sort_values("target_power_mW").iterrows():
        svg.circle(float(ax.X(rr.applied_pwm_percent)), float(ax.Y(rr.measured_power_mW)), 0.27,
                   fill=ramp("generator", cval((rr.target_power_mW - lo) / (hi - lo))))
    svg.end()
    ex = VERB["generator_b"]
    ex_x, ex_y = float(ax.X(ex["applied_pwm"])), float(ax.Y(ex["measured"]))
    svg.line(ax.x, float(ax.Y(ex["target"])), ex_x - 1.1, float(ax.Y(ex["target"])), "#4B535C", 0.7)
    svg.text(ax.x + 1.0, float(ax.Y(ex["target"])) - 0.6, f"{ex['target']:g}", size=5.0, fill=INK, weight="bold")
    svg.circle(ex_x, ex_y, 1.05, fill="none", stroke=INK, sw=0.6)
    ax.frame([0, 50, 100], [0, 5, 10], xlabel="Applied pump PWM (%)", ylabel="Power (mW)")
    colorbar_v(ax.x + ax.w + 2.6, ax.y + 1.5, ax.h - 1.5, 1.4, "generator", lo, hi, [0, 6, 12], "Target (mW)",
               unit_fmt=lambda v: f"{v:g}")


# ================================================================ PANEL c
def panel_c():
    y0 = 120.8
    panel_title(0, y0 + 3.4, "c", "Physical feedback with fixed parameters")
    seg = json.load(open(D / "segment.json"))
    R = seg["requests"]
    V = VERB["generator_c"]
    acc = COL["generator"]
    # run context (455 requests, 53.6 min, 91 segments) is carried by panel b and the caption

    # ---- left: verbatim request 1
    cx, cy, cw = 0.0, y0 + 5.5, 56.0
    ch = H - cy - 3.2
    frame_box(cx + 0.25, cy, cw - 0.25, ch)
    tx0 = cx + 2.0
    svg.rich(tx0, cy + 3.3, [("Request 1", dict(weight="bold")),
                             (f"   target {R[0]['from_level']:g} \u2192 {R[0]['target']:g} mW", dict(fill=INK2))],
             size=F_SMALL)
    ytop = cy + 6.9
    svg.text(cx + cw - 1.6, ytop, "prompt", size=5.0, anchor="end", fill=INK2)
    CP = 2.12
    pl = V["prompt"].split("\n")
    mono_block(tx0, ytop, pl, pitch=CP)
    yresp = ytop + len(pl) * CP + 1.1
    svg.text(cx + cw - 1.6, yresp, "response", size=5.0, anchor="end", fill=INK2)
    reason = V["response"].split("\n")[1] if V["response"].startswith("[Reasoning]\n") else V["response"]
    lines, cur = [], ""
    for wd in reason.split():
        if len(cur) + len(wd) + 1 > 43:
            lines.append(cur)
            cur = wd
            if len(lines) == 2:
                break
        else:
            cur = (cur + " " + wd).strip()
    body = ["[Reasoning]"] + lines + ["[...]", "[Required Parameters]"]
    fills = {0: INK2, len(body) - 2: INK3, len(body) - 1: INK2}
    mono_block(tx0, yresp, body, fills=fills, pitch=CP)
    act = [ln for ln in V["response"].split("\n") if ln.startswith("Pump PWM:")][0]
    ya = yresp + len(body) * CP
    mono_block(tx0, ya, [act], fills={0: acc}, weights={0: "bold"})
    act_end = (tx0 + text_width(act, F_MONO, family=MONO) + 0.9, ya - F_MONO * PT * 0.36)
    svg.text(tx0, ya + 3.3,
             f"generated in {R[0]['latency']:.1f} s, applied {R[0]['applied'] - R[0]['state1']:.1f} s "
             f"after the state window", size=5.0, fill=INK2)

    # ---- right: legends
    RX0, RX1 = 67.5, 180.8
    lg = [("line", acc, "measured power, 10 Hz"), ("dash", INK2, "target"), ("dot", INK, "1 s outcome mean")]
    lane_lg = [("box", acc, "1 s measurement window"), ("bar", "#BAC3CC", "generation and delivery"),
               ("tick", INK, "command applied")]
    # both legend rows share one column grid, anchored at the right edge of the trace
    colw = [max(4.2 + text_width(a[2], F_SMALL) + 3.0, 4.2 + text_width(b[2], F_SMALL) + 3.0)
            for a, b in zip(lg, lane_lg)]

    def legend_row(items, y):
        x = RX1 - sum(colw) + 3.0
        for (kind, c, t), wdt in zip(items, colw):
            yy = y - 0.72
            if kind == "line":
                svg.line(x, yy, x + 3.2, yy, c, 0.8)
            elif kind == "dash":
                svg.line(x, yy, x + 3.2, yy, c, 0.6, dash="1.2,0.8")
            elif kind == "dot":
                svg.circle(x + 1.6, yy, 0.62, fill="#FFFFFF", stroke=c, sw=0.5)
            elif kind == "box":
                svg.rect(x + 0.6, yy - 0.8, 2.0, 1.6, fill=c)
            elif kind == "bar":
                svg.rect(x, yy - 0.24, 3.2, 0.48, fill=c)
            elif kind == "tick":
                svg.line(x + 1.6, yy - 1.1, x + 1.6, yy + 1.1, c, 0.6)
            svg.text(x + 4.2, y, t, size=F_SMALL)
            x += wdt

    legend_row(lg, y0 + 3.4)
    legend_row(lane_lg, y0 + 7.0)

    # ---- 10 Hz trace
    ax = Axes(RX0, y0 + 12.2, RX1 - RX0, 25.2, (-5.0, 39.0), (0, 15.0))
    ly, lh = ax.y + ax.h + 2.0, 1.9
    t = np.array(seg["t"])
    p = np.array(seg["power"])
    t_change = R[0]["state1"]
    for q in R:
        xa = float(ax.X(q["applied"]))
        svg.line(xa, ax.y, xa, ly - 0.6, RULE, 0.4)  # one event: value above, step in the trace, tick below
        svg.text(xa, ax.y - 1.0, f"{q['pwm']:.1f}", size=5.0, anchor="middle", fill=acc, weight="bold")
    svg.text(RX0, ax.y - 1.0, "Applied pump PWM (%)", size=5.0, fill=INK2)
    tt = [(-5.0, R[0]["from_level"]), (t_change, R[0]["from_level"]), (t_change, R[0]["target"]),
          (39.0, R[0]["target"])]
    svg.polyline([(float(ax.X(a)), float(ax.Y(b))) for a, b in tt], stroke=INK2, w=0.6, dash="1.2,0.8",
                 join="miter", cap="butt")
    svg.polyline(list(zip(ax.X(t), ax.Y(p))), stroke=acc, w=0.7)
    for q in R:
        xm = float(ax.X((q["out0"] + q["out1"]) / 2))
        svg.circle(xm, float(ax.Y(q["measured"])), 0.62, fill="#FFFFFF", stroke=INK, sw=0.5)
    ax.frame([], [0, 5, 10, 15], ylabel="Power (mW)", bottom=False, ylabel_dx=5.0)

    # ---- timing lane: each outcome window is also the next request's state window
    for i, q in enumerate(R):
        s0, s1 = float(ax.X(q["state0"])), float(ax.X(q["state1"]))
        a = float(ax.X(q["applied"]))
        o0, o1 = float(ax.X(q["out0"])), float(ax.X(q["out1"]))
        svg.rect(s0, ly, s1 - s0, lh, fill=acc)
        svg.text((s0 + s1) / 2, ly + lh - 0.42, f"{i + 1}", size=5.0, anchor="middle", fill="#FFFFFF", weight="bold")
        svg.rect(s1, ly + lh / 2 - 0.24, a - s1, 0.48, fill="#BAC3CC")
        svg.line(a, ly - 0.6, a, ly + lh + 0.6, INK, 0.6)
        if i == len(R) - 1:  # the run continues: this window is also the state of the next request
            svg.rect(o0, ly, o1 - o0, lh, fill=acc)
            svg.text((o0 + o1) / 2, ly + lh - 0.42, f"{i + 2}", size=5.0, anchor="middle", fill="#FFFFFF",
                     weight="bold")
    # time axis
    ta_y = ly + lh + 2.6
    svg.line(RX0, ta_y, RX1, ta_y, INK, LW_AX)
    for v in (0, 10, 20, 30):
        xx = float(ax.X(v))
        svg.line(xx, ta_y, xx, ta_y + 1.0, INK, LW_AX)
        svg.text(xx, ta_y + 3.0, f"{v}", size=F_TICK, anchor="middle")
    svg.text(float(ax.X(39.0)), ta_y + 3.0, "Time (s)", size=F_BODY, anchor="end", fill=INK)
    # wire from the generated action to the command it became
    a1 = float(ax.X(R[0]["applied"]))
    wy = ly + lh + 1.05  # hug the underside of the timing lane, clear of the time axis
    ex, ey = act_end
    xv = cw + 3.4
    r = min(1.2, abs(wy - ey) / 2) if abs(wy - ey) > 0.05 else 0.0
    sg = 1.0 if wy > ey else -1.0
    if r > 0:
        d = (f"M{ex:.3f},{ey:.3f} H{xv - r:.3f} Q{xv:.3f},{ey:.3f} {xv:.3f},{ey + sg * r:.3f} "
             f"V{wy - sg * r:.3f} Q{xv:.3f},{wy:.3f} {xv + r:.3f},{wy:.3f} H{a1 - 0.35:.3f}")
    else:
        d = f"M{ex:.3f},{ey:.3f} H{a1 - 0.35:.3f}"
    svg.path(d, stroke=acc, w=0.45)
    # arrowhead turning up into the command mark
    svg.polygon([(a1, ly + lh + 0.1), (a1 - 0.5, wy + 0.2), (a1 + 0.5, wy + 0.2)], fill=acc)
    return ax


def build():
    panel_a()
    panel_b()
    panel_c()
    page = (f'<!doctype html><html><head><meta charset="utf-8"><title>Fig. 1</title>'
            f'<style>@page{{size:{W}mm {H}mm;margin:0}}html,body{{margin:0;padding:0;background:#fff}}'
            f'</style></head><body>{svg.html()}</body></html>')
    (OUT / "fig1.html").write_text(page)
    import base64
    standalone = svg.html()
    for fn in sorted(ASSET.glob("*.png")):
        b64 = base64.b64encode(fn.read_bytes()).decode()
        standalone = standalone.replace(f'href="assets/{fn.name}"', f'href="data:image/png;base64,{b64}"')
    (OUT / "fig1.svg").write_text(standalone)
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={OUT / 'fig1.pdf'}", f"file://{OUT / 'fig1.html'}"],
                   check=True, capture_output=True)
    subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", str(OUT / "fig1.pdf"), str(OUT / "fig1_600dpi")],
                   check=True)
    subprocess.run(["pdftoppm", "-r", "150", "-png", "-singlefile", str(OUT / "fig1.pdf"), str(OUT / "fig1_preview")],
                   check=True)
    info = subprocess.run(["pdfinfo", str(OUT / "fig1.pdf")], capture_output=True, text=True).stdout
    print(re.findall(r"Pages:.*|Page size:.*", info))


if __name__ == "__main__":
    build()
