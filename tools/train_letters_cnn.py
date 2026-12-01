#!/usr/bin/env python3
"""
train_letters_cnn.py -- train the tiny "which capital letter is this?" CNN used by
the in-browser teaching page, and export its weights to model/letters_cnn.json.

What it does (everything is generated here; no downloads, no datasets on disk):
  1. Builds a synthetic training set of 10 capital letters
         A B C D E H O P R S     (10 classes, mirroring MNIST's 10 digits;
                                  P, R, D, E are deliberately B's look-alikes)
     from two sources, roughly 50/50:
       (a) font-rendered capitals from the macOS system fonts, randomly thickened
           (dilated) so stroke weight varies; whole font families (~15% of faces) are held out;
       (b) procedurally "mouse-drawn" letters: per-class stroke skeletons (lines +
           cubic Beziers on a 280x280 canvas) with jittered control points, random
           pen width 14-30 px, random affine, and occasional sloppy variants
           (gaps between strokes, overshoots). Validation uses a separate seed range.
  2. Runs every image through exactly the preprocessing the browser does
     (see `preprocess` below -- the JS page mirrors it line for line).
  3. Trains the network below with PyTorch on CPU (a minute or two):
         conv1  1->4, 3x3, pad 1, bias 0   HAND-SET and FROZEN (vertical, horizontal,
                                           diagonal /, diagonal \ line detectors)
         ReLU, MaxPool 2x2                 -> 4x14x14
         conv2  4->8, 3x3, pad 1, bias     trained
         ReLU, MaxPool 2x2                 -> 8x7x7
         flatten (channel,row,col)         -> 392
         fc     392->10, bias              trained, softmax for probabilities
  4. Rounds weights to 5 decimals, re-evaluates with the rounded weights, prints
     train / val-stroke / val-font accuracy and confusion matrices, sanity-checks
     the page's default "B" and some hand-drawn look-alikes (P, R, D, E), and
     writes model/letters_cnn.json (including a "check" block -- the preprocessed
     default B plus its logits/probs -- so the JS port can be verified).

Preprocessing (implemented in `preprocess`, mirrored in JS):
  1. Letter drawn white on a black 280x280 canvas (round caps/joins, antialiased);
     values gray/255 in [0,1].
  2. Bounding box of pixels > 0.1. Empty -> all-zero 28x28 input.
  3. Crop to the bbox (inclusive). Resize so the LONGER side is exactly 20 px,
     shorter = max(1, round(short*20/long)), using area averaging: output pixel o
     on an axis covers source interval [o*s, (o+1)*s) with s = in/out; each source
     pixel k contributes overlap([o*s,(o+1)*s), [k,k+1)) / s. Applied separably
     (rows then columns; it is linear so order does not matter).
  4. Paste into a 28x28 zero image at (left, top) = (floor((28-w)/2), floor((28-h)/2)).
  5. Center of mass (cy, cx) = (sum(i*v)/sum(v), sum(j*v)/sum(v)) in index coords;
     shift by (round(13.5-cy), round(13.5-cx)) with zero fill.
  6. Clamp to [0,1].
  "round" everywhere is floor(x + 0.5), i.e. identical to JavaScript Math.round.

How to run (from the repo root):
    python3 -m venv .venv
    .venv/bin/pip install numpy pillow torch
    .venv/bin/python tools/train_letters_cnn.py                 # writes model/letters_cnn.json
    .venv/bin/python tools/train_letters_cnn.py --preview DIR   # also dump sample PNG grids to DIR

Everything is seeded (data generation is seeded per sample, so it is reproducible
regardless of the number of worker processes); fonts come from the local macOS
install, so results can differ slightly on a machine with a different font set.
"""

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CLASSES = ["A", "B", "C", "D", "E", "H", "O", "P", "R", "S"]
CANVAS = 280
SUPERSAMPLE = 4
SEED = 1234

CONV1_NAMES = ["vertical", "horizontal", "diagonal /", "diagonal \\"]
CONV1_W = [
    [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]],
    [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]],
    [[-1, -1, 2], [-1, 2, -1], [2, -1, -1]],
    [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]],
]

# The page's default "B" (pen width 22, round caps), in 280x280 canvas coordinates.
DEFAULT_B = [
    [("L", [(90, 50), (90, 230)])],
    [("C", [(90, 50), (200, 45), (200, 135), (90, 135)])],
    [("C", [(90, 135), (215, 128), (215, 235), (90, 230)])],
]
DEFAULT_B_WIDTH = 22


# ----------------------------------------------------------------------------
# Preprocessing (mirrored exactly in JS)
# ----------------------------------------------------------------------------
def jsround(x):
    return int(math.floor(x + 0.5))


def area_weights(n_in, n_out):
    """(n_out, n_in) matrix for 1-D area-averaging resampling."""
    s = n_in / n_out
    W = np.zeros((n_out, n_in), dtype=np.float64)
    for o in range(n_out):
        a, b = o * s, (o + 1) * s
        k0 = int(math.floor(a))
        k1 = min(n_in - 1, int(math.ceil(b)) - 1)
        for k in range(k0, k1 + 1):
            ov = min(b, k + 1) - max(a, k)
            if ov > 0:
                W[o, k] = ov / s
    return W


def resize_area(img, out_h, out_w):
    h, w = img.shape
    # (errstate: numpy 2 + macOS Accelerate emits spurious FP warnings from matmul)
    with np.errstate(all="ignore"):
        out = area_weights(h, out_h) @ img @ area_weights(w, out_w).T
    assert np.isfinite(out).all()
    return out


def preprocess(img):
    """img: float (280,280) in [0,1], white on black -> float32 (28,28)."""
    img = np.asarray(img, dtype=np.float64)
    mask = img > 0.1
    if not mask.any():
        return np.zeros((28, 28), dtype=np.float32)
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    crop = img[r0:r1 + 1, c0:c1 + 1]
    h, w = crop.shape
    if h >= w:
        nh, nw = 20, max(1, jsround(w * 20.0 / h))
    else:
        nw, nh = 20, max(1, jsround(h * 20.0 / w))
    small = resize_area(crop, nh, nw)
    out = np.zeros((28, 28), dtype=np.float64)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    out[top:top + nh, left:left + nw] = small
    total = out.sum()
    if total > 0:
        idx = np.arange(28, dtype=np.float64)
        cy = (out.sum(axis=1) * idx).sum() / total
        cx = (out.sum(axis=0) * idx).sum() / total
        dy, dx = jsround(13.5 - cy), jsround(13.5 - cx)
        shifted = np.zeros_like(out)
        src_r0, src_r1 = max(0, -dy), min(28, 28 - dy)
        src_c0, src_c1 = max(0, -dx), min(28, 28 - dx)
        if src_r1 > src_r0 and src_c1 > src_c0:
            shifted[src_r0 + dy:src_r1 + dy, src_c0 + dx:src_c1 + dx] = out[src_r0:src_r1, src_c0:src_c1]
        out = shifted
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ----------------------------------------------------------------------------
# Stroke rendering (round caps + round joins, antialiased by supersampling)
# ----------------------------------------------------------------------------
def bezier(p0, p1, p2, p3, n=28):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3))
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + (t ** 3) * p3


def flatten_strokes(strokes):
    """strokes: list of strokes; stroke: list of ('L'|'C', pts). -> list of (N,2) polylines."""
    polys = []
    for stroke in strokes:
        pts = []
        for kind, ctrl in stroke:
            seg = np.asarray(ctrl, dtype=np.float64) if kind == "L" else bezier(*ctrl)
            if pts and np.allclose(pts[-1][-1], seg[0]):
                seg = seg[1:]
            pts.append(seg)
        polys.append(np.concatenate(pts, axis=0))
    return polys


def render_polylines(polys, width, ss=SUPERSAMPLE):
    big = Image.new("L", (CANVAS * ss, CANVAS * ss), 0)
    d = ImageDraw.Draw(big)
    wpx = width * ss
    r = wpx / 2.0
    for poly in polys:
        p = poly * ss
        pts = [tuple(map(float, q)) for q in p]
        if len(pts) > 1:
            d.line(pts, fill=255, width=max(1, int(round(wpx))))
        for x, y in pts:
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    a = np.asarray(big, dtype=np.float32).reshape(CANVAS, ss, CANVAS, ss).mean(axis=(1, 3))
    return a / 255.0


def render_strokes(strokes, width):
    return render_polylines(flatten_strokes(strokes), width)


# ----------------------------------------------------------------------------
# Procedural "mouse-drawn" letter skeletons
# ----------------------------------------------------------------------------
def arc_beziers(cx, cy, rx, ry, a0, a1):
    """Cubic Bezier segments approximating an ellipse arc from angle a0 to a1 (radians,
    y down, angle 0 = +x). Splits into pieces of <= 90 degrees."""
    n = max(1, int(math.ceil(abs(a1 - a0) / (math.pi / 2) - 1e-9)))
    segs = []
    da = (a1 - a0) / n
    k = 4.0 / 3.0 * math.tan(da / 4.0)
    for i in range(n):
        t0, t1 = a0 + i * da, a0 + (i + 1) * da
        p0 = (cx + rx * math.cos(t0), cy + ry * math.sin(t0))
        p3 = (cx + rx * math.cos(t1), cy + ry * math.sin(t1))
        p1 = (p0[0] - k * rx * math.sin(t0), p0[1] + k * ry * math.cos(t0))
        p2 = (p3[0] + k * rx * math.sin(t1), p3[1] - k * ry * math.cos(t1))
        segs.append(("C", [p0, p1, p2, p3]))
    return segs


def skel_A(r):
    ax = 140 + r.uniform(-12, 12)
    lx, rx = r.uniform(62, 85), r.uniform(195, 218)
    apex, lf, rf = (ax, 50), (lx, 230), (rx, 230)
    t = r.uniform(0.52, 0.72)  # crossbar height along legs
    cl = (ax + (lx - ax) * t, 50 + 180 * t)
    cr = (ax + (rx - ax) * t, 50 + 180 * t)
    bar = [("L", [cl, cr])]
    if r.random() < 0.5:
        return [[("L", [lf, apex]), ("L", [apex, rf])], bar]
    return [[("L", [apex, lf])], [("L", [apex, rf])], bar]


def skel_B(r):
    x, ym = r.uniform(80, 100), r.uniform(120, 150)
    a1, a2 = r.uniform(80, 125), r.uniform(95, 140)
    top = [("C", [(x, 50), (x + a1, r.uniform(35, 55)), (x + a1, ym), (x, ym)])]
    bot = [("C", [(x, ym), (x + a2, ym - r.uniform(0, 12)), (x + a2, r.uniform(225, 245)), (x, 230)])]
    spine = [("L", [(x, 50), (x, 230)])]
    if r.random() < 0.3:  # drawn as one continuous stroke: spine up, then both bowls
        return [[("L", [(x, 230), (x, 50)])] + top + bot]
    return [spine, top, bot]


def skel_C(r):
    cx, cy = 140 + r.uniform(-8, 8), 140
    rx, ry = r.uniform(58, 78), r.uniform(84, 92)
    g0, g1 = math.radians(r.uniform(30, 60)), math.radians(r.uniform(30, 60))
    # from upper-right, counter-clockwise (through the left side) to lower-right
    return [arc_beziers(cx, cy, rx, ry, -g0, -(2 * math.pi - g1))]


def skel_D(r):
    x = r.uniform(78, 100)
    a = r.uniform(135, 175)
    spine = [("L", [(x, 50), (x, 230)])]
    if r.random() < 0.35:  # flat top/bottom then a round bowl
        f = r.uniform(20, 50)
        bowl = [("L", [(x, 50), (x + f, 50)]),
                ("C", [(x + f, 50), (x + f + a * 0.55, 50), (x + f + a * 0.55, 230), (x + f, 230)]),
                ("L", [(x + f, 230), (x, 230)])]
    else:
        bowl = [("C", [(x, 50), (x + a, r.uniform(38, 55)), (x + a, r.uniform(225, 242)), (x, 230)])]
    return [spine, bowl]


def skel_E(r):
    x, ym = r.uniform(80, 100), r.uniform(125, 155)
    wt, wm, wb = r.uniform(85, 115), r.uniform(60, 100), r.uniform(85, 120)
    arms = [[("L", [(x, 50), (x + wt, 50)])], [("L", [(x, ym), (x + wm, ym)])],
            [("L", [(x, 230), (x + wb, 230)])]]
    if r.random() < 0.4:  # top arm + spine + bottom arm as one stroke
        return [[("L", [(x + wt, 50), (x, 50)]), ("L", [(x, 50), (x, 230)]), ("L", [(x, 230), (x + wb, 230)])],
                arms[1]]
    return [[("L", [(x, 50), (x, 230)])]] + arms


def skel_H(r):
    xl, xr, yb = r.uniform(70, 92), r.uniform(188, 210), r.uniform(125, 155)
    return [[("L", [(xl, 50), (xl, 230)])], [("L", [(xr, 50), (xr, 230)])],
            [("L", [(xl, yb), (xr, yb)])]]


def skel_O(r):
    cx, cy = 140, 140
    rx, ry = r.uniform(58, 80), r.uniform(84, 92)
    a0 = math.radians(r.uniform(-120, -60))  # start near the top
    over = math.radians(r.uniform(-5, 30))
    sgn = -1 if r.random() < 0.6 else 1  # counter-clockwise more common
    return [arc_beziers(cx, cy, rx, ry, a0, a0 + sgn * (2 * math.pi + over))]


def skel_P(r):
    x, yb = r.uniform(80, 100), r.uniform(120, 155)
    a = r.uniform(90, 135)
    return [[("L", [(x, 50), (x, 230)])],
            [("C", [(x, 50), (x + a, r.uniform(35, 55)), (x + a, yb + r.uniform(-5, 10)), (x, yb)])]]


def skel_R(r):
    strokes = skel_P(r)
    x, yb = strokes[1][0][1][0][0], strokes[1][0][1][3][1]
    lx = x + (r.uniform(0, 45) if r.random() < 0.7 else 0.0)
    foot = (r.uniform(185, 215), 230)
    if r.random() < 0.25:  # slightly curved leg
        leg = [("C", [(lx, yb), (lx + 40, yb + 20), (foot[0] - 30, 200), foot])]
    else:
        leg = [("L", [(lx, yb), foot])]
    return strokes + [leg]


def skel_S(r):
    w = r.uniform(85, 115)
    l, rr = 140 - w / 2, 140 + w / 2
    ym = r.uniform(125, 150)
    return [[("C", [(rr + 5, 80), (rr - 15, 40), (l, 38), (l, 92)]),
             ("C", [(l, 92), (l, ym - 5), (rr, ym - 10), (rr, ym + 45)]),
             ("C", [(rr, ym + 45), (rr, 242), (l + 10, 245), (l - 10, 200)])]]


SKELETONS = [skel_A, skel_B, skel_C, skel_D, skel_E, skel_H, skel_O, skel_P, skel_R, skel_S]


def perturb_strokes(strokes, r, jitter=12.0, sloppy=False):
    """Jitter every control point, keeping points that coincide (junctions) together
    unless the sample is 'sloppy', in which case stroke endpoints drift apart and
    lines may overshoot."""
    cache = {}

    def jit(p):
        key = (round(p[0], 3), round(p[1], 3))
        if key not in cache:
            cache[key] = (p[0] + r.uniform(-jitter, jitter), p[1] + r.uniform(-jitter, jitter))
        return cache[key]

    out = []
    for stroke in strokes:
        ns = []
        for kind, ctrl in stroke:
            ns.append([kind, [jit(p) for p in ctrl]])
        if sloppy:
            for end in (0, -1):
                seg = ns[end]
                idx = 0 if end == 0 else -1
                p = seg[1][idx]
                if seg[0] == "L" and r.random() < 0.5:  # overshoot along the line
                    q = seg[1][1] if idx == 0 else seg[1][0]
                    v = np.subtract(p, q)
                    v = v / (np.linalg.norm(v) + 1e-9) * r.uniform(5, 22)
                    p = (p[0] + v[0], p[1] + v[1])
                else:  # gap / miss
                    p = (p[0] + r.uniform(-20, 20), p[1] + r.uniform(-14, 14))
                seg[1][idx] = p
        out.append([(k, c) for k, c in ns])
    return out


def affine_strokes(strokes, r):
    rot = math.radians(r.uniform(-12, 12))
    shear = r.uniform(-0.2, 0.2)
    sx, sy = r.uniform(0.75, 1.15), r.uniform(0.75, 1.15)
    if r.random() < 0.3:  # sometimes a small letter: same pen, so relatively thicker strokes
        g = r.uniform(0.55, 0.85)
        sx, sy = sx * g, sy * g
    tx, ty = r.uniform(-30, 30), r.uniform(-30, 30)
    c, s = math.cos(rot), math.sin(rot)
    # M = R @ Shear @ Scale about the canvas centre
    M = np.array([[c, -s], [s, c]]) @ np.array([[1, shear], [0, 1]]) @ np.diag([sx, sy])
    ctr = np.array([CANVAS / 2, CANVAS / 2])

    def f(p):
        q = M @ (np.asarray(p) - ctr) + ctr + np.array([tx, ty])
        return (float(q[0]), float(q[1]))

    return [[(k, [f(p) for p in ctrl]) for k, ctrl in stroke] for stroke in strokes]


def fit_polys(polys, width, margin=6):
    """Shift (and if needed shrink) polylines so the stroke stays on the canvas."""
    allp = np.concatenate(polys)
    lo, hi = allp.min(0) - width / 2, allp.max(0) + width / 2
    span = (hi - lo).max()
    avail = CANVAS - 2 * margin
    if span > avail:
        k = avail / span
        c = (lo + hi) / 2
        polys = [(p - c) * k + c for p in polys]
        allp = np.concatenate(polys)
        lo, hi = allp.min(0) - width / 2, allp.max(0) + width / 2
    shift = np.zeros(2)
    for i in range(2):
        if lo[i] < margin:
            shift[i] = margin - lo[i]
        elif hi[i] > CANVAS - margin:
            shift[i] = CANVAS - margin - hi[i]
    return [p + shift for p in polys]


def add_tremor(polys, r):
    """Low-frequency hand wobble along each polyline (a few px)."""
    out = []
    for p in polys:
        if len(p) < 2:
            out.append(p)
            continue
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]) / 100.0
        d = np.zeros_like(p)
        for _ in range(3):
            f, amp = r.uniform(0.3, 2.0), r.uniform(0.0, 2.5)
            d[:, 0] += amp * np.sin(2 * math.pi * f * s + r.uniform(0, 2 * math.pi))
            d[:, 1] += amp * np.sin(2 * math.pi * f * s + r.uniform(0, 2 * math.pi))
        out.append(p + d)
    return out


def make_stroke_sample(args):
    base, i = args
    r = np.random.default_rng([base, i])
    rr = _PyRng(r)
    label = i % len(CLASSES)
    strokes = SKELETONS[label](rr)
    sloppy = rr.random() < 0.3
    strokes = perturb_strokes(strokes, rr, jitter=12.0, sloppy=sloppy)
    strokes = affine_strokes(strokes, rr)
    width = rr.uniform(14, 30)
    polys = fit_polys(add_tremor(flatten_strokes(strokes), rr), width)
    img = render_polylines(polys, width)
    return preprocess(img), label


class _PyRng:
    """Small adapter so skeleton code reads like random.Random."""

    def __init__(self, g):
        self.g = g

    def uniform(self, a, b):
        return float(self.g.uniform(a, b))

    def random(self):
        return float(self.g.random())

    def integers(self, a, b):
        return int(self.g.integers(a, b))


# ----------------------------------------------------------------------------
# Font-rendered letters
# ----------------------------------------------------------------------------
FONT_DIRS = ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts"]
# Symbol / decorative / script-only / non-Latin-script / math-symbol fonts.
FONT_EXCLUDE = [
    "braille", "symbol", "webdings", "wingdings", "zapfdingbats", "dingbat", "lastresort", "keyboard",
    "emoji", "ornament", "zapfino", "snellroundhand", "brush script", "savoye", "partylet", "trattatello",
    "signpainter", "apple chancery", "adtnumeric", "sfcamera", "cjksymbolsfallback", "stixsiz", "stixint",
    "stixnonuni", "stixvar", "stixtwomath", "mishafi", "diwan", "decotype", "notonastaliq", "farisi",
    # non-Latin scripts (their Latin glyphs, if any, are borrowed/duplicated)
    "noto", "ヒラギノ", "hiragino", "al nile", "al tarikh", "albayan", "baghdad", "beirut", "damascus",
    "farah", "geezapro", "kufistandard", "muna", "nadeem", "raanana", "newpeninim", "sana", "waseem",
    "sfarabic", "sfhebrew", "sfarmenian", "sfgeorgian", "sfindia", "mshtakan", "bangla", "devanagari",
    "gujarati", "gurmukhi", "inaimathi", "kannada", "khmer", "lao ", "malayalam", "myanmar", "oriya",
    "sinhala", "tamil", "telugu", "kohinoor", "muktamahee", "shree714", "ayuthaya", "krungthep", "sathu",
    "silom", "thonburi", "sukhumvit", "applegothic", "applemyungjo", "applesdgothic", "aquakana", "stheiti",
    "songti", "nisc18030", "kailasa", "kokonor", "kefa", "plantagenet", "euphemia", "galvji", "arialhb",
    "arial unicode", "lucidagrande",
]
MAX_FACES_PER_FILE = 6
FONT_SIZE = 170
FONT_BOX = 400


def list_font_faces():
    faces = []
    for d in FONT_DIRS:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            path = os.path.join(d, fn)
            if not os.path.isfile(path) or not fn.lower().endswith((".ttf", ".ttc", ".otf")):
                continue
            low = fn.lower()
            if any(k in low for k in FONT_EXCLUDE):
                continue
            n = 0
            while n < 64:
                try:
                    ImageFont.truetype(path, 20, index=n)
                except Exception:
                    break
                n += 1
                if not low.endswith(".ttc"):
                    break
            if n == 0:
                continue
            idxs = list(range(n))
            if n > MAX_FACES_PER_FILE:
                idxs = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, MAX_FACES_PER_FILE)))
            faces += [(path, i) for i in idxs]
    return faces


def glyph_mask(font, ch):
    im = Image.new("L", (FONT_BOX, FONT_BOX), 0)
    ImageDraw.Draw(im).text((FONT_BOX / 2, FONT_BOX / 2), ch, fill=255, font=font, anchor="mm")
    return np.asarray(im)


def check_face(face):
    """Return the 10 preprocessed glyphs if the face has real, distinct glyphs, else None."""
    path, idx = face
    try:
        font = ImageFont.truetype(path, FONT_SIZE, index=idx)
        name = " ".join(x for x in font.getname() if x)
    except Exception:
        return None
    lname = name.lower()
    if any(k in lname for k in FONT_EXCLUDE):
        return None
    try:
        notdefs = [glyph_mask(font, ch) for ch in ("͸", "\U000E0FFF", "￾")]
        masks = [glyph_mask(font, ch) for ch in CLASSES]
    except Exception:
        return None
    for m in masks:
        if (m > 128).sum() < 100:
            return None
        if any(np.array_equal(m, nd) for nd in notdefs):
            return None
    fp = np.stack([preprocess(m / 255.0) for m in masks])  # preprocess crops, so canvas size is irrelevant
    for i in range(len(fp)):
        for j in range(i + 1, len(fp)):
            if np.abs(fp[i] - fp[j]).mean() < 0.01:  # two letters share one glyph -> placeholder font
                return None
    return name, font.getname()[0], fp


_FONT_CACHE = {}


def make_font_sample(args):
    base, i, path, idx, label = args
    r = np.random.default_rng([base, i])
    key = (path, idx)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, FONT_SIZE, index=idx)
    font = _FONT_CACHE[key]
    m = Image.fromarray(glyph_mask(font, CLASSES[label]))
    bbox = m.getbbox()
    g = m.crop(bbox)
    # small rotation / shear
    if r.random() < 0.7:
        g = g.rotate(float(r.uniform(-10, 10)), resample=Image.BICUBIC, expand=True)
    if r.random() < 0.4:
        sh = float(r.uniform(-0.18, 0.18))
        w, h = g.size
        g = g.transform((w + int(abs(sh) * h) + 2, h), Image.AFFINE,
                        (1, sh, -sh * h if sh > 0 else 0, 0, 1, 0), resample=Image.BICUBIC)
    g = g.crop(g.getbbox())
    w, h = g.size
    target = float(r.uniform(140, 230))
    k = min(target / max(w, h), 260.0 / w, 260.0 / h)
    g = g.resize((max(1, int(round(w * k))), max(1, int(round(h * k)))), Image.BICUBIC)
    canvas = Image.new("L", (CANVAS, CANVAS), 0)
    w, h = g.size
    ox = int((CANVAS - w) / 2 + r.uniform(-0.4, 0.4) * (CANVAS - w) / 2)
    oy = int((CANVAS - h) / 2 + r.uniform(-0.4, 0.4) * (CANVAS - h) / 2)
    canvas.paste(g, (ox, oy))
    dil = int(r.choice([1, 1, 3, 5, 7, 9, 11, 13]))
    if dil > 1:
        canvas = canvas.filter(ImageFilter.MaxFilter(dil))
    return preprocess(np.asarray(canvas, dtype=np.float32) / 255.0), label


# ----------------------------------------------------------------------------
# Hand-drawn sanity letters (look-alikes of B)
# ----------------------------------------------------------------------------
LOOKALIKES = {
    "P": ([[("L", [(90, 50), (90, 230)])],
           [("C", [(90, 50), (205, 45), (205, 140), (90, 140)])]], "P"),
    "R": ([[("L", [(90, 50), (90, 230)])],
           [("C", [(90, 50), (205, 45), (205, 140), (90, 140)])],
           [("L", [(120, 140), (200, 230)])]], "R"),
    "D": ([[("L", [(90, 50), (90, 230)])],
           [("C", [(90, 50), (240, 45), (240, 235), (90, 230)])]], "D"),
    "E": ([[("L", [(90, 50), (90, 230)])], [("L", [(90, 50), (190, 50)])],
           [("L", [(90, 140), (170, 140)])], [("L", [(90, 230), (195, 230)])]], "E"),
    "B (thin pen 14)": (DEFAULT_B, "B"),
    "B (thick pen 30)": (DEFAULT_B, "B"),
}
LOOKALIKE_WIDTH = {"B (thin pen 14)": 14, "B (thick pen 30)": 30}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def save_grid(X, y, path, n_per_class=12):
    rows = []
    for c in range(len(CLASSES)):
        idx = np.where(y == c)[0][:n_per_class]
        tiles = [X[i] for i in idx] + [np.zeros((28, 28), np.float32)] * (n_per_class - len(idx))
        rows.append(np.concatenate([np.pad(t, 1, constant_values=0.3) for t in tiles], axis=1))
    g = np.concatenate(rows, axis=0)
    Image.fromarray((g * 255).astype(np.uint8)).resize((g.shape[1] * 3, g.shape[0] * 3), Image.NEAREST).save(path)


def confusion(y, p, k=10):
    cm = np.zeros((k, k), dtype=int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    return cm


def print_cm(cm, title):
    print(f"\n{title} (rows = true, cols = predicted)")
    print("     " + " ".join(f"{c:>4}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"{c:>4} " + " ".join(f"{v:>4}" for v in cm[i]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--preview", default=None, help="directory for sample PNG grids (optional)")
    ap.add_argument("--stroke-train", type=int, default=28000)
    ap.add_argument("--stroke-val", type=int, default=3000)
    ap.add_argument("--font-train", type=int, default=28000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model",
                                                     "letters_cnn.json"))
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    t0 = time.time()

    # ---- fonts ----
    faces = list_font_faces()
    with Pool(args.workers) as pool:
        checked = pool.map(check_face, faces, chunksize=4)
    good, fps, seen_names = [], [], set()
    for face, res in zip(faces, checked):
        if res is None:
            continue
        name, family, fp = res
        if name in seen_names:
            continue
        # drop near-duplicate designs (same Latin glyphs shipped in several files)
        if fps and min(np.abs(fp - q).mean() for q in fps) < 0.01:
            continue
        seen_names.add(name)
        good.append((face, family))
        fps.append(fp)
    # Hold out whole font families (grouped by the first word of the family name, so
    # e.g. "Avenir" and "Avenir Next", or "Arial" and "Arial Narrow", land on the same
    # side) until ~15% of faces are held out -- no sibling weights leak into validation.
    def fam_key(fam):
        return fam.split()[0].lower()

    n_files = len(set(f[0] for f, _ in good))
    groups = sorted(set(fam_key(fam) for _, fam in good))
    rs = np.random.default_rng(SEED)
    val_groups = set()
    for gi in rs.permutation(len(groups)):
        if sum(fam_key(fam) in val_groups for _, fam in good) >= 0.15 * len(good):
            break
        val_groups.add(groups[gi])
    train_faces = [f for f, fam in good if fam_key(fam) not in val_groups]
    val_faces = [f for f, fam in good if fam_key(fam) in val_groups]
    print(f"fonts: {len(faces)} candidate faces -> {len(good)} usable faces from {n_files} files in "
          f"{len(groups)} family groups; held out {len(val_groups)} groups ({len(val_faces)} faces): "
          f"{', '.join(sorted(val_groups))}  [{time.time() - t0:.1f}s]")

    # ---- generate data ----
    font_jobs = []
    per = int(math.ceil(args.font_train / (len(train_faces) * 10)))
    i = 0
    for face in train_faces:
        for rep in range(per):
            for c in range(10):
                font_jobs.append((101, i, face[0], face[1], c))
                i += 1
    rs.shuffle(font_jobs)
    font_jobs = sorted(font_jobs[:args.font_train], key=lambda j: (j[2], j[3]))
    font_val_jobs = []
    for face in val_faces:
        for rep in range(3):
            for c in range(10):
                font_val_jobs.append((202, len(font_val_jobs), face[0], face[1], c))

    with Pool(args.workers) as pool:
        st = pool.map(make_stroke_sample, [(1, k) for k in range(args.stroke_train)], chunksize=64)
        sv = pool.map(make_stroke_sample, [(2, k) for k in range(args.stroke_val)], chunksize=64)
        ft = pool.map(make_font_sample, font_jobs, chunksize=32)
        fv = pool.map(make_font_sample, font_val_jobs, chunksize=32)

    def stack(lst):
        return np.stack([a for a, _ in lst]).astype(np.float32), np.array([b for _, b in lst], dtype=np.int64)

    Xst, yst = stack(st)
    Xsv, ysv = stack(sv)
    Xft, yft = stack(ft)
    Xfv, yfv = stack(fv)
    Xtr = np.concatenate([Xst, Xft])
    ytr = np.concatenate([yst, yft])
    print(f"data: train {len(Xtr)} (stroke {len(Xst)}, font {len(Xft)}); val stroke {len(Xsv)}, "
          f"val font {len(Xfv)}  [{time.time() - t0:.1f}s]")

    default_b_img = render_strokes(DEFAULT_B, DEFAULT_B_WIDTH)
    default_b = preprocess(default_b_img)

    if args.preview:
        os.makedirs(args.preview, exist_ok=True)
        save_grid(Xst, yst, os.path.join(args.preview, "stroke_train.png"))
        save_grid(Xsv, ysv, os.path.join(args.preview, "stroke_val.png"))
        save_grid(Xft[np.random.default_rng(0).permutation(len(Xft))], yft[np.random.default_rng(0).permutation(len(Xft))],
                  os.path.join(args.preview, "font_train.png"))
        save_grid(Xfv, yfv, os.path.join(args.preview, "font_val.png"))
        Image.fromarray((default_b_img * 255).astype(np.uint8)).save(os.path.join(args.preview, "default_b_280.png"))
        Image.fromarray((default_b * 255).astype(np.uint8)).resize((280, 280), Image.NEAREST).save(
            os.path.join(args.preview, "default_b_28.png"))

    # ---- model ----
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
            self.conv2 = nn.Conv2d(4, 8, 3, padding=1)
            self.fc = nn.Linear(392, 10)
            self.drop = nn.Dropout(0.15)
            with torch.no_grad():
                self.conv1.weight.copy_(torch.tensor(CONV1_W, dtype=torch.float32).unsqueeze(1))
                self.conv1.bias.zero_()
            for p in self.conv1.parameters():
                p.requires_grad_(False)

        def forward(self, x):
            x = F.max_pool2d(F.relu(self.conv1(x)), 2)
            x = F.max_pool2d(F.relu(self.conv2(x)), 2)
            x = x.flatten(1)
            return self.fc(self.drop(x))

    net = Net()
    trained = [p for p in net.parameters() if p.requires_grad]
    n_trained = sum(p.numel() for p in trained)
    n_total = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(trained, lr=4e-3, weight_decay=1e-4)
    Xtr_t, ytr_t = torch.from_numpy(Xtr).unsqueeze(1), torch.from_numpy(ytr)
    bs = 128
    steps = args.epochs * int(math.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps, pct_start=0.15)
    blur_k = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 16.0
    g = torch.Generator().manual_seed(SEED)

    def augment(x):
        n = x.shape[0]
        # random +-1 px shift (zero fill)
        xp = F.pad(x, (1, 1, 1, 1))
        dy = torch.randint(0, 3, (n,), generator=g)
        dx = torch.randint(0, 3, (n,), generator=g)
        rows = (torch.arange(28).view(1, 28) + dy.view(n, 1))  # n x 28
        cols = (torch.arange(28).view(1, 28) + dx.view(n, 1))
        x = xp[torch.arange(n).view(n, 1, 1), 0, rows.view(n, 28, 1), cols.view(n, 1, 28)].unsqueeze(1)
        # light blur on ~30%
        m = (torch.rand(n, generator=g) < 0.3).view(n, 1, 1, 1).float()
        xb = F.conv2d(x, blur_k, padding=1)
        x = m * xb + (1 - m) * x
        # random intensity scale on ~30% (thin/faint strokes)
        s = torch.where(torch.rand(n, generator=g) < 0.3, 0.7 + 0.3 * torch.rand(n, generator=g), torch.ones(n))
        return (x * s.view(n, 1, 1, 1)).clamp(0, 1)

    def predict(X):
        net.eval()
        with torch.no_grad():
            out = []
            for k in range(0, len(X), 2048):
                out.append(net(torch.from_numpy(X[k:k + 2048]).unsqueeze(1)))
            return torch.cat(out)

    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        tot, correct, loss_sum = 0, 0, 0.0
        for k in range(0, len(perm), bs):
            idx = perm[k:k + bs]
            xb, yb = augment(Xtr_t[idx]), ytr_t[idx]
            logits = net(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
            tot += len(idx)
        if ep % 5 == 4 or ep == args.epochs - 1:
            vs = (predict(Xsv).argmax(1).numpy() == ysv).mean()
            vf = (predict(Xfv).argmax(1).numpy() == yfv).mean()
            print(f"epoch {ep + 1:>2}: loss {loss_sum / tot:.4f}  train(aug) {correct / tot:.4f}  "
                  f"val stroke {vs:.4f}  val font {vf:.4f}  [{time.time() - t0:.1f}s]")

    # ---- round weights to 5 dp, re-evaluate with the exported numbers ----
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.round(p * 1e5) / 1e5)

    ptr = predict(Xtr).argmax(1).numpy()
    psv = predict(Xsv).argmax(1).numpy()
    pfv = predict(Xfv).argmax(1).numpy()
    acc_tr = float((ptr == ytr).mean())
    acc_sv = float((psv == ysv).mean())
    acc_fv = float((pfv == yfv).mean())
    acc_st = float((ptr[:len(yst)] == yst).mean())
    acc_ft = float((ptr[len(yst):] == yft).mean())
    print(f"\nFINAL (rounded weights): train {acc_tr:.4f} (stroke {acc_st:.4f}, font {acc_ft:.4f})  "
          f"val stroke {acc_sv:.4f}  val font {acc_fv:.4f}")
    cm_s, cm_f = confusion(ysv, psv), confusion(yfv, pfv)
    print_cm(cm_s, "Confusion, validation strokes")
    print_cm(cm_f, "Confusion, validation fonts (held-out font families)")

    # ---- sanity checks ----
    default_b_in = np.round(default_b.astype(np.float64), 4)
    with torch.no_grad():
        net.eval()
        db_logits = net(torch.tensor(default_b_in, dtype=torch.float32).view(1, 1, 28, 28))[0]
        db_probs = torch.softmax(db_logits, 0)
    print("\nDefault B probs: " + "  ".join(f"{c}={p:.4f}" for c, p in zip(CLASSES, db_probs.tolist())))
    print("Look-alike sanity checks:")
    sanity_ok = db_probs.argmax().item() == CLASSES.index("B")
    for name, (strokes, want) in LOOKALIKES.items():
        x = preprocess(render_strokes(strokes, LOOKALIKE_WIDTH.get(name, DEFAULT_B_WIDTH)))
        with torch.no_grad():
            pr = torch.softmax(net(torch.from_numpy(x).view(1, 1, 28, 28))[0], 0)
        top = pr.argmax().item()
        ok = CLASSES[top] == want
        sanity_ok &= ok
        print(f"  {name:<18} -> {CLASSES[top]} ({pr[top]:.3f}); P(B)={pr[1]:.3f}  {'OK' if ok else 'FAIL'}")

    # ---- export ----
    def r5(t):
        return np.round(t.detach().numpy().astype(np.float64), 5).tolist()

    out = {
        "classes": CLASSES,
        "input": {"size": 28, "note": "white stroke on black, values 0..1, MNIST-style centering"},
        "conv1": {"names": CONV1_NAMES, "w": r5(net.conv1.weight), "b": r5(net.conv1.bias)},
        "conv2": {"w": r5(net.conv2.weight), "b": r5(net.conv2.bias)},
        "fc": {"w": r5(net.fc.weight), "b": r5(net.fc.bias)},
        "meta": {
            "params_trained": int(n_trained),
            "params_total": int(n_total),
            "train_samples": int(len(Xtr)),
            "val_stroke_acc": round(acc_sv, 4),
            "val_font_acc": round(acc_fv, 4),
            "fonts_used": int(len(good)),
            "trained": "2026-11-30",
        },
        "check": {
            "note": "default_b_input is the preprocessed default B (pen 22) rounded to 4 dp; "
                    "logits/probs are computed from exactly that rounded input and the exported weights",
            "default_b_input": default_b_in.tolist(),
            "default_b_logits": [round(v, 6) for v in db_logits.tolist()],
            "default_b_probs": [round(v, 6) for v in db_probs.tolist()],
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"\nwrote {os.path.abspath(args.out)} ({os.path.getsize(args.out) / 1024:.1f} KB); "
          f"params trained {n_trained}, total {n_total}; fonts used {len(good)} "
          f"({len(train_faces)} train / {len(val_faces)} val faces); total time {time.time() - t0:.1f}s")
    if not sanity_ok:
        print("WARNING: a sanity check failed", file=sys.stderr)


if __name__ == "__main__":
    main()
