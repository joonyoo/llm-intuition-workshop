#!/usr/bin/env python3
"""Make the black-and-white "letter B" convolution GIFs for the workshop.

These are B-letter counterparts to the animations in Pinecone's CNN article
(cnn-4 3D sliding window, cnn-5 filter size, cnn-6 stride, cnn-8 padding) plus
animated versions of its static multiply-then-sum and pooling figures, and an
MNIST-style "pixels to numbers" intro. Everything is grayscale: no color.

Output (960x540, infinite loop) goes to <repo>/assets/gifs/:

  b_conv_3d.gif            3D (oblique axonometric) view: 3x3 vertical filter over the 7x7 B -> 5x5 map
  b_multiply_sum.gif       patch (*) filter -> products -> sum, for 3 window positions
  b_filter_size.gif        2x2 filter -> 6x6 map vs 3x3 filter -> 5x5 map
  b_stride.gif             stride 1 -> 5x5 map vs stride 2 -> 3x3 map
  b_padding.gif            zero padding 7x7 -> 9x9, then horizontal filter with/without padding
  b_pooling.gif            2x2 max vs average pooling, stride 2, 6x6 -> 3x3
  b_pixels_to_numbers.gif  drawn B -> 28x28 MNIST-style grid -> a 7x7 close-up of the values

How to run (from the repo root; needs only Python 3 + Pillow, no numpy):
    python3 tools/make_cnn_gifs.py              # writes all GIFs
    python3 tools/make_cnn_gifs.py padding 3d   # only GIFs whose name contains a word
    python3 tools/make_cnn_gifs.py --frames DIR # also dump a few PNG frames per GIF

Conventions
  * Image pixels are MNIST-style: 1 = white stroke, 0 = black background.
  * Convolution is cross-correlation (no kernel flip), stride/padding as labelled.
  * Computed values are shown as gray with the number printed on top. The gray is a
    LINEAR map from a fixed value range to 0 (black) .. 255 (white):
        gray(v) = round(255 * (v - lo) / (hi - lo)), clamped to [0, 255]
    with (lo, hi) =
        3x3 stroke filters (|weights| sum to 12):  (-6, 6)   -> 0 is mid gray
        2x2 filter [[-1,1],[-1,1]]:               (-2, 2)
        filter weights and per-pixel products:    (-2, 2)
        pooling input/output (after ReLU):        (0, 6)    -> 0 is black
    The printed number is black on light cells (gray >= 128) and white on dark ones.
  * The cell being computed gets a thick black outline with a thin white core (so it
    shows on black and on white cells); finished cells keep their gray.
  * Frames are drawn at 2x and downsampled (antialiasing), then posterized to 32 gray
    levels so the GIF palette is small. Nothing is random; the seed is fixed anyway.
"""

import math
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

random.seed(0)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "assets", "gifs")

# ----------------------------------------------------------------------------
# Data and the convolution maths
# ----------------------------------------------------------------------------
B7 = [
    [0, 1, 1, 1, 1, 0, 0],
    [0, 1, 0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 0],
    [0, 1, 0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 0],
]
VERT = [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]]
HORZ = [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]]
F2 = [[-1, 1], [-1, 1]]


def conv2d(img, k, stride=1):
    n, m = len(img), len(k)
    o = (n - m) // stride + 1
    return [[sum(img[i * stride + a][j * stride + b] * k[a][b] for a in range(m) for b in range(m))
             for j in range(o)] for i in range(o)]


def pad(img, p=1):
    n = len(img[0])
    z = [[0] * (n + 2 * p) for _ in range(p)]
    return z + [[0] * p + list(r) + [0] * p for r in img] + [row[:] for row in z]


def relu(m):
    return [[max(0, v) for v in r] for r in m]


def pool(m, kind):
    o = len(m) // 2
    out = []
    for i in range(o):
        row = []
        for j in range(o):
            vals = [m[2 * i + a][2 * j + b] for a in range(2) for b in range(2)]
            row.append(max(vals) if kind == "max" else sum(vals) / 4.0)
        out.append(row)
    return out


MAP_V = conv2d(B7, VERT)                      # 5x5
MAP_F2 = conv2d(B7, F2)                       # 6x6
MAP_V_S2 = conv2d(B7, VERT, 2)                # 3x3
MAP_H = conv2d(B7, HORZ)                      # 5x5
MAP_H_PAD = conv2d(pad(B7), HORZ)             # 7x7
MAP_V_PAD = conv2d(pad(B7), VERT)             # 7x7

assert all(row == [5, -2, 0, -1, 3] for row in MAP_V), MAP_V
assert all(row == [5, 0, 3] for row in MAP_V_S2), MAP_V_S2
assert len(MAP_F2) == 6 and len(MAP_H_PAD) == 7

# Pooling input. The spec's first choice is ReLU of the 6x6 map from the 2x2 filter;
# it is 28/36 zeros, so we use the fallback: ReLU of the padded vertical-filter 7x7
# map, cropped to its top-left 6x6.
_F2_ZEROS = sum(v <= 0 for r in MAP_F2 for v in r)
POOL_IN = [r[:6] for r in relu(MAP_V_PAD)[:6]]
POOL_MAX = pool(POOL_IN, "max")
POOL_AVG = pool(POOL_IN, "avg")

# ----------------------------------------------------------------------------
# Drawing infrastructure
# ----------------------------------------------------------------------------
W, H = 960, 540
SS = 2                      # supersampling factor
BG = 247                    # #F7F7F5-ish very light gray (grayscale)
INK = 0
PAPER = 255
GRID = 120                  # grid lines (visible on black and on white cells)
GRID_EMPTY = 175            # grid lines of not-yet-computed cells
MUTED = 85                  # secondary text
CAPTION_TOP = 500
CAPTION_BG = 232
LINE_W = 1.5                # grid line weight
FOCUS_W = 4.0               # current-cell outline (about 2.7x the grid weight)
FOCUS_CORE = 1.4            # thin white core inside it
LEVELS = 32

HELV = "/System/Library/Fonts/HelveticaNeue.ttc"
MENLO = "/System/Library/Fonts/Menlo.ttc"
FALLBACK = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
HELV_IDX = {"regular": 0, "bold": 1, "medium": 10, "light": 7, "italic": 2}
NO_HELV = set("→⊙←↓↑")  # arrows and (.) are missing from Helvetica Neue
MINUS = "−"
TIMES = "×"
ARROW = "→"
DOT = "·"

_fonts = {}


def font(size, weight="regular", mono=False):
    key = (size, weight, mono)
    if key not in _fonts:
        if mono:
            _fonts[key] = ImageFont.truetype(MENLO, int(round(size * SS)), index=1 if weight == "bold" else 0)
        elif weight == "fallback":
            _fonts[key] = ImageFont.truetype(FALLBACK, int(round(size * SS)))
        else:
            _fonts[key] = ImageFont.truetype(HELV, int(round(size * SS)), index=HELV_IDX[weight])
    return _fonts[key]


def text_width(s, size, weight="regular", mono=False):
    if mono:
        return font(size, weight, True).getlength(s) / SS
    return sum(f.getlength(run) for run, f in _runs(s, size, weight)) / SS


def _runs(s, size, weight):
    runs, cur, cur_fb = [], "", None
    for ch in s:
        fb = ch in NO_HELV
        if cur and fb != cur_fb:
            runs.append((cur, font(size, "fallback") if cur_fb else font(size, weight)))
            cur = ""
        cur += ch
        cur_fb = fb
    if cur:
        runs.append((cur, font(size, "fallback") if cur_fb else font(size, weight)))
    return runs


def gray_lin(v, lo, hi):
    t = (v - lo) / float(hi - lo)
    return int(round(255 * min(1.0, max(0.0, t))))


def ink_on(g):
    return INK if g >= 128 else PAPER


def fmt(v, dp=0):
    s = "%.*f" % (dp, abs(v))
    if v < 0 and float(s) != 0:
        return MINUS + s
    return s


def lerp(a, b, t):
    return a + (b - a) * t


def ease(t):
    return t * t * (3 - 2 * t)


_LUT = [int(round(round(v * (LEVELS - 1) / 255.0) * 255.0 / (LEVELS - 1))) for v in range(256)]


class Frame:
    """A 960x540 grayscale frame; all coordinates are in output (1x) pixels."""

    def __init__(self, bg=BG):
        self.im = Image.new("L", (W * SS, H * SS), bg)
        self.d = ImageDraw.Draw(self.im)

    @staticmethod
    def _p(pts):
        return [(x * SS, y * SS) for x, y in pts]

    def rect(self, x0, y0, x1, y1, fill):
        self.d.rectangle([round(x0 * SS), round(y0 * SS), round(x1 * SS) - 1, round(y1 * SS) - 1], fill=fill)

    def box(self, x0, y0, x1, y1, color=INK, w=LINE_W):
        """Rectangle outline centred on the given edges."""
        hw = w * SS / 2.0
        self.d.rectangle([round(x0 * SS - hw), round(y0 * SS - hw), round(x1 * SS + hw) - 1, round(y1 * SS + hw) - 1],
                         outline=color, width=max(1, int(round(w * SS))))

    def focus(self, x0, y0, x1, y1):
        self.box(x0, y0, x1, y1, INK, FOCUS_W)
        self.box(x0, y0, x1, y1, PAPER, FOCUS_CORE)

    def line(self, pts, fill=INK, w=LINE_W, joint=None):
        self.d.line(self._p(pts), fill=fill, width=max(1, int(round(w * SS))), joint=joint)

    def poly(self, pts, fill=None):
        self.d.polygon(self._p(pts), fill=fill)

    def poly_outline(self, pts, color=INK, w=LINE_W):
        self.line(list(pts) + [pts[0]], color, w, joint="curve")

    def focus_poly(self, pts):
        self.poly_outline(pts, INK, FOCUS_W)
        self.poly_outline(pts, PAPER, FOCUS_CORE)

    def dashed(self, p0, p1, fill=INK, w=LINE_W, dash=6.0, gap=4.0):
        (x0, y0), (x1, y1) = p0, p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L == 0:
            return
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        s = 0.0
        while s < L:
            e = min(L, s + dash)
            self.line([(x0 + ux * s, y0 + uy * s), (x0 + ux * e, y0 + uy * e)], fill, w)
            s = e + gap

    def dashed_haloed(self, p0, p1, dash=5.0, gap=4.0):
        """Black dashes with a white edge, readable over black and white cells."""
        self.dashed(p0, p1, PAPER, 3.6, dash, gap)
        self.dashed(p0, p1, INK, 1.8, dash, gap)

    def dashed_box(self, x0, y0, x1, y1, color=INK, w=LINE_W, dash=6.0, gap=4.0):
        for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
            self.dashed(a, b, color, w, dash, gap)

    def ghost(self, x0, y0, x1, y1):
        """Dashed version of the focus outline (a window position that is skipped/impossible)."""
        for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
            self.dashed(a, b, INK, 3.0, 7, 5)
            self.dashed(a, b, PAPER, 1.0, 7, 5)

    def circle(self, cx, cy, r, outline=INK, w=LINE_W, fill=None):
        self.d.ellipse([(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS], outline=outline,
                       fill=fill, width=max(1, int(round(w * SS))))

    def arrow(self, p0, p1, color=INK, w=2.0, head=9.0):
        (x0, y0), (x1, y1) = p0, p1
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        bx, by = x1 - ux * head, y1 - uy * head
        self.line([(x0, y0), (bx + ux * 1.0, by + uy * 1.0)], color, w)
        px, py = -uy, ux
        self.poly([(x1, y1), (bx + px * head * 0.5, by + py * head * 0.5), (bx - px * head * 0.5, by - py * head * 0.5)],
                  fill=color)

    def text(self, x, y, s, size, weight="regular", mono=False, fill=INK, anchor="la"):
        if mono or not any(ch in NO_HELV for ch in s):
            self.d.text((x * SS, y * SS), s, font=font(size, weight, mono), fill=fill, anchor=anchor)
            return
        runs = _runs(s, size, weight)
        total = sum(f.getlength(r) for r, f in runs)
        asc, desc = font(size, weight).getmetrics()
        hx, vy = anchor[0], anchor[1]
        cx = x * SS - {"l": 0, "m": total / 2.0, "r": total}[hx]
        base = {"s": y * SS, "m": y * SS + (asc - desc) / 2.0, "a": y * SS + asc, "t": y * SS + asc,
                "d": y * SS - desc, "b": y * SS - desc}[vy]
        for r, f in runs:
            self.d.text((cx, base), r, font=f, fill=fill, anchor="ls")
            cx += f.getlength(r)

    def caption(self, s, size=16, weight="regular"):
        self.rect(0, CAPTION_TOP, W, H, CAPTION_BG)
        self.line([(0, CAPTION_TOP), (W, CAPTION_TOP)], 200, 1)
        self.text(W / 2, (CAPTION_TOP + H) / 2, s, size, weight, anchor="mm")

    def paste(self, img, x, y):
        """Paste an L image given at 1x size (it is scaled to SS)."""
        if SS != 1:
            img = img.resize((img.width * SS, img.height * SS), Image.NEAREST)
        self.im.paste(img, (int(round(x * SS)), int(round(y * SS))))

    def paste_hires(self, img, x, y):
        """Paste an L image that is already at SS resolution."""
        self.im.paste(img, (int(round(x * SS)), int(round(y * SS))))

    def done(self):
        im = self.im.resize((W, H), Image.LANCZOS) if SS != 1 else self.im
        return im.point(_LUT)


def save_gif(name, frames):
    """frames: list of (PIL L image, duration ms). L frames are saved with a grayscale
    palette; optimize=True trims it to the <= 32 levels actually used, and Pillow only
    stores the changed rectangle of each frame."""
    imgs = [im for im, _ in frames]
    durs = [int(round(d / 10.0)) * 10 for _, d in frames]
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durs, loop=0, optimize=True, disposal=1)
    # round-trip check: every decoded frame must equal what we drew
    chk = Image.open(path)
    from PIL import ImageChops
    k = 0
    for i in range(chk.n_frames):
        chk.seek(i)
        dec = chk.convert("L")
        while k < len(imgs) and ImageChops.difference(dec, imgs[k]).getbbox() is None:
            k += 1
    assert k == len(imgs), "GIF round-trip mismatch in %s at frame %d" % (name, k)
    return path, Image.open(path).n_frames, sum(durs)


# ----------------------------------------------------------------------------
# Reusable 2D pieces
# ----------------------------------------------------------------------------
def draw_grid_lines(f, x0, y0, cell, rows, cols, color=GRID, w=LINE_W):
    for r in range(rows + 1):
        f.line([(x0, y0 + r * cell), (x0 + cols * cell, y0 + r * cell)], color, w)
    for c in range(cols + 1):
        f.line([(x0 + c * cell, y0), (x0 + c * cell, y0 + rows * cell)], color, w)


def draw_binary(f, x0, y0, cell, img, numbers=False, num_size=None, numbers_gray=False):
    """MNIST-style binary image: 0 = black cell, 1 = white cell."""
    rows, cols = len(img), len(img[0])
    for r in range(rows):
        for c in range(cols):
            g = PAPER if img[r][c] else INK
            f.rect(x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell, g)
            if numbers:
                ink = (150 if g == INK else 110) if numbers_gray else ink_on(g)
                f.text(x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell, str(img[r][c]), num_size or cell * 0.42,
                       mono=True, fill=ink, anchor="mm")
    draw_grid_lines(f, x0, y0, cell, rows, cols)


def draw_values(f, x0, y0, cell, vals, lo, hi, dp=0, num_size=None, rows=None, cols=None, bold=True,
                empty_color=GRID_EMPTY):
    """Grid of computed values; None = not computed yet (empty cell, light grid)."""
    rows = rows or len(vals)
    cols = cols or len(vals[0])
    any_empty = False
    for r in range(rows):
        for c in range(cols):
            v = vals[r][c]
            if v is None:
                any_empty = True
                continue
            g = gray_lin(v, lo, hi)
            f.rect(x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell, g)
            f.text(x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell, fmt(v, dp), num_size or cell * 0.42,
                   "bold" if bold else "regular", mono=True, fill=ink_on(g), anchor="mm")
    draw_grid_lines(f, x0, y0, cell, rows, cols, empty_color if any_empty else GRID)
    # redraw lines around filled cells darker so they stay crisp
    if any_empty:
        for r in range(rows):
            for c in range(cols):
                if vals[r][c] is not None:
                    f.box(x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell, GRID, LINE_W)


def empty_grid(n, m=None):
    return [[None] * (m or n) for _ in range(n)]


def cell_chip(f, x, y, cell, v, lo, hi, dp=0, num_size=None):
    """A single value cell with its top-left at (x, y)."""
    g = gray_lin(v, lo, hi)
    f.rect(x, y, x + cell, y + cell, g)
    f.box(x, y, x + cell, y + cell, INK, 2.0)
    f.text(x + cell / 2.0, y + cell / 2.0, fmt(v, dp), num_size or cell * 0.42, "bold", mono=True,
           fill=ink_on(g), anchor="mm")


def header(f, x, y, s, size=15):
    f.text(x, y, s, size, "medium", fill=MUTED, anchor="mm")


# ----------------------------------------------------------------------------
# GIF 1: 3D sliding window (cnn-4)
# ----------------------------------------------------------------------------
def gif_conv_3d():
    c = 46.0
    EU = (0.95 * c, 0.20 * c)       # screen step for +1 column (right, slightly down)
    EV = (0.36 * c, 0.52 * c)       # screen step for +1 row (down-right: floor seen from the front)
    OX, OY, Z = 300.0, 236.0, 182.0

    def P(u, v, z=0.0):
        return (OX + u * EU[0] + v * EV[0], OY + u * EU[1] + v * EV[1] - z)

    def cell_poly(col, row, z=0.0, size=1):
        return [P(col, row, z), P(col + size, row, z), P(col + size, row + size, z), P(col, row + size, z)]

    def draw_scene(f, step, filled, show_value):
        # bottom: the 7x7 B lying flat
        for r in range(7):
            for col in range(7):
                f.poly(cell_poly(col, r), fill=PAPER if B7[r][col] else INK)
        for k in range(8):
            f.line([P(0, k), P(7, k)], GRID, LINE_W)
            f.line([P(k, 0), P(k, 7)], GRID, LINE_W)
        if step is not None:
            i, j = divmod(step, 5)
            win = cell_poly(j, i, 0, 3)
            f.focus_poly(win)
            tgt = cell_poly(j + 1, i + 1, Z)
            for a, b in zip(win, tgt):
                f.dashed_haloed(a, b)
        # top: the 5x5 feature map floating above (plane cells 1..6), empty cells transparent
        for i in range(5):
            for j in range(5):
                v = filled[i][j]
                if v is None:
                    continue
                g = gray_lin(v, -6, 6)
                f.poly(cell_poly(j + 1, i + 1, Z), fill=g)
        for k in range(6):
            f.line([P(1, 1 + k, Z), P(6, 1 + k, Z)], GRID, LINE_W)
            f.line([P(1 + k, 1, Z), P(1 + k, 6, Z)], GRID, LINE_W)
        f.poly_outline(cell_poly(1, 1, Z, 5), 60, LINE_W)
        for i in range(5):
            for j in range(5):
                v = filled[i][j]
                if v is None:
                    continue
                g = gray_lin(v, -6, 6)
                cx, cy = P(j + 2, i + 2, Z)
                cx2, cy2 = P(j + 1, i + 1, Z)
                f.text((cx + cx2) / 2, (cy + cy2) / 2, fmt(v), 14, "bold", mono=True, fill=ink_on(g), anchor="mm")
        if step is not None:
            i, j = divmod(step, 5)
            f.focus_poly(cell_poly(j + 1, i + 1, Z))

        # labels
        bx, by = P(0, 5)
        f.text(bx - 24, by - 8, "input: the 7" + TIMES + "7 B", 16, "medium", anchor="rm")
        f.text(bx - 24, by + 12, "1 = white stroke, 0 = black", 13, fill=MUTED, anchor="rm")
        mx, my = P(6, 3.5, Z)
        f.text(mx + 22, my - 8, "feature map: 5" + TIMES + "5", 16, "medium", anchor="lm")
        f.text(mx + 22, my + 12, "gray = value (" + MINUS + "6 black, 6 white)", 13, fill=MUTED, anchor="lm")

        # filter inset, top-left
        fx, fy, fc = 40, 64, 34
        f.text(fx, fy - 22, "filter", 16, "medium", anchor="ls")
        f.text(fx + 50, fy - 22, "(vertical stroke)", 13, fill=MUTED, anchor="ls")
        draw_values(f, fx, fy, fc, VERT, -2, 2, num_size=15)
        f.box(fx, fy, fx + 3 * fc, fy + 3 * fc, INK, LINE_W)
        if step is not None:
            i, j = divmod(step, 5)
            f.text(fx, fy + 3 * fc + 34, "window at row %d, col %d" % (i + 1, j + 1), 14, fill=MUTED, anchor="ls")
            if show_value:
                f.text(fx, fy + 3 * fc + 62, "sum of products = " + fmt(MAP_V[i][j]), 16, "medium", anchor="ls")
        f.caption("3" + TIMES + "3 vertical-stroke filter " + DOT + " stride 1 " + DOT + " no padding "
                  + ARROW + " 5" + TIMES + "5 feature map")

    frames = []
    filled = empty_grid(5)
    f = Frame()
    draw_scene(f, None, filled, False)
    frames.append((f.done(), 1200))
    for step in range(25):
        i, j = divmod(step, 5)
        f = Frame()
        draw_scene(f, step, filled, False)
        frames.append((f.done(), 220))
        filled[i][j] = MAP_V[i][j]
        f = Frame()
        draw_scene(f, step, filled, True)
        frames.append((f.done(), 400))
    f = Frame()
    draw_scene(f, None, filled, False)
    frames.append((f.done(), 2600))
    return save_gif("b_conv_3d.gif", frames)


# ----------------------------------------------------------------------------
# GIF 2: multiply then sum (static figure, animated)
# ----------------------------------------------------------------------------
def gif_multiply_sum():
    cell = 48
    py = 132
    gap = 48
    px_patch = 40
    px_filt = px_patch + 3 * cell + gap
    px_prod = px_filt + 3 * cell + gap
    thumb_x, thumb_y, tc = 722, 84, 20
    out_x, out_y, oc = 722, 300, 34
    positions = [((1, 0), "Window on the spine"),
                 ((2, 2), "Window in the empty middle"),
                 ((3, 4), "Window on the bowl's right edge")]
    out = empty_grid(5)

    def products(i, j):
        return [[B7[i + a][j + b] * VERT[a][b] for b in range(3)] for a in range(3)]

    def expr(prods):
        terms = [v for r in prods for v in r if v != 0]
        s = ""
        for k, v in enumerate(terms):
            if k == 0:
                s += fmt(v)
            else:
                s += (" + " if v > 0 else " " + MINUS + " ") + str(abs(v))
        return s

    def scene(title, ij, nprod, show_sum, focus_k=None, chip=None, final=False):
        f = Frame()
        f.text(40, 52, title, 22, "bold", anchor="ls")
        header(f, px_patch + 1.5 * cell, py - 18, "patch of the B")
        header(f, px_filt + 1.5 * cell, py - 18, "filter")
        header(f, px_prod + 1.5 * cell, py - 18, "products")
        if ij is not None:
            i, j = ij
            patch = [r[j:j + 3] for r in B7[i:i + 3]]
            draw_binary(f, px_patch, py, cell, patch, numbers=True, num_size=20)
        else:
            draw_grid_lines(f, px_patch, py, cell, 3, 3, GRID_EMPTY)
        draw_values(f, px_filt, py, cell, VERT, -2, 2, num_size=20)
        f.text(px_patch + 3 * cell + gap / 2, py + 1.5 * cell, "⊙", 30, mono=True, anchor="mm")
        f.text(px_filt + 3 * cell + gap / 2, py + 1.5 * cell, "=", 30, mono=True, anchor="mm")
        if ij is not None:
            prods = products(*ij)
            shown = [[prods[a][b] if a * 3 + b < nprod else None for b in range(3)] for a in range(3)]
        else:
            prods, shown = None, empty_grid(3)
        draw_values(f, px_prod, py, cell, shown, -2, 2, num_size=20)
        if focus_k is not None:
            a, b = divmod(focus_k, 3)
            for x0 in (px_patch, px_filt, px_prod):
                f.focus(x0 + b * cell, py + a * cell, x0 + (b + 1) * cell, py + (a + 1) * cell)
            f.text(px_prod + 3 * cell + 14, py + (a + 0.5) * cell,
                   "%s " % patch_val(ij, a, b) + TIMES + " %s = %s" % (fmt(VERT[a][b]), fmt(prods[a][b])), 17,
                   mono=True, anchor="lm")
        sy = py + 3 * cell + 62
        if show_sum and prods is not None:
            total = sum(v for r in prods for v in r)
            f.text(40, sy, "sum = " + expr(prods) + " = ", 26, mono=True, anchor="ls")
            w = text_width("sum = " + expr(prods) + " = ", 26, mono=True)
            if chip is None:
                cell_chip(f, 40 + w + 4, sy - 30, 40, total, -6, 6, num_size=20)
            f.text(40, sy + 30, "the zero products add nothing, so they are left out", 13, fill=MUTED, anchor="ls")
        # right column: where we are, and the output grid
        f.text(thumb_x, thumb_y - 14, "where the window is", 14, "medium", fill=MUTED, anchor="ls")
        draw_binary(f, thumb_x, thumb_y, tc, B7)
        if ij is not None:
            i, j = ij
            f.focus(thumb_x + j * tc, thumb_y + i * tc, thumb_x + (j + 3) * tc, thumb_y + (i + 3) * tc)
        f.text(out_x, out_y - 14, "feature map (5" + TIMES + "5)", 14, "medium", fill=MUTED, anchor="ls")
        draw_values(f, out_x, out_y, oc, out, -6, 6, num_size=15)
        if ij is not None and not final:
            i, j = ij
            f.box(out_x + j * oc, out_y + i * oc, out_x + (j + 1) * oc, out_y + (i + 1) * oc, INK, 2.5)
        if chip is not None:
            x, y, v = chip
            cell_chip(f, x, y, 40, v, -6, 6, num_size=20)
        f.caption("Multiply the patch and the filter cell by cell, then add the 9 products: "
                  "one number per window position")
        return f.done()

    def patch_val(ij, a, b):
        i, j = ij
        return str(B7[i + a][j + b])

    frames = [(scene("Multiply, then add", None, 0, False), 900)]
    for (ij, title) in positions:
        i, j = ij
        frames.append((scene(title, ij, 0, False), 1000))
        for k in range(9):
            frames.append((scene(title, ij, k + 1, False, focus_k=k), 300))
        frames.append((scene(title, ij, 9, True), 1300))
        total = MAP_V[i][j]
        prods = products(i, j)
        sy = py + 3 * cell + 62
        w = text_width("sum = " + expr(prods) + " = ", 26, mono=True)
        sx0, sy0 = 40 + w + 4, sy - 30
        tx, ty = out_x + j * oc - 3, out_y + i * oc - 3
        for t in (0.2, 0.45, 0.7, 0.9):
            e = ease(t)
            frames.append((scene(title, ij, 9, True, chip=(lerp(sx0, tx, e), lerp(sy0, ty, e), total)), 70))
        out[i][j] = total
        frames.append((scene(title, ij, 9, True), 1000))
    for i in range(5):
        for j in range(5):
            out[i][j] = MAP_V[i][j]
    frames.append((scene("The other 22 positions work the same way", None, 0, False, final=True), 3000))
    return save_gif("b_multiply_sum.gif", frames)


# ----------------------------------------------------------------------------
# Two-row comparison layout used by filter size and stride (cnn-5, cnn-6)
# ----------------------------------------------------------------------------
TR_CELL = 26
TR_IN_X = 132
TR_FILT_CX = 380
TR_CONV_X = 448
TR_MAP_X = 670
TR_ROWS = (152, 380)


def two_row_headers(f):
    header(f, TR_IN_X + 3.5 * TR_CELL, 30, "Input image")
    header(f, TR_FILT_CX, 30, "Filter")
    header(f, TR_CONV_X + 3.5 * TR_CELL, 30, "Convolution")
    header(f, TR_MAP_X + 3 * TR_CELL, 30, "Feature map")


def two_row_row(f, yc, label, sub, kernel, k_lo, k_hi, win, ghost, out, map_n, lo, hi, size_label, cur=None):
    """One row: input B | filter | B with the window | feature map. win = window top-left,
    cur = output cell being computed, ghost = previous window position (drawn dashed)."""
    cell = TR_CELL
    y0 = yc - 3.5 * cell
    f.text(22, yc - 10, label, 18, "bold", anchor="ls")
    for k, s in enumerate(sub):
        f.text(22, yc + 12 + 17 * k, s, 13, fill=MUTED, anchor="ls")
    draw_binary(f, TR_IN_X, y0, cell, B7)
    xr = TR_IN_X + 7 * cell
    kn = len(kernel)
    fx0 = TR_FILT_CX - kn * cell / 2.0
    f.arrow((xr + 8, yc), (fx0 - 10, yc), MUTED, 1.6, 8)
    draw_values(f, fx0, yc - kn * cell / 2.0, cell, kernel, k_lo, k_hi, num_size=12)
    f.arrow((fx0 + kn * cell + 10, yc), (TR_CONV_X - 8, yc), MUTED, 1.6, 8)
    draw_binary(f, TR_CONV_X, y0, cell, B7)
    if ghost is not None:
        gi, gj = ghost
        f.ghost(TR_CONV_X + gj * cell, y0 + gi * cell, TR_CONV_X + (gj + kn) * cell, y0 + (gi + kn) * cell)
    if win is not None:
        wi, wj = win
        f.focus(TR_CONV_X + wj * cell, y0 + wi * cell, TR_CONV_X + (wj + kn) * cell, y0 + (wi + kn) * cell)
    f.arrow((TR_CONV_X + 7 * cell + 8, yc), (TR_MAP_X - 8, yc), MUTED, 1.6, 8)
    my0 = yc - map_n * cell / 2.0
    draw_values(f, TR_MAP_X, my0, cell, out, lo, hi, num_size=12)
    if cur is not None:
        oi, oj = cur
        f.focus(TR_MAP_X + oj * cell, my0 + oi * cell, TR_MAP_X + (oj + 1) * cell, my0 + (oi + 1) * cell)
    f.text(TR_MAP_X + map_n * cell + 16, yc, size_label, 20, "bold", anchor="lm")


def gif_filter_size():
    top_out, bot_out = empty_grid(6), empty_grid(5)

    def frame(ts, bs):
        f = Frame()
        two_row_headers(f)
        tw = divmod(ts, 6) if ts is not None else None
        bw = divmod(bs, 5) if bs is not None else None
        two_row_row(f, TR_ROWS[0], "2" + TIMES + "2 filter", ["window: 2" + TIMES + "2", "stride 1"],
                    F2, -2, 2, tw, None, top_out, 6, -2, 2, "6" + TIMES + "6", cur=tw)
        two_row_row(f, TR_ROWS[1], "3" + TIMES + "3 filter", ["window: 3" + TIMES + "3", "stride 1"],
                    VERT, -2, 2, bw, None, bot_out, 5, -6, 6, "5" + TIMES + "5", cur=bw)
        f.caption("Filter size: the 2" + TIMES + "2 filter fits in 6" + TIMES + "6 places "
                  + ARROW + " 6" + TIMES + "6 map; the 3" + TIMES + "3 filter fits in 5" + TIMES + "5 "
                  + ARROW + " 5" + TIMES + "5 map (7 " + MINUS + " k + 1)", 15)
        return f.done()

    frames = [(frame(None, None), 1000)]
    for s in range(36):
        ti, tj = divmod(s, 6)
        top_out[ti][tj] = MAP_F2[ti][tj]
        bs = None
        if s < 25:
            bi, bj = divmod(s, 5)
            bot_out[bi][bj] = MAP_V[bi][bj]
            bs = s
        frames.append((frame(s, bs), 500))
    frames.append((frame(None, None), 2600))
    return save_gif("b_filter_size.gif", frames)


def gif_stride():
    top_out, bot_out = empty_grid(5), empty_grid(3)

    def frame(ts, bs, ghost):
        f = Frame()
        two_row_headers(f)
        tw = divmod(ts, 5) if ts is not None else None
        bcur = divmod(bs, 3) if bs is not None else None
        bw = (2 * bcur[0], 2 * bcur[1]) if bcur is not None else None
        two_row_row(f, TR_ROWS[0], "stride 1", ["window moves", "1 cell per step"],
                    VERT, -2, 2, tw, None, top_out, 5, -6, 6, "5" + TIMES + "5", cur=tw)
        two_row_row(f, TR_ROWS[1], "stride 2", ["window jumps", "2 cells per step"],
                    VERT, -2, 2, bw, ghost, bot_out, 3, -6, 6, "3" + TIMES + "3", cur=bcur)
        f.caption("Stride: 3" + TIMES + "3 vertical-stroke filter " + DOT + " stride 1 " + ARROW + " 5" + TIMES
                  + "5 map " + DOT + " stride 2 skips every other position " + ARROW + " 3" + TIMES + "3 map", 15)
        return f.done()

    frames = [(frame(None, None, None), 1000)]
    bs, prev = None, None
    for s in range(25):
        i, j = divmod(s, 5)
        top_out[i][j] = MAP_V[i][j]
        ghost = None
        if i % 2 == 0 and j % 2 == 0:
            ghost = prev
            bs = (i // 2) * 3 + j // 2
            bot_out[i // 2][j // 2] = MAP_V_S2[i // 2][j // 2]
            prev = (i, j)
        frames.append((frame(s, bs, ghost), 550))
    frames.append((frame(None, None, None), 2600))
    return save_gif("b_stride.gif", frames)


# ----------------------------------------------------------------------------
# GIF 5: padding (cnn-8, extended)
# ----------------------------------------------------------------------------
def gif_padding():
    frames = []
    # --- phase A: arrows push outward, a ring of zeros appears ---
    ac = 36
    cx, cy = 400, 252
    x7, y7 = cx - 3.5 * ac, cy - 3.5 * ac
    x9, y9 = cx - 4.5 * ac, cy - 4.5 * ac
    PB = pad(B7)
    cap_a = "Padding = 1 adds a ring of zeros around the image: 7" + TIMES + "7 becomes 9" + TIMES + "9"

    def phase_a(arrow_t, ring):
        f = Frame()
        if ring:
            for r in range(9):
                for c in range(9):
                    ring_cell = r in (0, 8) or c in (0, 8)
                    g = PAPER if PB[r][c] else INK
                    f.rect(x9 + c * ac, y9 + r * ac, x9 + (c + 1) * ac, y9 + (r + 1) * ac, g)
                    if ring_cell:
                        f.text(x9 + (c + 0.5) * ac, y9 + (r + 0.5) * ac, "0", 15, mono=True, fill=170, anchor="mm")
            draw_grid_lines(f, x9, y9, ac, 9, 9)
            f.box(x7, y7, x7 + 7 * ac, y7 + 7 * ac, 205, 2.0)
            f.dashed_box(x9, y9, x9 + 9 * ac, y9 + 9 * ac, INK, 2.0, 7, 5)
            f.text(x9 + 9 * ac + 36, cy - 30, "padding = 1, zeros", 22, "bold", anchor="ls")
            f.text(x9 + 9 * ac + 36, cy + 2, "7" + TIMES + "7 " + ARROW + " 9" + TIMES + "9", 20, anchor="ls")
            f.text(x9 + 9 * ac + 36, cy + 34, "a ring of 0s (black) all around", 15, fill=MUTED, anchor="ls")
        else:
            draw_binary(f, x7, y7, ac, B7)
            f.box(x7, y7, x7 + 7 * ac, y7 + 7 * ac, INK, 2.0)
            f.text(x7 + 7 * ac + 72, cy - 10, "7" + TIMES + "7 input", 22, "bold", anchor="ls")
            f.text(x7 + 7 * ac + 72, cy + 20, "the tiny B", 15, fill=MUTED, anchor="ls")
        if arrow_t > 0:
            L = 16 + 40 * arrow_t
            base = 6 if not ring else ac * 1.0 + 6
            for (px, py, sx, sy) in ((x7, y7, -1, -1), (x7 + 7 * ac, y7, 1, -1),
                                     (x7 + 7 * ac, y7 + 7 * ac, 1, 1), (x7, y7 + 7 * ac, -1, 1)):
                d = base / math.sqrt(2)
                p0 = (px + sx * d, py + sy * d)
                p1 = (p0[0] + sx * L / math.sqrt(2), p0[1] + sy * L / math.sqrt(2))
                f.arrow(p0, p1, INK, 3.0, 13)
        f.caption(cap_a)
        return f.done()

    frames.append((phase_a(0, False), 1000))
    for t in (0.25, 0.5, 0.75, 1.0):
        frames.append((phase_a(t, False), 110))
    frames.append((phase_a(1.0, True), 2400))

    # --- phase B: horizontal filter, no padding vs padding = 1 ---
    cell = 21
    in_cx, filt_cx, map_cx = 262, 448, 618
    rows_c = (168, 392)
    nopad_out, pad_out = empty_grid(5), empty_grid(7)
    cap_b = ("Horizontal-stroke filter " + DOT + " no padding " + ARROW + " 5" + TIMES + "5 map, padding = 1 "
             + ARROW + " 7" + TIMES + "7 map " + DOT + " padding lets the filter see the edges")

    def phase_b(centre, final=False):
        f = Frame()
        header(f, in_cx, 34, "Input")
        header(f, filt_cx, 34, "Filter (horizontal stroke)")
        header(f, map_cx, 34, "Feature map")
        # row 1: no padding
        yc = rows_c[0]
        x0, y0 = in_cx - 3.5 * cell, yc - 3.5 * cell
        f.text(22, yc - 30, "no padding", 18, "bold", anchor="ls")
        f.text(22, yc - 10, "7" + TIMES + "7 " + ARROW + " 5" + TIMES + "5", 14, fill=MUTED, anchor="ls")
        draw_binary(f, x0, y0, cell, B7)
        mx0, my0 = map_cx - 2.5 * cell, yc - 2.5 * cell
        draw_values(f, mx0, my0, cell, nopad_out, -6, 6, num_size=11)
        if centre is not None:
            r, c = centre
            if 1 <= r <= 5 and 1 <= c <= 5:
                f.focus(x0 + (c - 1) * cell, y0 + (r - 1) * cell, x0 + (c + 2) * cell, y0 + (r + 2) * cell)
                f.focus(mx0 + (c - 1) * cell, my0 + (r - 1) * cell, mx0 + c * cell, my0 + r * cell)
            else:
                f.ghost(x0 + (c - 1) * cell, y0 + (r - 1) * cell, x0 + (c + 2) * cell, y0 + (r + 2) * cell)
                f.text(22, yc + 22, "centre on an edge pixel:", 13, "medium", anchor="ls")
                f.text(22, yc + 39, "window hangs off,", 13, fill=MUTED, anchor="ls")
                f.text(22, yc + 56, "no output", 13, fill=MUTED, anchor="ls")
        # row 2: padding = 1
        yc2 = rows_c[1]
        px0, py0 = in_cx - 4.5 * cell, yc2 - 4.5 * cell
        f.text(22, yc2 - 30, "padding = 1", 18, "bold", anchor="ls")
        f.text(22, yc2 - 10, "9" + TIMES + "9 " + ARROW + " 7" + TIMES + "7", 14, fill=MUTED, anchor="ls")
        PB = pad(B7)
        draw_binary(f, px0, py0, cell, PB)
        for r in range(9):
            for c in range(9):
                if r in (0, 8) or c in (0, 8):
                    f.text(px0 + (c + 0.5) * cell, py0 + (r + 0.5) * cell, "0", 10, mono=True, fill=150, anchor="mm")
        f.dashed_box(px0, py0, px0 + 9 * cell, py0 + 9 * cell, INK, 1.6, 5, 4)
        f.box(px0 + cell, py0 + cell, px0 + 8 * cell, py0 + 8 * cell, 205, 1.5)
        pmx0, pmy0 = map_cx - 3.5 * cell, yc2 - 3.5 * cell
        draw_values(f, pmx0, pmy0, cell, pad_out, -6, 6, num_size=11)
        if centre is not None:
            r, c = centre
            f.focus(px0 + c * cell, py0 + r * cell, px0 + (c + 3) * cell, py0 + (r + 3) * cell)
            f.focus(pmx0 + c * cell, pmy0 + r * cell, pmx0 + (c + 1) * cell, pmy0 + (r + 1) * cell)
        # filters + arrows
        for yy, w_in in ((yc, 3.5 * cell), (yc2, 4.5 * cell)):
            fx0 = filt_cx - 1.5 * cell
            draw_values(f, fx0, yy - 1.5 * cell, cell, HORZ, -2, 2, num_size=11)
            f.arrow((in_cx + w_in + 8, yy), (fx0 - 10, yy), MUTED, 1.6, 8)
        f.arrow((filt_cx + 1.5 * cell + 10, yc), (mx0 - 8 - cell, yc), MUTED, 1.6, 8)
        f.arrow((filt_cx + 1.5 * cell + 10, yc2), (pmx0 - 8, yc2), MUTED, 1.6, 8)
        if final:
            # where the missing rows would be, and which rows are the bars
            for rr in (-1, 5):
                f.dashed_box(mx0, my0 + rr * cell, mx0 + 5 * cell, my0 + (rr + 1) * cell, INK, 1.4, 4, 3)
            lx = map_cx + 3.5 * cell + 14
            f.text(lx, my0 - 0.5 * cell, "top bar: lost", 14, "bold", anchor="lm")
            f.text(lx, my0 + 2.5 * cell, "middle bar", 14, anchor="lm")
            f.text(lx, my0 + 5.5 * cell, "bottom bar: lost", 14, "bold", anchor="lm")
            for rr, s in ((0, "top bar"), (3, "middle bar"), (6, "bottom bar")):
                f.text(lx, pmy0 + (rr + 0.5) * cell, s + ": found", 14, "bold" if rr != 3 else "regular",
                       anchor="lm")
            f.text(lx, yc + 2.5 * cell + 40, "without padding the window", 13, fill=MUTED, anchor="ls")
            f.text(lx, yc + 2.5 * cell + 57, "never centres on the top or bottom row", 13, fill=MUTED, anchor="ls")
        f.caption(cap_b, 15)
        return f.done()

    frames.append((phase_b(None), 1300))
    for r in range(7):
        for c in range(7):
            pad_out[r][c] = MAP_H_PAD[r][c]
            if 1 <= r <= 5 and 1 <= c <= 5:
                nopad_out[r - 1][c - 1] = MAP_H[r - 1][c - 1]
            frames.append((phase_b((r, c)), 500))
    frames.append((phase_b(None, final=True), 4000))
    return save_gif("b_padding.gif", frames)


# ----------------------------------------------------------------------------
# GIF 6: max vs average pooling
# ----------------------------------------------------------------------------
def gif_pooling():
    cell, oc = 30, 44
    in_x, expr_cx, out_x = 184, 534, 716
    rows_c = (158, 382)
    outs = {"max": empty_grid(3), "avg": empty_grid(3)}
    cap = ("2" + TIMES + "2 pooling, stride 2: 6" + TIMES + "6 " + ARROW + " 3" + TIMES + "3 " + DOT
           + " input = ReLU of the padded vertical-filter 7" + TIMES + "7 map, top-left 6" + TIMES + "6")

    def expr(kind, vals):
        if kind == "max":
            return "max(" + ", ".join(fmt(v) for v in vals) + ")"
        return "(" + " + ".join(fmt(v) for v in vals) + ") / 4"

    def frame(step, phase, chip_t=None):
        """phase: 0 = window only, 1 = result shown, 2 = result moving (chip_t), None = idle."""
        f = Frame()
        header(f, in_x + 3 * cell, 32, "Input (after ReLU)")
        header(f, expr_cx, 32, "Pooling")
        header(f, out_x + 1.5 * oc, 32, "Output")
        for kind, yc, label in (("max", rows_c[0], "max pooling"), ("avg", rows_c[1], "average pooling")):
            f.text(22, yc - 8, label, 17, "bold", anchor="ls")
            f.text(22, yc + 14, "keep the largest" if kind == "max" else "take the mean", 13, fill=MUTED, anchor="ls")
            y0 = yc - 3 * cell
            draw_values(f, in_x, y0, cell, POOL_IN, 0, 6, num_size=13)
            f.arrow((in_x + 6 * cell + 10, yc), (expr_cx - 128, yc), MUTED, 1.6, 8)
            f.arrow((expr_cx + 128, yc), (out_x - 16, yc), MUTED, 1.6, 8)
            oy0 = yc - 1.5 * oc
            dp = 0 if kind == "max" else 1
            draw_values(f, out_x, oy0, oc, outs[kind], 0, 6, dp=dp, num_size=17 if dp else 18)
            f.text(out_x + 3 * oc + 16, yc, "3" + TIMES + "3", 20, "bold", anchor="lm")
            if step is None:
                continue
            i, j = divmod(step, 3)
            vals = [POOL_IN[2 * i + a][2 * j + b] for a in range(2) for b in range(2)]
            res = POOL_MAX[i][j] if kind == "max" else POOL_AVG[i][j]
            f.focus(in_x + 2 * j * cell, y0 + 2 * i * cell, in_x + (2 * j + 2) * cell, y0 + (2 * i + 2) * cell)
            if kind == "max" and res > 0 and phase >= 1:
                for a in range(2):
                    for b in range(2):
                        if POOL_IN[2 * i + a][2 * j + b] == res:
                            ccx, ccy = in_x + (2 * j + b + 0.5) * cell, y0 + (2 * i + a + 0.5) * cell
                            f.circle(ccx, ccy, 12, INK, 2.6)
                            f.circle(ccx, ccy, 12, PAPER, 0.9)
            f.text(expr_cx, yc - 14, expr(kind, vals), 17, mono=True, anchor="mm")
            if phase >= 1:
                f.text(expr_cx - 8, yc + 22, "=", 20, mono=True, anchor="rm")
                sx, sy = expr_cx + 2, yc + 22 - oc / 2.0
                tx, ty = out_x + j * oc, oy0 + i * oc
                if phase == 1:
                    cell_chip(f, sx, sy, oc, res, 0, 6, dp=dp, num_size=17)
                    f.focus(tx, ty, tx + oc, ty + oc)
                elif phase == 2:
                    f.text(expr_cx + 2, yc + 22, fmt(res, dp), 20, "bold", mono=True, fill=MUTED, anchor="lm")
                    e = ease(chip_t)
                    cell_chip(f, lerp(sx, tx, e), lerp(sy, ty, e), oc, res, 0, 6, dp=dp, num_size=17)
                else:
                    f.text(expr_cx + 2, yc + 22, fmt(res, dp), 20, "bold", mono=True, anchor="lm")
                    f.focus(tx, ty, tx + oc, ty + oc)
        f.caption(cap, 15)
        return f.done()

    frames = [(frame(None, None), 1200)]
    for step in range(9):
        i, j = divmod(step, 3)
        frames.append((frame(step, 0), 500))
        frames.append((frame(step, 1), 450))
        for t in (0.3, 0.65, 0.9):
            frames.append((frame(step, 2, t), 70))
        outs["max"][i][j] = POOL_MAX[i][j]
        outs["avg"][i][j] = POOL_AVG[i][j]
        frames.append((frame(step, 3), 450))
    frames.append((frame(None, None), 2800))
    return save_gif("b_pooling.gif", frames)


# ----------------------------------------------------------------------------
# GIF 7: pixels to numbers (MNIST-style 28x28 B, same preprocessing as the page)
# ----------------------------------------------------------------------------
CANVAS = 280
B_STROKES = [
    [("L", [(90, 50), (90, 230)])],
    [("C", [(90, 50), (200, 45), (200, 135), (90, 135)])],
    [("C", [(90, 135), (215, 128), (215, 235), (90, 230)])],
]
B_WIDTH = 22


def jsround(x):
    return int(math.floor(x + 0.5))


def bezier_pts(p0, p1, p2, p3, n=28):
    out = []
    for k in range(n):
        t = k / float(n - 1)
        a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
        out.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return out


def render_b_hires(ss=4):
    """White strokes (width 22, round caps/joins) on black, at ss x 280 px (mirrors train_letters_cnn.py)."""
    big = Image.new("L", (CANVAS * ss, CANVAS * ss), 0)
    d = ImageDraw.Draw(big)
    r = B_WIDTH * ss / 2.0
    for stroke in B_STROKES:
        pts = []
        for kind, ctrl in stroke:
            seg = list(ctrl) if kind == "L" else bezier_pts(*ctrl)
            pts += seg
        pts = [(x * ss, y * ss) for x, y in pts]
        d.line(pts, fill=255, width=int(round(B_WIDTH * ss)))
        for x, y in pts:
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return big


def area_weights(n_in, n_out):
    s = n_in / float(n_out)
    Wm = []
    for o in range(n_out):
        a, b = o * s, (o + 1) * s
        row = {}
        for k in range(int(math.floor(a)), min(n_in - 1, int(math.ceil(b)) - 1) + 1):
            ov = min(b, k + 1) - max(a, k)
            if ov > 0:
                row[k] = ov / s
        Wm.append(row)
    return Wm


def preprocess(img):
    """img: list of rows of floats in [0,1] (280x280). Returns (28x28 list, info dict)."""
    n = len(img)
    rows = [r for r in range(n) if any(v > 0.1 for v in img[r])]
    cols = [c for c in range(n) if any(img[r][c] > 0.1 for r in range(n))]
    r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    crop = [row[c0:c1 + 1] for row in img[r0:r1 + 1]]
    h, w = len(crop), len(crop[0])
    if h >= w:
        nh, nw = 20, max(1, jsround(w * 20.0 / h))
    else:
        nw, nh = 20, max(1, jsround(h * 20.0 / w))
    wr, wc = area_weights(h, nh), area_weights(w, nw)
    tmp = [[sum(wt * crop[k][c] for k, wt in wr[o].items()) for c in range(w)] for o in range(nh)]
    small = [[sum(wt * tmp[r][k] for k, wt in wc[o].items()) for o in range(nw)] for r in range(nh)]
    out = [[0.0] * 28 for _ in range(28)]
    top, left = (28 - nh) // 2, (28 - nw) // 2
    for r in range(nh):
        for c in range(nw):
            out[top + r][left + c] = small[r][c]
    total = sum(sum(r) for r in out)
    cy = sum(i * sum(out[i]) for i in range(28)) / total
    cx = sum(j * sum(out[i][j] for i in range(28)) for j in range(28)) / total
    dy, dx = jsround(13.5 - cy), jsround(13.5 - cx)
    shifted = [[0.0] * 28 for _ in range(28)]
    for i in range(28):
        for j in range(28):
            si, sj = i - dy, j - dx
            if 0 <= si < 28 and 0 <= sj < 28:
                shifted[i][j] = out[si][sj]
    shifted = [[min(1.0, max(0.0, v)) for v in r] for r in shifted]
    info = dict(bbox=(r0, r1, c0, c1), size=(nh, nw), topleft=(top, left), shift=(dy, dx))
    return shifted, info


def gif_pixels_to_numbers():
    ss = 4
    hi = render_b_hires(ss)
    canvas = hi.resize((CANVAS, CANVAS), Image.BOX)          # exact 4x4 mean
    raw = list(canvas.getdata())
    img = [[raw[r * CANVAS + c] / 255.0 for c in range(CANVAS)] for r in range(CANVAS)]
    g28, info = preprocess(img)

    PANEL = 448                     # 16 px per MNIST pixel
    PX, PY = 40, 26
    k = PANEL // 28
    r0, r1, c0, c1 = info["bbox"]
    nh, nw = info["size"]
    top, left = info["topleft"]
    dy, dx = info["shift"]

    # smooth versions at SS resolution
    smooth_raw = hi.resize((PANEL * SS, PANEL * SS), Image.LANCZOS)
    crop_hi = hi.crop((c0 * ss, r0 * ss, (c1 + 1) * ss, (r1 + 1) * ss))
    smooth_norm = Image.new("L", (PANEL * SS, PANEL * SS), 0)
    smooth_norm.paste(crop_hi.resize((nw * k * SS, nh * k * SS), Image.LANCZOS),
                      ((left + dx) * k * SS, (top + dy) * k * SS))
    pix = Image.new("L", (28, 28))
    pix.putdata([int(round(v * 255)) for r in g28 for v in r])
    pix_big = pix.resize((PANEL * SS, PANEL * SS), Image.NEAREST)

    # 7x7 close-up around the top-left of the spine
    ys = [i for i in range(28) if any(v > 0.1 for v in g28[i])]
    xs = [j for j in range(28) if any(g28[i][j] > 0.1 for i in range(28))]
    zr0, zc0 = max(0, ys[0] - 1), max(0, xs[0] - 1)
    zoom = [[g28[zr0 + a][zc0 + b] for b in range(7)] for a in range(7)]
    ZX, ZY, ZC = 540, 66, 54

    def grid28(f, color=95):
        for t in range(29):
            f.line([(PX, PY + t * k), (PX + PANEL, PY + t * k)], color, 1.0)
            f.line([(PX + t * k, PY), (PX + t * k, PY + PANEL)], color, 1.0)

    def frame(stage, nrows=7):
        f = Frame()
        if stage == 0:
            f.paste_hires(smooth_raw, PX, PY)
        elif stage in (1, 2):
            f.paste_hires(smooth_norm, PX, PY)
        else:
            f.paste_hires(pix_big, PX, PY)
        f.box(PX, PY, PX + PANEL, PY + PANEL, 60, 1.5)
        if stage >= 2:
            grid28(f)
        tx = 540
        if stage == 0:
            f.text(tx, 200, "A B drawn with a mouse", 24, "bold", anchor="ls")
            f.text(tx, 232, "white strokes on a black 280" + TIMES + "280 canvas", 16, fill=MUTED, anchor="ls")
            cap = "Step 1: draw. White pen (width 22) on black, like MNIST digits"
        elif stage == 1:
            f.text(tx, 200, "Crop, scale, centre", 24, "bold", anchor="ls")
            f.text(tx, 232, "longer side scaled to 20 pixels,", 16, fill=MUTED, anchor="ls")
            f.text(tx, 254, "centre of mass moved to the middle", 16, fill=MUTED, anchor="ls")
            cap = "Step 2: crop to the letter, scale it to fit 20" + TIMES + "20, centre it in 28" + TIMES + "28"
        elif stage == 2:
            f.text(tx, 200, "Lay a 28" + TIMES + "28 grid over it", 24, "bold", anchor="ls")
            cap = "Step 3: a 28" + TIMES + "28 grid"
        elif stage == 3:
            f.text(tx, 200, "28" + TIMES + "28 = 784 pixels", 24, "bold", anchor="ls")
            f.text(tx, 232, "each pixel is one shade of gray", 16, fill=MUTED, anchor="ls")
            cap = "Step 3: each grid square becomes one pixel: 28" + TIMES + "28 = 784 pixels"
        else:
            # close-up
            x0, y0 = PX + zc0 * k, PY + zr0 * k
            x1, y1 = x0 + 7 * k, y0 + 7 * k
            f.dashed((x1, y0), (ZX, ZY), 110, 1.2, 5, 4)
            f.dashed((x1, y1), (ZX, ZY + 7 * ZC), 110, 1.2, 5, 4)
            f.focus(x0, y0, x1, y1)
            shown = [[zoom[a][b] if a < nrows else None for b in range(7)] for a in range(7)]
            draw_values(f, ZX, ZY, ZC, shown, 0, 1, dp=2, num_size=14)
            f.box(ZX, ZY, ZX + 7 * ZC, ZY + 7 * ZC, INK, 1.5)
            f.text(ZX, ZY - 14, "close-up: 7" + TIMES + "7 pixels at the top of the spine", 14, "medium",
                   fill=MUTED, anchor="ls")
            f.text(ZX, ZY + 7 * ZC + 26, "0 = black, 1 = white, in between = gray", 14, fill=MUTED, anchor="ls")
            cap = "Step 4: zoom in: every pixel is a number between 0 and 1"
            if stage == 5:
                f.caption("To the computer, a picture is 784 numbers between 0 and 1.", 19, "bold")
                return f.done()
        f.caption(cap, 16)
        return f.done()

    frames = [(frame(0), 1800), (frame(1), 1800), (frame(2), 900), (frame(3), 1600)]
    for n in range(1, 8):
        frames.append((frame(4, n), 260 if n < 7 else 1400))
    frames.append((frame(5), 3500))
    path = save_gif("b_pixels_to_numbers.gif", frames)
    return path, info, (zr0, zc0), zoom


# ----------------------------------------------------------------------------
GIFS = [
    ("3d", gif_conv_3d),
    ("multiply", gif_multiply_sum),
    ("filter_size", gif_filter_size),
    ("stride", gif_stride),
    ("padding", gif_padding),
    ("pooling", gif_pooling),
    ("pixels", gif_pixels_to_numbers),
]


def dump_frames(path, outdir, picks=4):
    im = Image.open(path)
    n = im.n_frames
    base = os.path.splitext(os.path.basename(path))[0]
    idx = sorted(set([0, n // 3, (2 * n) // 3, n - 1][:picks]))
    for i in idx:
        im.seek(i)
        im.convert("L").save(os.path.join(outdir, "%s_%03d.png" % (base, i)))


def main(argv):
    frames_dir = None
    if "--frames" in argv:
        k = argv.index("--frames")
        frames_dir = argv[k + 1]
        argv = argv[:k] + argv[k + 2:]
        os.makedirs(frames_dir, exist_ok=True)
    words = argv
    print("F2 map zeros-or-negative: %d/36 -> pooling uses ReLU(padded vertical map)[:6,:6]" % _F2_ZEROS)
    for key, fn in GIFS:
        if words and not any(w in key for w in words):
            continue
        res = fn()
        path, nframes, ms = res[0] if key == "pixels" else res
        print("%-26s %4d frames  %5.1f s  %6.0f KB" % (os.path.basename(path), nframes, ms / 1000.0,
                                                     os.path.getsize(path) / 1024.0))
        if key == "pixels":
            print("   preprocess:", res[1], "close-up top-left (row, col):", res[2])
        if frames_dir:
            dump_frames(path, frames_dir)


if __name__ == "__main__":
    main(sys.argv[1:])
