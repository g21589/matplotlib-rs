"""Draw fixed-layout box reports using the native Agg renderer."""

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

import matplotlib_rs as mpl

from . import _mplrs, ticker
from .bxp_report import DPI, DY, R0, R1, X0, X1, Y0, Y1, H, Unsupported, W
from .colors import TABLEAU_COLORS, to_rgba
from .font_manager import FontProperties
from .patches import BoxStyle
from .path import Path
from .text import _rs_font_height_metrics, _rs_fontprops

P = DPI / 72
WHITE = (1.0, 1.0, 1.0, 1.0)
BLACK = (0.0, 0.0, 0.0, 1.0)
GREEN = (0.0, 128 / 255, 0.0, 1.0)
RED = (1.0, 0.0, 0.0, 1.0)
DOT = (214 / 255, 39 / 255, 40 / 255, 1.0)
SHADES = ((1.0,) * 4, (247 / 255,) * 3 + (1.0,))
PLAIN = 1 / 9
TEXT = [("Software", f"Matplotlib version{mpl.__version__}, https://matplotlib.org/")]
SCRATCH = threading.local()


def matrix(sx=1.0, sy=1.0, tx=0.0, ty=0.0):
    return np.array([[sx, 0.0, tx], [0.0, sy, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def gc(ink=BLACK, lw=1.0, cap="butt", join="round", dash=None, snap=None, clip=None):
    d = dict(
        linewidth=lw,
        alpha=ink[3],
        forced_alpha=ink[3] != 1.0,
        rgb=ink,
        antialiased=True,
        capstyle=cap,
        joinstyle=join,
        dashes=(0.0, dash),
        snap=snap,
    )
    if clip is not None:
        d["cliprect"] = clip
    return d


def path(r, style, shape, mat, face=None):
    r.draw_path(style, shape.vertices, shape.codes, False, PLAIN, mat, face)


RECT = Path.unit_rectangle()
CIRCLE = Path.unit_circle()
CIRCLE_PATH = CIRCLE.vertices * 0.5
CIRC_TRANS = matrix(math.sqrt(5) * P, math.sqrt(5) * P)
WHITE_PEN = gc(WHITE, 0.0)
TICK = gc(lw=0.8, snap=True)
SPINE = gc(lw=0.8, cap="projecting", join="miter")
LABEL = gc()
TX = np.array([[0.0, 0.0], [0.0, 1.0]])
TY = np.array([[0.0, 0.0], [1.0, 0.0]])
XMARK = matrix(3.5 * P, -3.5 * P)
YMARK = matrix(-3.5 * P, 3.5 * P)
BG_CLIP = (X0, Y0, X1, Y1)
SAMPLE_CLIP = (R0, Y0, R1, Y1)
SEGMENT_PEN = gc((0.15, 0.15, 0.15, 1.0), 1.0, join="miter", clip=(X0, 2.0, X1, 10.0))
SECTION_PEN = gc((0.25, 0.25, 0.25, 0.75), 2.0, join="miter", clip=(X0, 2.0, X1, 10.0))
HIGHLIGHT_PEN = gc((1.0, 1.0, 1.0, 0.7), 0.0, join="miter", clip=(X0, 2.0, X1, 10.0))
RIGHT_PEN = gc(WHITE, join="miter", clip=SAMPLE_CLIP)
DOT_PEN = gc(DOT, clip=SAMPLE_CLIP)
RPENS = [gc(RED, cap="projecting", clip=SAMPLE_CLIP)] * 2 + [
    gc(ink, dash=[3.7, 1.6], clip=SAMPLE_CLIP) for ink in (BLACK, BLACK, GREEN, GREEN)
]
FONT = {
    k: FontProperties(
        family=["sans-serif"],
        style="normal",
        variant="normal",
        weight="normal",
        stretch="normal",
        size=k,
        math_fontfamily="dejavusans",
    )
    for k in (10, 12, 14)
}
PROPS = {k: _rs_fontprops(prop) for k, prop in FONT.items()}


def background(canvas, data):
    # Render the ends and four interior rows of these vertical rectangles
    # with Agg. Every other interior row has exactly the same coverage.
    r = _mplrs.RendererAgg(W, 12, DPI)
    path(r, WHITE_PEN, RECT, matrix(W, 12), WHITE)
    segments, sections, highlights = data.spans
    sx, tx = data.left
    trans = matrix(1.0, 8.0, 0.0, 2.0)

    def span(a, b, pen, face):
        trans[0, 0] = (b - a) * sx
        trans[0, 2] = (a + 0.5) * sx + tx
        path(r, pen, RECT, trans, face)

    if len(segments) < 64:
        for _, a, b in segments:
            span(a, b, SEGMENT_PEN, None)
    else:
        # Preserve the per-segment order and the original rectangle transform.
        bounds = np.asarray([(a, b) for _, a, b in segments], dtype=float)
        transforms = np.zeros((len(segments), 3, 3), float)
        transforms[:, 0, 0] = (bounds[:, 1] - bounds[:, 0]) * sx
        transforms[:, 0, 2] = (bounds[:, 0] + 0.5) * sx + tx
        transforms[:, 1, 1] = 8.0
        transforms[:, 1, 2] = 2.0
        transforms[:, 2, 2] = 1.0
        collection(
            r,
            SEGMENT_PEN,
            [(RECT.vertices, RECT.codes)],
            transforms,
            EMPTY,
            np.array([SEGMENT_PEN["rgb"]]),
        )
    for key, a, b in sections:
        span(a, b, SECTION_PEN, SHADES[data.sections[key]][:3] + (0.75,))
    for a, b in highlights:
        span(a, b, HIGHLIGHT_PEN, (1.0, 231 / 255, 231 / 255, 0.7))

    right = round(X1)
    top = r.copy_from_bbox(X0, 8.0, right, 10.0)
    middle = r.copy_from_bbox(X0, 4.0, right, 8.0)
    bottom = r.copy_from_bbox(X0, 2.0, right, 4.0)
    top.set_y(round(H - Y1))
    bottom.set_y(round(H - Y0) - 2)
    canvas.restore_region(top)
    for y in range(round(H - Y1) + 2, round(H - Y0) - 2, 4):
        middle.set_y(y)
        canvas.restore_region(middle)
    canvas.restore_region(bottom)


@lru_cache(maxsize=4096)
def metrics(s, size, multi=False):
    if "$" in s:
        raise Unsupported("math text")
    a, d, gap = _rs_font_height_metrics(FONT[size], DPI)
    r = _measure()
    w, h, desc = r.get_text_width_height_descent(s, PROPS[size], False)
    extra = gap * 0.5 if multi else 0.0
    return w, max(a, h - desc) + extra, max(d, desc) + extra


def _measure():
    if not hasattr(SCRATCH, "measure"):
        SCRATCH.measure = _mplrs.RendererAgg(2, 2, DPI)
    return SCRATCH.measure


def xticks(r, labels, axis):
    sx, tx = axis
    mat = matrix(sx, DY, tx, Y0)
    loc = np.empty((1, 2), float)
    loc[0, 1] = 0.0
    for i, text in labels:
        loc[0, 0] = i
        r.draw_markers(TICK, TX, None, XMARK, loc, None, mat, BLACK)
        lines = text.split("\n")
        items = [metrics(s, 12, len(lines) > 1) for s in lines]
        x = i * sx + tx - sum(a + d for w, a, d in items) / 2
        for s, (w, a, d) in zip(lines, items):
            x += a
            if s:
                r.draw_text(LABEL, x, H - Y0 + 7 * P + w, s, PROPS[12], 90.0, False)
            x += d


@lru_cache(maxsize=128)
def yticks_plan(low, high):
    vals = ticker.AutoLocator().tick_values(low, high)
    fmt = ticker.ScalarFormatter()
    fmt.create_dummy_axis()
    fmt.axis.set_view_interval(low, high)
    labels = fmt.format_ticks(vals)
    if fmt.get_offset():
        raise Unsupported("offset/scientific y-axis")
    return tuple(
        (v, s)
        for v, s in zip(vals, labels)
        if low - 1e-10 * (high - low) <= v <= high + 1e-10 * (high - low)
    )


def yticks(r, low, high, sy, ty):
    mat = matrix(X1 - X0, sy, X0, ty)
    loc = np.zeros((1, 2), float)
    for val, s in yticks_plan(low, high):
        loc[0, 1] = val
        r.draw_markers(TICK, TY, None, YMARK, loc, None, mat, BLACK)
        w, a, _ = metrics(s, 10)
        r.draw_text(LABEL, X0 - 7 * P - w, H - (val * sy + ty) + a / 2, s, PROPS[10], 0.0, False)


def spines(r, left, right):
    mat = matrix(right - left, DY, left, Y0)
    for pts in (TX, TX + [1.0, 0.0], TY, TY + [0.0, 1.0]):
        r.draw_path(SPINE, pts, None, False, PLAIN, mat, None)


def right_background(r, data):
    sx, tx = data.right
    spans = data.right_spans
    last = {key: b for key, a, b in spans}
    for key, a, b in spans:
        if key not in data.sections:
            continue
        if b == last[key]:
            b += 1
        path(
            r,
            RIGHT_PEN,
            RECT,
            matrix((b - a) * sx, DY, a * sx + tx, Y0),
            SHADES[data.sections[key]],
        )


LEFT_PENS = [dict(pen, cliprect=(X0, Y0, X1, Y1)) for pen in RPENS]


def draw_paths(r, paths, mat, spec, pens):
    for first, last in [(0, 2), (2, 6)] if spec else [(0, 2)]:
        for group in paths:
            for k in range(first, last):
                v = group[k]
                r.draw_path(pens[k], v, None, len(v) >= 128, PLAIN, mat, None)


def levels(r, groups, mat, spec, pens):
    if len(groups) >= 16 and np.all(groups[:, 2] <= 1024) and np.isfinite(groups).all():
        # Line2D auto-snaps these short horizontal lines to the pixel grid.
        g = groups[groups[:, 2] >= 2]
        x = np.floor(g[:, :2] * mat[0, 0] + mat[0, 2] + 0.5)
        for first, last in ((0, 2), (2, 6)) if spec else ((0, 2),):
            count = last - first
            transforms = np.zeros((len(g), count, 3, 3), float)
            transforms[:, :, 0, 0] = (x[:, 1] - x[:, 0])[:, None]
            transforms[:, :, 0, 2] = x[:, 0, None]
            transforms[:, :, 1, 2] = H - np.floor(
                g[:, 3 + first : 3 + last] * (-mat[1, 1]) + (H - mat[1, 2]) + 0.5
            )
            transforms[:, :, 2, 2] = 1.0
            if len(g):
                pen = pens[first]
                edges = np.asarray([p["rgb"] for p in pens[first:last]])
                dashes = [pen["dashes"]] if first else []
                collection(r, pen, [(TY, None)], transforms.reshape(-1, 3, 3), EMPTY, edges, dashes)
        return
    for k1, k2 in [(0, 2), (2, 6)] if spec else [(0, 2)]:
        for row in groups:
            if row[2] < 2:
                continue
            pts = np.array([[row[0], 0.0], [row[1], 0.0]])
            for k in range(k1, k2):
                if np.isnan(row[k + 3]):
                    continue
                pts[:, 1] = row[k + 3]
                pen = pens[k] if row[2] <= 1024 else dict(pens[k], snap=False)
                r.draw_path(pen, pts, None, False, PLAIN, mat, None)


@lru_cache(maxsize=256)
def section_box(s):
    if "\n" in s:
        raise Unsupported("multiline section labels")
    w, a, d = metrics(s, 14)
    return BoxStyle.Round(pad=0.3)(0, 0, w, a + d, 14 * P), d


def section_labels(r, data, sy, ty, lo, hi):
    sx, tx = data.left
    y = (hi - (hi - lo) / 8) * sy + ty
    pen = gc((0.0, 0.0, 0.0, 0.25), join="miter")
    for key, a, b in data.spans[1]:
        x = ((a + b + 1.0) / 2) * sx + tx
        if not key:
            continue
        patch, d = section_box(key)
        path(r, pen, patch, matrix(tx=x, ty=y - d), (128 / 255, 128 / 255, 128 / 255, 0.25))
        r.draw_text(LABEL, x, H - y, key, PROPS[14], 0.0, False)


@lru_cache(maxsize=1)
def legend_shape(labels):
    # Default 10 point legend, 0.5 borderaxespad, 0.4 borderpad, 2.0 handlelength.
    width = 36 * P + max(metrics(s, 10)[0] for s in labels)
    _, a, d = metrics("lp", 10)
    height = (8 + 5 * (len(labels) - 1)) * P + len(labels) * (a + d)
    x = X0 + 5 * P
    y = Y1 - 5 * P - height
    return BoxStyle.Round(pad=0.0, rounding_size=0.2)(x, y, width, height, 10 * P)


def legend(r, labels):
    shape = legend_shape(labels)
    pen = gc((0.8, 0.8, 0.8, 0.8), join="miter", snap=True)
    path(r, pen, shape, matrix(), (1.0, 1.0, 1.0, 0.8))
    points = np.array([[0.0, 3.5], [10.0, 3.5], [20.0, 3.5]])
    for j, s in enumerate(labels):
        color = BLACK if s == "SL" else GREEN
        _, a, d = metrics("lp", 10)
        ty = Y1 - (9 + 5 * j) * P - a - j * (a + d)
        r.draw_path(
            gc(color, dash=[3.7, 1.6]), points, None, False, PLAIN, matrix(P, P, 74.0, ty), None
        )
        r.draw_text(LABEL, X0 + 37 * P, H - ty, s, PROPS[10], 0.0, False)


def transform(lo, hi):
    scale = 1.0 / (hi - lo)
    return DY * scale, Y0 - (lo * scale) * DY


IDENTITY = matrix()
ONES = np.ones(1, np.float64)
AA = np.ones(1, np.uint8)
EMPTY = np.empty((0, 4), float)
COLORS = [to_rgba(c) for c in TABLEAU_COLORS.values()]
MED_PEN = gc(snap=True, clip=BG_CLIP)


def collection(r, pen, shapes, dims, fc, ec, dashes=()):
    offsets = np.broadcast_to(np.zeros((1, 2)), (dims.shape[0], 2))
    r.draw_path_collection(pen, IDENTITY, shapes, dims, offsets, IDENTITY, fc, ec, ONES, dashes, AA)


def box_width(n):
    return min(0.5, max(0.15, 0.15 * (n - 1)))


@lru_cache(maxsize=16)
def visible_medians(n, sx, tx):
    # A butt-capped median disappears if both ends snap to the same
    # pixel. For dense boxes only the box nearest each half-pixel
    # boundary can cross it. Test those candidates with Agg's rounding.
    if sx < 1:
        boundaries = np.arange(math.floor(X0), math.ceil(X1)) + 0.5
        xpos = np.rint((boundaries - tx) / sx)
        xpos = xpos[(xpos >= 1) & (xpos <= n)]
    else:
        xpos = np.arange(1, n + 1, dtype=float)
    half = box_width(n) * 0.5
    a = np.floor((xpos - half) * sx + tx + 0.5)
    b = np.floor((xpos + half) * sx + tx + 0.5)
    visible = a != b
    return xpos[visible].astype(np.intp) - 1, a[visible], b[visible] - a[visible]


def medians(r, data, mat):
    mid = data.stats[2]
    idx, a, width = visible_medians(len(mid), *data.left)
    if not len(idx):
        return
    dims = np.zeros((len(idx), 3, 3), float)
    dims[:, 2, 2] = 1.0
    dims[:, 0, 0] = width
    dims[:, 0, 2] = a
    dims[:, 1, 2] = H - np.floor(mid[idx] * (-mat[1, 1]) + (H - mat[1, 2]) + 0.5)
    collection(r, MED_PEN, [(TY, None)], dims, EMPTY, np.array([BLACK]))


def draw_panel(r, data, spec):
    lo, hi = data.limits[spec]
    sy, ty = transform(lo, hi)
    yticks(r, lo, hi, sy, ty)
    sx, tx = data.left
    mat = matrix(sx, sy, tx, ty)
    high, top, mid, bot, low = data.stats
    width = box_width(len(mid))
    done = r.draw_vertical_bxp(
        low, bot, top, high, data.colors, COLORS, BLACK, width, 1.0, BG_CLIP, mat
    )
    if not done:
        raise Unsupported("Agg batch rejected the geometry or clip")
    if data.box_paths is not None:
        draw_paths(r, data.box_paths, mat, spec, LEFT_PENS)
    else:
        levels(r, data.groups, mat, spec, LEFT_PENS)
    medians(r, data, mat)
    spines(r, X0, X1)
    if spec and data.legend:
        legend(r, data.legend)
    section_labels(r, data, sy, ty, lo, hi)
    sx, tx = data.right
    mat = matrix(sx, sy, tx, ty)
    if data.sample_paths is not None:
        draw_paths(r, data.sample_paths, mat, spec, RPENS)
    else:
        levels(r, data.sample_groups, mat, spec, RPENS)
    spines(r, R0, R1)
    pts = np.column_stack((np.arange(len(data.points), dtype=float), data.points))
    r.draw_markers(DOT_PEN, CIRCLE_PATH, CIRCLE.codes, CIRC_TRANS, pts, None, mat, DOT)


def local_renderer():
    if not hasattr(SCRATCH, "renderer"):
        SCRATCH.renderer = _mplrs.RendererAgg(W, H, DPI)
    return SCRATCH.renderer


def plain_panel(r, data):
    path(r, WHITE_PEN, RECT, matrix(W, H), WHITE)
    background(r, data)
    xticks(r, data.left_ticks, data.left)
    right_background(r, data)
    xticks(r, data.right_ticks, data.right)
    return r.copy_from_bbox(0.0, 0.0, W, H)


def other_panel(shared, data, level):
    r = _mplrs.RendererAgg(W, H, DPI)
    r.restore_region(shared)
    draw_panel(r, data, True)
    return r.encode_png((DPI, DPI), TEXT, level)


def render(data, level):
    r = local_renderer()
    shared = plain_panel(r, data)
    if not data.legend:
        draw_panel(r, data, False)
        image = r.encode_png((DPI, DPI), TEXT, level)
        return {"chart_without_spec": image, "chart_with_spec": image}
    # Renderers never share mutable pixel buffers. The heavy Agg and PNG
    # operations release the GIL. Join the worker even if one panel fails.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mplrs-bxp") as pool:
        future = pool.submit(other_panel, shared, data, level)
        draw_panel(r, data, False)
        first = r.encode_png((DPI, DPI), TEXT, level)
        second = future.result()
    return {"chart_without_spec": first, "chart_with_spec": second}
