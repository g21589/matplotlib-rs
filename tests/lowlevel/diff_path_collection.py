"""Differential test of large draw_path_collection and draw_quad_mesh calls
(which matplotlib_rs rasterizes on several threads and renders in order)
against matplotlib's C++ RendererAgg: every call's RGBA buffer must be
byte-for-byte identical.

Usage: python diff_path_collection.py [iterations] [seeds]
"""
import sys

import numpy as np
from matplotlib.backend_bases import GraphicsContextBase
from matplotlib.backends._backend_agg import RendererAgg as MplRenderer
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, Bbox

from matplotlib_rs._mplrs import RendererAgg as RsRenderer

from diff_renderer import compare, gc_to_dict, random_gc, random_trans

W, H, DPI = 200, 150, 100.0


def marker_path(rng):
    kind = int(rng.integers(0, 5))
    if kind == 0:
        return Path.unit_circle()
    if kind == 1:
        return Path.unit_rectangle()
    if kind == 2:
        return Path.unit_regular_star(int(rng.integers(3, 8)))
    if kind == 3:  # a short polyline (errorbar / LineCollection segments)
        return Path(rng.normal(size=(int(rng.integers(2, 5)), 2)))
    return Path.unit_regular_polygon(int(rng.integers(3, 9)))


def run(n_iter=40, seed=0):
    rng = np.random.default_rng(seed)
    failures = 0
    for it in range(n_iter):
        mr = MplRenderer(W, H, DPI)
        rr = RsRenderer(W, H, DPI)
        bg = Path([[0, 0], [W, 0], [W, H], [0, H], [0, 0]])
        g0 = GraphicsContextBase()
        g0.set_linewidth(0)
        mr.draw_path(g0, bg, Affine2D(), (1, 1, 1))
        rr.draw_path(gc_to_dict(g0), bg.vertices, bg.codes, False, 1 / 9, Affine2D().get_matrix(), (1, 1, 1))
        gc = random_gc(rng)
        d = gc_to_dict(gc)
        n = int(rng.choice([256, 300, 1000, 2048, 2049, 5000]))
        paths = [marker_path(rng) for _ in range(int(rng.choice([1, 1, 2, n])))]
        offsets = rng.random((n, 2)) * [W * 1.2, H * 1.2] - [W * 0.1, H * 0.1]
        if rng.random() < 0.1:
            offsets[rng.random(n) < 0.1] = np.nan
        nt = int(rng.choice([0, 1, 3, n]))
        transforms = np.array([Affine2D().scale(rng.random() * 6 + 0.3).get_matrix()
                               for _ in range(nt)]).reshape((nt, 3, 3))
        fcs = rng.random((int(rng.choice([0, 1, 2, n])), 4))
        if rng.random() < 0.3:
            fcs[:, 3] = 1
        ecs = rng.random((int(rng.choice([0, 1, 3, n])), 4))
        lws = rng.random(int(rng.choice([0, 1, 2, n]))) * 3
        lss = [(0, None)] if rng.random() < 0.7 else [(0.0, [3.0, 2.0]), (1.0, [1.0, 1.0])]
        aas = rng.random(int(rng.choice([1, 2, n]))) < 0.8
        master = random_trans(rng)
        ot = Affine2D() if rng.random() < 0.5 else random_trans(rng)
        mr.draw_path_collection(gc, master.frozen(), paths, transforms, offsets, ot.frozen(), fcs, ecs,
                                lws, lss, aas, None, 'screen')
        rr.draw_path_collection(d, master.get_matrix(), [(np.asarray(q.vertices, float), q.codes) for q in paths],
                                transforms, np.asarray(offsets, float), ot.get_matrix(), fcs, ecs, lws, lss,
                                aas.astype(np.uint8))
        if not compare(mr, rr.buffer_rgba(), f"it{it} n={n} paths={len(paths)} {d}"):
            failures += 1
    print(f"{n_iter} iterations, {failures} failures")
    return failures + run_quad_mesh(max(4, n_iter // 4), seed) + run_snapped_mesh(seed)


def run_snapped_mesh(seed):
    """Pixel-aligned fills, including collapsed, overlapping and reversed cells."""
    rng = np.random.default_rng(seed + 2000)
    failures = 0
    for it in range(24):
        mr = MplRenderer(W, H, DPI)
        rr = RsRenderer(W, H, DPI)
        gc = GraphicsContextBase()
        gc.set_snap([True, None, False][it % 3])
        if it % 4:
            gc.set_clip_rectangle(Bbox.from_extents(8.5, 9.8, 190.7, 130.5))
        w, h = 241, 37
        xs = np.linspace(-5, W + 5, w + 1)
        ys = np.linspace(-5, H + 5, h + 1)
        if it % 2:
            xs[5:12] = xs[5:12][::-1]
            ys = ys[::-1]
        coords = np.stack(np.meshgrid(xs, ys), axis=-1)
        if it % 7 == 0:
            coords[-1, -1, 0] += 3  # late failure must not double paint
        fc = rng.random((w * h if it % 5 else 1, 4))
        ec = np.empty((0, 4))
        master = Affine2D().scale(0.9, 1.1).translate(0.5, -0.5)
        offsets = np.array([[1.5, 2.]]) if it % 4 else np.empty((0, 2))
        ot = Affine2D().translate(-1, 1)
        aa = bool(it % 2)
        mr.draw_quad_mesh(gc, master.frozen(), w, h, coords, offsets, ot.frozen(), fc, aa, ec)
        rr.draw_quad_mesh(gc_to_dict(gc), master.get_matrix(), w, h, coords, offsets,
                          ot.get_matrix(), fc, aa, ec)
        if not compare(mr, rr.buffer_rgba(), f"snapped mesh {it}"):
            failures += 1
    print(f"24 snapped mesh cases, {failures} failures")
    return failures


def run_quad_mesh(n_iter, seed):
    rng = np.random.default_rng(seed + 1000)
    failures = 0
    for it in range(n_iter):
        mr = MplRenderer(W, H, DPI)
        rr = RsRenderer(W, H, DPI)
        gc = random_gc(rng)
        gc.set_clip_path(None)
        d = gc_to_dict(gc)
        w, h = (int(v) for v in rng.choice([1, 3, 17, 120, 300], 2))
        x, y = np.meshgrid(np.linspace(-0.1, 1.1, w + 1) * W, np.linspace(-0.1, 1.1, h + 1) * H)
        coords = np.stack([x, y], axis=-1)
        if rng.random() < 0.5:  # distorted (non-rectilinear) cells
            coords = coords + rng.normal(0, 0.3, coords.shape)
        fcs = rng.random((w * h if rng.random() < 0.8 else 1, 4))
        if rng.random() < 0.5:
            fcs[:, 3] = 1
        ecs = rng.random((1, 4)) if rng.random() < 0.3 else fcs
        aa = bool(rng.random() < 0.5)
        master = Affine2D() if rng.random() < 0.7 else random_trans(rng)
        offsets = np.zeros((0, 2))
        mr.draw_quad_mesh(gc, master.frozen(), w, h, coords, offsets, Affine2D().frozen(), fcs, aa, ecs)
        rr.draw_quad_mesh(d, master.get_matrix(), w, h, np.ascontiguousarray(coords), offsets,
                          Affine2D().get_matrix(), fcs, aa, ecs)
        if not compare(mr, rr.buffer_rgba(), f"quad mesh it{it} {w}x{h} aa={aa} {d}"):
            failures += 1
    print(f"{n_iter} quad meshes, {failures} failures")
    return failures


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seeds = range(int(sys.argv[2])) if len(sys.argv) > 2 else [0]
    sys.exit(1 if sum(run(n, s) for s in seeds) else 0)
