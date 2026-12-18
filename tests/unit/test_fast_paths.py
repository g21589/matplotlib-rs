"""Shortcuts that must not change any result, against the code they replace
and against Matplotlib:

- the legend's best position from one call into the Rust core, found once
  per draw, with the extents of the legend's boxes computed once per draw;
- the font height metrics `Text._get_layout` keeps per font;
- `GaussianKDE.evaluate` for several points at a time;
- the clip transform artists of an Axes share;
- path collections whose transforms are one array, drawn on several threads;
- lines whose data, path and visible part share one buffer;
- patch data limits without a BezierSegment per segment, and from the
  vertices of curves without extrema;
- fill_between collections added one after another;
- the polygons and data box of fill_between made in the Rust core;
- data limits from one pass over a path's vertices in the Rust core;
- pie wedges and labels copied from a styled prototype;
- violin bodies copied from a styled prototype;
- the worker threads after a fork and with drawing threads;
- sequences of RGB(A) arrays converted as one array by `to_rgba_array`;
- `_path.affine_transform` without calls into NumPy;
- the paths of a path collection read by the Rust renderer itself;
- changes of the artists of Axes drawn by Python (polar, 3D), which the Rust
  model never has, left out of its queue of changes.
"""
import enum
import gc
import io
import multiprocessing
import os
from pathlib import Path
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib as mpl
import matplotlib.mlab
import matplotlib.pyplot as mplt
import matplotlib_rs as rs
import matplotlib_rs.mlab
import matplotlib_rs.pyplot as rplt
from matplotlib_rs import _path, legend as rlegend, offsetbox as roffsetbox, text as rtext

RC = Path(__file__).resolve().parents[1] / "mplrc/matplotlibrc"
SIDES = ((rs, rplt), (mpl, mplt))


def canvas(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def figure(module, pyplot, plot, **kwargs):
    module.rc_file(RC)
    fig, ax = pyplot.subplots(figsize=(6, 4), dpi=80, **kwargs)
    return fig, ax, plot(ax)


# --- legends ---------------------------------------------------------------

def legend_scenes():
    rng = np.random.default_rng(7)
    x = np.linspace(0, 10, 400)
    walk = np.cumsum(rng.normal(size=5000))
    px, py = rng.normal(size=(2, 300))
    dense = rng.uniform(size=(2, 4000))
    heights = rng.uniform(1, 5, 12)
    gaps = np.where(np.arange(400) % 50 < 5, np.nan, np.sin(x))

    def lines(ax):
        ax.plot(x, np.sin(x), label="sin")
        ax.plot(x, np.cos(x), "--", label="cos")
        return ax.legend()

    def walk_and_points(ax):
        ax.plot(walk, label="walk")
        ax.scatter(np.arange(0, 5000, 100), walk[::100], c="k", label="samples")
        return ax.legend(title="Data")

    def points(ax):
        ax.scatter(px, py, s=20, label="a")
        ax.scatter(px + 2, py - 1, s=np.abs(px) * 30, c=py, label="b")
        return ax.legend(ncols=2)

    def bars(ax):
        ax.bar(np.arange(12), heights, label="bars")
        ax.plot(np.arange(12), heights[::-1], "o-", label="line")
        return ax.legend()

    def patches_and_text(ax, patches):
        ax.fill_between(x, np.sin(x), np.sin(x) + 1, alpha=0.4, label="band")
        ax.add_patch(patches.Circle((8, 1.5), 0.6, label="circle"))
        ax.add_patch(patches.Polygon([[1, -1], [3, -0.5], [2, 0.5]], label="polygon"))
        ax.text(5, 1.8, "a note in the plot")
        ax.annotate("peak", (1.5, 2), (3, 2.3), arrowprops={"arrowstyle": "->"})
        return ax.legend()

    def everywhere(ax):
        # (every candidate position covers data)
        ax.plot(dense[0], dense[1], ".", label="everywhere")
        ax.plot([0, 1], [0, 1], label="diagonal")
        return ax.legend()

    def logarithmic(ax):
        ax.loglog(x + 1, np.exp(x), label="exp")
        ax.loglog(x + 1, (x + 1) ** 2, label="square")
        return ax.legend()

    def with_gaps(ax):
        ax.plot(x, gaps, label="gaps")
        ax.plot([], [], label="empty")
        ax.plot([np.nan, np.nan], [0, 1], label="nan")
        return ax.legend()

    def anchored(ax):
        ax.plot(x, np.sin(x), label="sin")
        ax.scatter(x[::20], np.cos(x[::20]), label="cos")
        return ax.legend(loc="best", bbox_to_anchor=(0.2, 0.2, 0.6, 0.6), shadow=True)

    def step_and_errorbar(ax):
        ax.step(x[::10], np.sin(x[::10]), where="mid", label="step")
        ax.errorbar(x[::25], np.cos(x[::25]), yerr=0.2, fmt="s", label="errors")
        ax.axhline(0.5, label="level")
        return ax.legend()

    # (bars not created yet, see axes._bar, and created ones)
    many = rng.uniform(0.5, 4, 300)
    samples = rng.normal(size=(2, 3000))

    def many_bars(ax):
        ax.bar(np.arange(300), many, label="bars")
        ax.bar(np.arange(300), -many / 2, color=["C1", "C2"], label="below")
        ax.plot([0, 299], [3.5, -1], label="line")
        return ax.legend()

    def histograms(ax):
        ax.hist(samples[0], bins=200, label="first")
        ax.hist(samples[1] + 1, bins=150, alpha=0.5, label="second")
        ax.hist(samples[1] - 1, bins=120, edgecolor="k", label="edged")
        return ax.legend()

    # (lines of plot and boxplot not created yet, see axes._plot)
    walks = np.cumsum(rng.normal(size=(80, 60)), axis=0)
    boxes = rng.normal(size=(40, 36))

    def many_lines(ax):
        ax.plot(walks, lw=0.5)
        ax.plot(np.abs(walks[:, :40]) + 5, "o", ms=1)
        ax.plot([0, 79], [-4, 8], "k", label="trend")
        return ax.legend()

    def boxplots_on_log_scale(ax):
        ax.boxplot(np.abs(boxes) + 0.5)
        ax.plot([1, 36], [0.6, 3], label="trend")
        ax.set_yscale("log")
        return ax.legend()

    def bars_and_rectangles_on_log_scale(ax, patches):
        ax.barh(np.arange(60), many[:60] * 10, left=1, label="widths")
        ax.add_patch(patches.Rectangle((2, 3), 30, 10, label="rectangle"))
        ax.add_patch(patches.Rectangle((np.float32(1.5), 40), np.float32(5.5), 4))
        ax.set_xscale("log")
        ax.text(3, 50, "text")
        return ax.legend()

    return {
        "lines": lines, "walk and points": walk_and_points, "points": points, "bars": bars,
        "patches and text": lambda ax: patches_and_text(
            ax, rs.patches if ax.__module__.startswith("matplotlib_rs") else mpl.patches),
        "everywhere": everywhere, "logarithmic": logarithmic, "with gaps": with_gaps,
        "anchored": anchored, "step and errorbar": step_and_errorbar,
        "many bars": many_bars, "histograms": histograms, "many lines": many_lines,
        "boxplots on a log scale": boxplots_on_log_scale,
        "bars and rectangles on a log scale": lambda ax: bars_and_rectangles_on_log_scale(
            ax, rs.patches if ax.__module__.startswith("matplotlib_rs") else mpl.patches),
    }


class no_badness_call:
    """Make `Legend._find_best_position` use its loop."""

    def __enter__(self):
        self.original = _path.legend_badness

        def unavailable(*args):
            raise TypeError("the loop decides")

        _path.legend_badness = unavailable

    def __exit__(self, *exc):
        _path.legend_badness = self.original


class LegendTests(unittest.TestCase):
    def test_best_position_same_as_loop_and_matplotlib(self):
        for name, plot in legend_scenes().items():
            with self.subTest(name):
                fig, ax, leg = figure(rs, rplt, plot)
                image = canvas(fig)
                extent = leg.get_window_extent().bounds
                renderer = fig.canvas.get_renderer()
                box = leg._legend_box.get_bbox(renderer)
                found = leg._find_best_position(box.width, box.height, renderer)
                with no_badness_call():
                    self.assertEqual(leg._find_best_position(box.width, box.height, renderer), found)
                    np.testing.assert_array_equal(canvas(fig), image)
                    self.assertEqual(leg.get_window_extent().bounds, extent)
                rplt.close(fig)

                fig, ax, leg = figure(mpl, mplt, plot)
                reference = canvas(fig)
                self.assertEqual(leg.get_window_extent().bounds, extent)
                mplt.close(fig)
                np.testing.assert_array_equal(image, reference)

    def test_data_same_as_per_artist(self):
        # _auto_legend_data transforms the boxes of the Rectangles of a
        # transform at once, and reads the bounds of bars and the points of
        # lines (of plot and boxplot) not created yet: the same boxes and
        # paths (in another order) as matplotlib's loop over the children,
        # on every scale (with a scale of functions: one call per box), and
        # no bar created (nor line, but on a scale of functions).
        from matplotlib_rs.axes import _base_rs
        from matplotlib_rs.collections import Collection, PolyCollection
        from matplotlib_rs.lines import Line2D
        from matplotlib_rs.patches import Patch, Rectangle
        from matplotlib_rs.text import Text

        def per_artist(leg, renderer):
            bboxes, lines, offsets = [], [], []
            for artist in list(leg.parent._children):
                if isinstance(artist, Line2D):
                    lines.append(artist.get_transform().transform_path(artist.get_path()))
                elif isinstance(artist, Rectangle):
                    bboxes.append(artist.get_bbox().transformed(artist.get_data_transform()))
                elif isinstance(artist, Patch):
                    lines.append(artist.get_transform().transform_path(artist.get_path()))
                elif isinstance(artist, PolyCollection):
                    lines.extend(artist.get_transform().transform_path(path)
                                 for path in artist.get_paths())
                elif isinstance(artist, Collection):
                    _, offset_transform, hoffsets, _ = artist._prepare_points()
                    if len(hoffsets):
                        offsets.extend(offset_transform.transform(hoffsets))
                elif isinstance(artist, Text):
                    bboxes.append(artist.get_window_extent(renderer))
            return bboxes, lines, offsets

        def rows(boxes):
            a = np.asarray([np.array(b) for b in boxes], dtype=float).reshape(-1, 4)
            return sorted(map(bytes, a))

        rng = np.random.default_rng(5)
        scales = {"linear": {}, "log": {}, "symlog": {}, "logit": {}, "asinh": {},
                  "function": {"functions": (lambda v: v ** 3, np.cbrt)}}
        for scale, kwargs in scales.items():
            with self.subTest(scale):
                rs.rc_file(RC)
                fig, ax = rplt.subplots(figsize=(6, 4), dpi=80)
                n = 300
                top = rng.uniform(0.05, 0.95, n) if scale == "logit" else rng.uniform(0.5, 40, n)
                ax.bar(np.arange(n) * 0.3 + 0.1, top, width=0.25, label="bars")
                ax.barh(np.arange(40) / 50, rng.uniform(1, 80, 40), height=0.01, left=2,
                        color=["C1", "C2"], label="widths")
                ax.bar(np.arange(40), np.full(40, 0.5), edgecolor=["k", "r"])  # (created)
                ax.add_patch(rs.patches.Rectangle((3, 0.2), 2, 0.3))
                ax.add_patch(rs.patches.Rectangle((np.float32(1.1), 0.25), np.float32(0.7), 1))
                ax.add_patch(rs.patches.Rectangle((1, 0.5), 0.5, 0.25, angle=30))
                ax.plot([0, 80], [0.3, 0.6], label="line")
                walks = rng.uniform(0.1, 0.9, size=(30, 45))
                walks[3, 4] = np.nan
                ax.plot(np.linspace(1, 80, 30), walks, lw=0.5)
                samples = rng.normal(0.5, 0.02, size=(50, 40))
                samples[0, ::3], samples[1, ::5] = 0.95, 0.05  # (fliers, none in some boxes)
                ax.boxplot(samples, positions=np.arange(40) * 2 + 1)
                ax.scatter(rng.uniform(1, 80, 30), rng.uniform(0.1, 0.8, 30))
                ax.text(10, 0.5, "text")
                ax.set_yscale(scale, **kwargs)
                leg = ax.legend()
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                batches = _base_rs._pending_children(ax)
                self.assertEqual(len(batches), 4)
                got = leg._auto_legend_data(renderer)
                for b in batches:
                    for slot, made in zip(b.slots, b.made):
                        # (bars never; lines, the fliers of boxplot
                        # included, on a scale of functions; others always)
                        self.assertEqual(made is not None, "rects" not in slot and (
                            "lines" not in slot or scale == "function"))
                expected = per_artist(leg, renderer)  # (creates the bars)
                self.assertIsInstance(got[0], np.ndarray)
                self.assertEqual(rows(got[0]), rows(expected[0]))
                self.assertEqual(any(type(p) is tuple for p in got[1]), scale != "function")
                self.assertEqual(sorted(p.vertices.tobytes() for p in rlegend._rs_paths(got[1])),
                                 sorted(p.vertices.tobytes() for p in expected[1]))
                np.testing.assert_array_equal(got[2], np.asarray(expected[2]).reshape(-1, 2))
                rplt.close(fig)

    def test_the_call_is_used(self):
        # (the comparison above would pass if the loop always decided)
        fig, ax, leg = figure(rs, rplt, legend_scenes()["patches and text"])
        calls = []
        original = _path.legend_badness
        _path.legend_badness = lambda *args: calls.append(args) or original(*args)
        try:
            fig.canvas.draw()
        finally:
            _path.legend_badness = original
        self.assertEqual(len(calls), 1)
        boxes, paths, offsets, bboxes = calls[0]
        self.assertEqual(boxes.shape, (10, 4))
        self.assertEqual((len(paths), offsets.shape[1], bboxes.shape[1:]), (3, 2, (2, 2)))
        self.assertGreaterEqual(len(bboxes), 2)
        rplt.close(fig)

    def test_badness_same_as_bbox_methods(self):
        rng = np.random.default_rng(3)
        Bbox, Path_ = rs.transforms.Bbox, rs.path.Path
        for _ in range(40):
            paths = []
            for n in rng.integers(0, 60, rng.integers(0, 5)):
                v = rng.normal(size=(n, 2)) * 3
                if n > 4 and rng.random() < 0.5:
                    v[rng.integers(0, n, 2)] = np.nan
                codes = None
                if n > 6 and rng.random() < 0.5:
                    codes = np.full(n, Path_.LINETO, dtype=np.uint8)
                    codes[[0, n // 2]] = Path_.MOVETO
                paths.append(Path_(v, codes))
            offsets = rng.normal(size=(rng.integers(0, 50), 2)) * 3
            others = [Bbox(np.sort(rng.normal(size=(2, 2)) * 3, axis=0)) for _ in range(rng.integers(0, 6))]
            corners = rng.normal(size=(12, 2, 2)) * 3
            corners[0, 0, 0] = np.nan
            expected = []
            for c in corners:
                box = Bbox(c)
                expected.append(sum(box.count_contains(p.vertices) for p in paths)
                                + box.count_contains(offsets) + box.count_overlaps(others)
                                + sum(p.intersects_bbox(box, filled=False) for p in paths))
            got = _path.legend_badness(
                corners.reshape(-1, 4), paths, offsets,
                np.asarray([np.array(b) for b in others], dtype=float).reshape(-1, 2, 2))
            self.assertEqual(got, [int(e) for e in expected])

    def test_badness_of_line_blocks(self):
        # (vertices, m): the paths of lines of m points, one after the other
        rng = np.random.default_rng(4)
        Path_ = rs.path.Path
        for m in (1, 2, 7, 50):
            vertices = rng.normal(size=(m * 9, 2)) * 3
            vertices[rng.integers(0, m * 9, 3)] = np.nan
            paths = [Path_(vertices[i:i + m]) for i in range(0, m * 9, m)]
            corners = rng.normal(size=(12, 2, 2)) * 3
            empty = np.zeros((0, 2, 2))
            expected = _path.legend_badness(corners.reshape(-1, 4), paths, np.zeros((0, 2)), empty)
            got = _path.legend_badness(corners.reshape(-1, 4), [(vertices[:m * 4], m), paths[4],
                                                                (vertices[m * 5:], m)],
                                       np.zeros((0, 2)), empty)
            self.assertEqual(got, expected)
            self.assertEqual([p.vertices.tobytes() for p in rlegend._rs_paths([(vertices, m)])],
                             [p.vertices.tobytes() for p in paths])
        # (vertices, offsets): line i from row offsets[i] to offsets[i + 1],
        # empty lines included (as boxplot fliers)
        lengths = [3, 0, 1, 5, 0, 0, 2, 8, 1]
        offsets = [0, *np.cumsum(lengths).tolist()]
        vertices = rng.normal(size=(offsets[-1], 2)) * 3
        vertices[[2, 9]] = np.nan
        paths = [Path_(vertices[i:j]) for i, j in zip(offsets[:-1], offsets[1:])]
        corners = rng.normal(size=(12, 2, 2)) * 3
        empty = np.zeros((0, 2, 2))
        expected = _path.legend_badness(corners.reshape(-1, 4), paths, np.zeros((0, 2)), empty)
        self.assertGreater(sum(expected), 0)
        got = _path.legend_badness(corners.reshape(-1, 4), [(vertices, offsets)],
                                   np.zeros((0, 2)), empty)
        self.assertEqual(got, expected)
        self.assertEqual([p.vertices.tobytes() for p in rlegend._rs_paths([(vertices, offsets)])],
                         [p.vertices.tobytes() for p in paths])
        for block in [(np.zeros((5, 2)), 2), (np.zeros((4, 2)), 0), (np.zeros((4, 3)), 2),
                      (np.zeros((4, 2)), [0, 3]), (np.zeros((4, 2)), [1, 4]),
                      (np.zeros((4, 2)), [0, 3, 2, 4]), (np.zeros((4, 2)), "ab"),
                      (np.zeros((4, 2), np.float32), 2), (np.zeros((4, 2)),)]:
            with self.assertRaises(ValueError):
                _path.legend_badness(np.zeros((1, 4)), [block], np.zeros((0, 2)), empty)

    def test_one_search_and_one_layout_per_draw(self):
        fig, ax, leg = figure(rs, rplt, legend_scenes()["lines"])
        fig.canvas.draw()
        searches, layouts = [], []
        data, layout = rlegend.Legend._auto_legend_data, rtext.Text._get_layout
        rlegend.Legend._auto_legend_data = lambda self, r: searches.append(1) or data(self, r)
        rtext.Text._get_layout = lambda self, r: layouts.append(self) or layout(self, r)
        try:
            fig.canvas.draw()
        finally:
            rlegend.Legend._auto_legend_data, rtext.Text._get_layout = data, layout
        self.assertEqual(len(searches), 1)
        legend_texts = {id(t) for t in [*leg.get_texts(), leg.get_title()]}
        per_text = [sum(1 for t in layouts if id(t) == i) for i in legend_texts]
        # (once for the extent of its box and once in Text.draw)
        self.assertTrue(all(n <= 2 for n in per_text), per_text)
        self.assertIsNone(roffsetbox._rs_kept.extents)
        self.assertNotIn("_rs_best_found", leg.__dict__)
        rplt.close(fig)

    def test_changes_between_draws_are_seen(self):
        # nothing is kept from one draw to the next
        def steps(ax):
            line, = ax.plot([0, 1, 2], [0, 1, 4], label="first")
            leg = ax.legend()
            yield
            leg.get_texts()[0].set_text("a much longer label\nin two lines")
            yield
            line.set_data([0, 1, 2], [4, 1, 0])
            yield
            leg.get_texts()[0].set_fontsize(18)
            leg.set_title("title")
            yield
            ax.set_xlim(-5, 3)
            yield

        figs = [figure(m, p, steps) for m, p in SIDES]
        for step in range(5):
            images = []
            for fig, ax, gen in figs:
                next(gen)
                images.append(canvas(fig))
            np.testing.assert_array_equal(images[0], images[1], err_msg=f"step {step}")
        rplt.close(figs[0][0])
        mplt.close(figs[1][0])

    def test_error_in_draw_leaves_nothing_kept(self):
        fig, ax, leg = figure(rs, rplt, legend_scenes()["lines"])
        fig.canvas.draw()
        original = rlegend.Legend._auto_legend_data

        def fail(self, renderer):
            raise RuntimeError("no data")

        rlegend.Legend._auto_legend_data = fail
        try:
            with self.assertRaises(RuntimeError):
                leg.draw(fig.canvas.get_renderer())
        finally:
            rlegend.Legend._auto_legend_data = original
        self.assertIsNone(roffsetbox._rs_kept.extents)
        self.assertNotIn("_rs_best_found", leg.__dict__)
        rplt.close(fig)


# --- text ------------------------------------------------------------------

class FontMetricsTests(unittest.TestCase):
    def fresh(self, prop, dpi):
        rtext._rs_height_metrics_cache.clear()
        return rtext._rs_font_height_metrics(prop, dpi)

    def test_kept_values_are_the_computed_ones(self):
        rs.rc_file(RC)
        FP = rs.font_manager.FontProperties
        props = [FP(), FP(size=20), FP(family="serif"), FP(family="monospace", weight="bold", style="italic"),
                 FP(family=["cmr10", "DejaVu Sans"]), FP(family="STIXGeneral", size=7.5)]
        seen = set()
        for prop in props:
            for dpi in (72, 100.0, 150.5):
                first = self.fresh(prop, dpi)
                self.assertEqual(rtext._rs_font_height_metrics(prop, dpi), first)
                self.assertEqual(rtext._rs_font_height_metrics(prop.copy(), dpi), first)
                self.assertNotIn(None, first)
                seen.add(first)
        # (the DejaVu families share their metrics)
        self.assertGreaterEqual(len(seen), 9)
        # a changed property is another font
        prop = FP(size=10)
        small = rtext._rs_font_height_metrics(prop, 100)
        prop.set_size(30)
        large = rtext._rs_font_height_metrics(prop, 100)
        self.assertEqual(large, self.fresh(prop, 100))
        self.assertAlmostEqual(large[0], 3 * small[0])

    def test_rc_params_and_added_fonts(self):
        rs.rc_file(RC)
        prop = rs.font_manager.FontProperties(family=["sans-serif"])
        default = self.fresh(prop, 100)
        with rs.rc_context({"font.sans-serif": ["cmr10"]}):
            other = rtext._rs_font_height_metrics(prop, 100)
            self.assertEqual(other, self.fresh(prop, 100))
            self.assertNotEqual(other, default)
        self.assertEqual(rtext._rs_font_height_metrics(prop, 100), default)
        # the number of fonts of the font manager is part of what is kept
        before = len(rtext._rs_height_metrics_cache)
        fonts = rs.font_manager.fontManager.ttflist
        fonts.append(fonts[0])
        try:
            self.assertEqual(rtext._rs_font_height_metrics(prop, 100), default)
            self.assertEqual(len(rtext._rs_height_metrics_cache), before + 1)
        finally:
            fonts.pop()

    def test_repeated_rotated_glyphs(self):
        # Same glyphs at equal and different 1/64 px offsets, including
        # negative origins. The bitmap is independent of color and clipping.
        images = []
        for module, pyplot in SIDES:
            module.rc_file(RC)
            fig, ax = pyplot.subplots(figsize=(6, 4), dpi=100)
            self.addCleanup(pyplot.close, fig)
            ax.set_axis_off()
            ax.set_position([0, 0, 1, 1])
            ax.set(xlim=(0, 600), ylim=(0, 400))
            for row, (family, size, angle) in enumerate([
                    ("sans-serif", 11, 90), ("serif", 11, 90),
                    ("serif", 14, 90), ("serif", 14, 73)]):
                for i in range(24):
                    ax.text(25*i + (i % 3)/8, 96*row - 3.25, "AW 080",
                            family=family, fontsize=size, rotation=angle,
                            color=f"C{i % 5}", alpha=.65, clip_on=i % 2 == 0)
            images.append([canvas(fig), canvas(fig)])
        for a, b in zip(*images):
            np.testing.assert_array_equal(a, b)

    def test_text_extents_same_as_matplotlib(self):
        def texts(ax):
            ax.set_axis_off()
            out = [ax.text(0.1, 0.8, "plain text"),
                   ax.text(0.1, 0.6, "two\nlines", fontsize=16, family="serif"),
                   ax.text(0.5, 0.4, "rotated", rotation=30, family="monospace", weight="bold"),
                   ax.text(0.5, 0.2, r"math $\alpha^2 + \frac{1}{x}$", fontsize=14),
                   ax.text(0.7, 0.7, "three\nlines\nhere", linespacing=1.6, ha="center", va="top")]
            return out

        figs = [figure(m, p, texts) for m, p in SIDES]
        images = [canvas(fig) for fig, ax, out in figs]
        np.testing.assert_array_equal(images[0], images[1])
        for a, b in zip(figs[0][2], figs[1][2]):
            self.assertEqual(a.get_window_extent().bounds, b.get_window_extent().bounds)
            # (the Python layout, which legends and offset boxes use)
            ra, rb = figs[0][0].canvas.get_renderer(), figs[1][0].canvas.get_renderer()
            la, lb = a._get_layout(ra), b._get_layout(rb)
            self.assertEqual(la[0].bounds, lb[0].bounds)
            self.assertEqual([i[1:] for i in la[1]], [i[1:] for i in lb[1]])
        rplt.close(figs[0][0])
        mplt.close(figs[1][0])


# --- KDE -------------------------------------------------------------------

class KdeTests(unittest.TestCase):
    def test_evaluate_same_bits_as_matplotlib(self):
        rng = np.random.default_rng(11)
        cases = [(150, 100, None), (2000, 100, None), (500, 37, "silverman"), (8192, 100, 0.3),
                 (8193, 64, None), (30000, 50, None), (4097, 3, None), (101, 100, 0.05)]
        for n, m, bw in cases:
            with self.subTest(n=n, m=m, bw=bw):
                data = rng.normal(size=n)
                data[::7] = data[0]
                points = np.linspace(data.min() - 1, data.max() + 1, m)
                points[m // 2] = np.nan
                got = rs.mlab.GaussianKDE(data, bw).evaluate(points)
                expected = mpl.mlab.GaussianKDE(data, bw).evaluate(points)
                self.assertEqual(got.tobytes(), expected.tobytes())

    def test_other_inputs_use_the_loop(self):
        rng = np.random.default_rng(12)
        data = rng.normal(size=(2, 400))
        points = rng.normal(size=(2, 50))
        for d, p in [(data, points), (data[0].astype(np.float32), points[0]),
                     (np.arange(300), np.linspace(0, 300, 20)),
                     (np.ma.masked_invalid(data[0]), points[0])]:
            got = rs.mlab.GaussianKDE(d).evaluate(p)
            expected = mpl.mlab.GaussianKDE(d).evaluate(p)
            self.assertEqual(np.asarray(got).tobytes(), np.asarray(expected).tobytes())

    def test_floating_point_errors_as_matplotlib(self):
        # (NumPy's exponential runs in the Rust core only where NumPy would
        # report no error: underflow ignored, a non-negative inv_cov)
        rng = np.random.default_rng(14)
        data = rng.normal(size=3000)
        points = np.linspace(-60, 60, 64)
        for mlab in (rs.mlab, mpl.mlab):
            with np.errstate(under="raise"), self.assertRaises(FloatingPointError):
                mlab.GaussianKDE(data).evaluate(points)
        kdes = [rs.mlab.GaussianKDE(data), mpl.mlab.GaussianKDE(data)]
        results = []
        for kde in kdes:
            kde.inv_cov = -kde.inv_cov
            with self.assertWarnsRegex(RuntimeWarning, "overflow"):
                results.append(kde.evaluate(points[:10]))
        self.assertEqual(results[0].tobytes(), results[1].tobytes())

    def test_violin_statistics_and_canvas(self):
        rng = np.random.default_rng(13)
        data = [rng.normal(size=n) * s for n, s in [(60, 1), (500, 2), (3000, 0.5), (12000, 1.5)]]
        for a, b in zip(rs.cbook.violin_stats(data, ("GaussianKDE", "scott")),
                        mpl.cbook.violin_stats(data, ("GaussianKDE", "scott"))):
            self.assertEqual(a["vals"].tobytes(), b["vals"].tobytes())
            self.assertEqual(a["coords"].tobytes(), b["coords"].tobytes())
        figs = [figure(m, p, lambda ax: ax.violinplot(data, showmedians=True)) for m, p in SIDES]
        np.testing.assert_array_equal(canvas(figs[0][0]), canvas(figs[1][0]))
        rplt.close(figs[0][0])
        mplt.close(figs[1][0])

    def test_all_violin_statistics_as_matplotlib(self):
        # (without quantiles, those of float64 data are an empty array
        # without np.percentile)
        rng = np.random.default_rng(15)
        nan_data = np.where(rng.random((60, 4)) < 0.1, np.nan, rng.normal(size=(60, 4)))
        cases = [rng.normal(size=(500, 7)), [rng.normal(size=n) for n in (1, 2, 50, 0)],
                 rng.normal(size=300).astype(np.float32), rng.integers(0, 5, size=(40, 3)),
                 np.ma.masked_invalid(nan_data), nan_data, [[1.0, 1.0, 1.0], [2, 3]]]
        for i, data in enumerate(cases):
            n = len(rs.cbook._reshape_2D(data, "X"))
            for quantiles in (None, [], [[0.1, 0.5, 0.9]] * n):
                got = rs.cbook.violin_stats(data, ("GaussianKDE", None), quantiles=quantiles)
                expected = mpl.cbook.violin_stats(data, ("GaussianKDE", None), quantiles=quantiles)
                self.assertEqual(len(got), len(expected))
                for a, b in zip(got, expected):
                    self.assertEqual(a.keys(), b.keys())
                    for key in a:
                        where = f"case {i}, quantiles {quantiles}, {key}"
                        self.assertIs(type(a[key]), type(b[key]), where)
                        va, vb = np.asarray(a[key]), np.asarray(b[key])
                        self.assertEqual((va.dtype, va.shape, va.tobytes()),
                                         (vb.dtype, vb.shape, vb.tobytes()), where)


# --- clipping --------------------------------------------------------------

class ClipTransformTests(unittest.TestCase):
    def test_artists_share_the_transform_while_the_patch_is_unchanged(self):
        def steps(ax):
            out = [ax.plot([0, 1], [0, 1])[0], ax.text(0.5, 0.5, "t", clip_on=True)]
            yield out
            ax.patch.set_bounds(0.1, 0.2, 0.5, 0.6)
            out += [ax.plot([0, 1], [1, 0])[0]]
            yield out
            ax.patch.set_angle(15)
            out += [ax.axhline(0.3)]
            yield out
            ax.set_position([0.2, 0.2, 0.5, 0.5])
            out += [ax.plot([0.5, 0.5], [0, 1])[0]]
            yield out

        figs = [figure(m, p, steps) for m, p in SIDES]
        ours = figs[0][1]
        for step in range(4):
            artists, reference = next(figs[0][2]), next(figs[1][2])
            for a, b in zip(artists, reference):
                np.testing.assert_array_equal(a.clipbox.get_points(), b.clipbox.get_points())
            fresh = rs.transforms.TransformedBbox(rs.transforms.Bbox.unit(), ours.patch.get_transform())
            np.testing.assert_array_equal(artists[-1].clipbox.get_points(), fresh.get_points())
            if step == 0:
                # (the Rust core draws an Axes patch with other bounds or an
                # angle differently from Matplotlib: only the clip boxes
                # are compared after that)
                np.testing.assert_array_equal(canvas(figs[0][0]), canvas(figs[1][0]))
        a, b, c, d, e = artists
        self.assertIs(a.clipbox._transform, b.clipbox._transform)
        self.assertEqual(len({id(x.clipbox._transform) for x in (a, c, d)}), 3)
        self.assertIs(d.clipbox._transform, e.clipbox._transform)
        rplt.close(figs[0][0])
        mplt.close(figs[1][0])

    def test_moved_axes_clip_the_same_as_matplotlib(self):
        def moved(ax):
            first = ax.plot([0, 1], [0, 1], lw=6)[0]
            ax.set_position([0.3, 0.25, 0.4, 0.5])
            second = ax.plot([0, 1], [1, 0], lw=6)[0]
            ax.set_xlim(0.2, 0.8)
            return first, second

        figs = [figure(m, p, moved) for m, p in SIDES]
        np.testing.assert_array_equal(canvas(figs[0][0]), canvas(figs[1][0]))
        for a, b in zip(figs[0][2], figs[1][2]):
            np.testing.assert_array_equal(a.clipbox.get_points(), b.clipbox.get_points())
        self.assertIs(figs[0][2][0].clipbox._transform, figs[0][2][1].clipbox._transform)
        rplt.close(figs[0][0])
        mplt.close(figs[1][0])

    def test_other_rectangles_are_not_kept(self):
        fig, ax = rplt.subplots()
        rect = rs.patches.Rectangle((0.2, 0.2), 0.3, 0.3, transform=ax.transAxes)
        ax.add_patch(rect)
        a, b = ax.plot([0, 1])[0], ax.plot([1, 0])[0]
        a.set_clip_path(rect)
        b.set_clip_path(rect)
        self.assertIsNot(a.clipbox._transform, b.clipbox._transform)
        np.testing.assert_array_equal(a.clipbox.get_points(), b.clipbox.get_points())
        rplt.close(fig)


# --- path collections ------------------------------------------------------

def many_markers(ax, n=6000, seed=5):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(2, n))
    return ax.scatter(x, y, s=rng.uniform(1, 60, n), c=rng.uniform(size=n), alpha=0.6,
                      edgecolors="k", linewidths=0.3)


class CollectionTests(unittest.TestCase):
    def test_transform_array_same_as_matrices(self):
        rs.rc_file(RC)
        fig = rplt.figure(figsize=(4, 3), dpi=80)
        renderer = fig.canvas.get_renderer()
        rng = np.random.default_rng(2)
        n = 700
        scales = rng.uniform(2, 9, n)
        matrices = np.zeros((n, 3, 3))
        matrices[:, 0, 0] = matrices[:, 1, 1] = scales
        matrices[:, 2, 2] = 1
        offsets = rng.uniform(0, 1, (n, 2)) * [320, 240]
        colors = rng.uniform(size=(n, 4))
        path = rs.path.Path.unit_circle()
        identity = rs.transforms.IdentityTransform()

        def draw(transforms, paths):
            renderer.clear()
            gc = renderer.new_gc()
            renderer.draw_path_collection(
                gc, identity, paths, transforms, offsets, identity, colors, colors[::-1],
                [0.5], [(0, None)], [True], [None], "screen", hatchcolors=None)
            return np.asarray(renderer.buffer_rgba()).copy()

        array = draw(matrices, [path])
        self.assertGreater(len(np.unique(array.reshape(-1, 4), axis=0)), 100)
        np.testing.assert_array_equal(draw(list(matrices), [path]), array)
        np.testing.assert_array_equal(draw([rs.transforms.Affine2D(m) for m in matrices], [path]), array)
        np.testing.assert_array_equal(draw(matrices.astype(np.float32).astype(float)[:, :, :], [path]),
                                      draw(list(matrices.astype(np.float32).astype(float)), [path]))
        # without paths nothing is drawn
        empty = draw(matrices, [])
        self.assertEqual(len(np.unique(empty.reshape(-1, 4), axis=0)), 1)
        rplt.close(fig)

    def test_threads_give_the_same_image_as_matplotlib(self):
        figs = [figure(m, p, many_markers) for m, p in SIDES]
        np.testing.assert_array_equal(canvas(figs[0][0]), canvas(figs[1][0]))
        rplt.close(figs[0][0])
        mplt.close(figs[1][0])


# --- lines -----------------------------------------------------------------

def line_cases():
    rng = np.random.default_rng(17)
    n = 6000
    x = np.sort(rng.uniform(0, 100, n))
    y = np.cumsum(rng.normal(size=n))
    with_nan_x = x.copy()
    with_nan_x[[5, 900, 901, 4000]] = np.nan
    with_nan_y = y.copy()
    with_nan_y[1000:1100] = np.nan
    cases = {}
    for style in ("default", "steps-pre", "steps-mid", "steps-post"):
        cases[f"zoomed {style}"] = lambda ax, s=style: (ax.plot(x, y, drawstyle=s, lw=0.8)[0], ax.set_xlim(30, 34))[0]
        cases[f"full {style}"] = lambda ax, s=style: ax.plot(x, y, drawstyle=s, lw=0.8)[0]
    cases["zoomed markers"] = lambda ax: (ax.plot(x, y, "o-", ms=3, lw=0.5)[0], ax.set_xlim(40, 41))[0]
    cases["nan in x"] = lambda ax: (ax.plot(with_nan_x, y, "-s", ms=2)[0], ax.set_xlim(10, 16))[0]
    cases["nan in y"] = lambda ax: (ax.plot(x, with_nan_y, drawstyle="steps-post")[0], ax.set_xlim(12, 25))[0]
    shuffled = rng.permutation(x)
    cases["unsorted"] = lambda ax: (ax.plot(shuffled, y, lw=0.3)[0], ax.set_xlim(20, 60))[0]
    cases["markevery"] = lambda ax: (ax.plot(x, y, "-^", markevery=97)[0], ax.set_xlim(20, 60))[0]
    cases["dashed zoomed"] = lambda ax: (ax.plot(x, y, "--")[0], ax.set_xlim(50, 52))[0]
    cases["no clipping"] = lambda ax: (ax.plot(x, y, clip_on=False)[0], ax.set_xlim(45, 55))[0]
    cases["log x"] = lambda ax: (ax.semilogx(x + 1, y)[0], ax.set_xlim(3, 30))[0]
    return cases, (x, y)


class LineTests(unittest.TestCase):
    def test_long_lines_same_as_matplotlib(self):
        cases, (x, y) = line_cases()
        for name, plot in cases.items():
            with self.subTest(name):
                figs = [figure(m, p, plot) for m, p in SIDES]
                np.testing.assert_array_equal(canvas(figs[0][0]), canvas(figs[1][0]))
                # another view, then other data: the kept data is not stale
                for fig, ax, line in figs:
                    lo, hi = ax.get_xlim()
                    ax.set_xlim(lo + 0.37 * (hi - lo), hi + 2.5 * (hi - lo))
                np.testing.assert_array_equal(canvas(figs[0][0]), canvas(figs[1][0]))
                for fig, ax, line in figs:
                    line.set_data(x[::2] + 1.5, -y[::2])
                np.testing.assert_array_equal(canvas(figs[0][0]), canvas(figs[1][0]))
                for fig, ax, line in figs:
                    line.set_ydata(y[::2] * 0.5)
                    line.set_drawstyle("steps-mid")
                np.testing.assert_array_equal(canvas(figs[0][0]), canvas(figs[1][0]))
                np.testing.assert_array_equal(figs[0][2].get_xydata(), figs[1][2].get_xydata())
                rplt.close(figs[0][0])
                mplt.close(figs[1][0])


# --- worker threads --------------------------------------------------------

def _draw_in_child(fig, queue):
    queue.put(canvas(fig).tobytes())


class PatchLimitTests(unittest.TestCase):
    """The points `_update_patch_limits` takes from curved paths, against
    ``Path.iter_bezier`` and `.BezierSegment`, and the data limits against
    Matplotlib."""

    @staticmethod
    def bezier_points(path):
        points = []
        for curve, code in path.iter_bezier(simplify=False):
            _, dzeros = curve.axis_aligned_extrema()
            points.append(curve([0, *dzeros, 1]))
        return points

    def test_same_bits_as_bezier_segments(self):
        from matplotlib_rs.axes._base import _curve_path_points
        Path = rs.path.Path
        rng = np.random.default_rng(11)
        paths = []
        for _ in range(300):
            t1, t2 = sorted(rng.uniform(-720, 720, 2))
            r = abs(rng.normal()) * 10.0 ** rng.integers(-3, 4)
            width = None if rng.random() < 0.5 else r * rng.uniform(0.01, 1.0)
            paths.append(rs.patches.Wedge(rng.normal(size=2), r, t1, t2, width=width).get_path())
            paths.append(rs.patches.FancyBboxPatch(
                tuple(rng.normal(size=2)), *np.abs(rng.normal(size=2)),
                boxstyle="round,pad=0.3").get_path())
        specials = [0.0, -0.0, 1e-300, 1e300, np.nan, np.inf]
        nverts = {Path.LINETO: 1, Path.CURVE3: 2, Path.CURVE4: 3, Path.CLOSEPOLY: 1, Path.MOVETO: 1}
        for _ in range(600):
            codes, verts = [Path.MOVETO], [rng.normal(size=2)]
            for _ in range(int(rng.integers(1, 6))):
                code = rng.choice(list(nverts))
                for _ in range(nverts[code]):
                    v = rng.normal(size=2) * 10.0 ** rng.integers(-5, 5)
                    if rng.random() < 0.15:
                        v[rng.integers(0, 2)] = rng.choice(specials)
                    if rng.random() < 0.15:
                        v = np.round(v)
                    verts.append(v)
                    codes.append(code)
            paths.append(Path(np.array(verts), codes))
        with np.errstate(all="ignore"):
            for path in paths:
                want, got = self.bezier_points(path), _curve_path_points(path)
                self.assertEqual(len(want), len(got))
                for w, g in zip(want, got):
                    self.assertEqual((w.dtype, w.shape, w.tobytes()), (g.dtype, g.shape, g.tobytes()))

    def test_points_without_extrema_give_the_same_limits(self):
        # `_curve_paths_points` takes the vertices of the paths whose curves
        # have no extrema: the data limits must get the same bits from them
        # as from all the points, one path after the other, and the values
        # must come in the same order.
        from matplotlib_rs.axes._base import _curve_path_points, _curve_paths_points
        Path = rs.path.Path
        rng = np.random.default_rng(12)
        paths = []
        for n, start, r, center in [(500, 0, 1, (0, 0)), (360, 90, 1e-7, (-3, 5)),
                                    (64, 45, 1e200, (1e199, 0)), (7, 0, 2.5, (0.25, -0.5))]:
            angles = start + np.concatenate([[0], np.cumsum(rng.uniform(1, 2, n))])
            angles = start + (angles - start) * 360 / (angles[-1] - start)
            for t1, t2 in zip(angles[:-1], angles[1:]):
                paths.append(rs.patches.Wedge(center, r, t1, t2).get_path())
        for k in range(-8, 9):  # (arcs starting and ending at the extrema)
            paths.append(rs.patches.Wedge((0, 0), 1, 45 * k, 45 * k + 90).get_path())
            paths.append(rs.patches.Wedge((0, 0), 1, 90 * k, 90 * k + 1e-9).get_path())
            paths.append(rs.patches.Wedge((1, 1), 2, 30 * k, 30 * k + 50, width=0.5).get_path())
        for _ in range(300):
            t1, t2 = sorted(rng.uniform(-720, 720, 2))
            r = abs(rng.normal()) * 10.0 ** rng.integers(-12, 12)
            width = None if rng.random() < 0.5 else r * rng.uniform(0.01, 1.0)
            paths.append(rs.patches.Wedge(rng.normal(size=2), r, t1, t2, width=width).get_path())
            paths.append(rs.patches.FancyBboxPatch(
                tuple(rng.normal(size=2)), *np.abs(rng.normal(size=2)),
                boxstyle="round,pad=0.3").get_path())
        circle = Path.unit_circle()
        for v in ([0.0, -0.0], [-0.0, 0.0], [np.nan, 0], [np.inf, 1], [1e301, 1], [5e-324, 0]):
            verts = circle.vertices.copy()
            verts[3] = v
            paths.append(Path(verts, circle.codes))
        specials = [0.0, -0.0, 1e-300, 1e300, np.nan, np.inf]
        nverts = {Path.LINETO: 1, Path.CURVE3: 2, Path.CURVE4: 3, Path.CLOSEPOLY: 1, Path.MOVETO: 1}
        for _ in range(600):
            codes, verts = [Path.MOVETO], [rng.normal(size=2)]
            for _ in range(int(rng.integers(1, 6))):
                code = rng.choice(list(nverts))
                for _ in range(nverts[code]):
                    v = rng.normal(size=2) * 10.0 ** rng.integers(-5, 5)
                    if rng.random() < 0.15:
                        v[rng.integers(0, 2)] = rng.choice(specials)
                    if rng.random() < 0.15:
                        v = np.round(v)
                    verts.append(v)
                    codes.append(code)
            paths.append(Path(np.array(verts), codes))
        # (paths with the same codes are checked together)
        order = rng.permutation(len(paths))
        paths = [paths[i] for i in order]

        def first_values(points):
            seen, out = set(), []
            for p in points:
                key = p.tobytes()
                if key not in seen:
                    seen.add(key)
                    out.append(key)
            return out

        starts = [rs.transforms.Bbox.null(),
                  rs.transforms.Bbox([[0.0, -0.0], [-0.0, 0.0]]),
                  rs.transforms.Bbox([[-1.0, 0.5], [0.0, 2.0]])]
        with np.errstate(all="ignore"):
            got = _curve_paths_points(paths)
            fast = 0
            for path, g in zip(paths, got):
                want = _curve_path_points(path)
                want = np.vstack(want) if want else np.empty((0, 2))
                fast += len(g) < len(want)
                self.assertEqual(first_values(want), first_values(g))
                for start in starts:
                    results = []
                    for pts in (want, g):
                        bbox = rs.transforms.Bbox(start.get_points().copy())
                        bbox.update_from_data_xy(pts, ignore=start is starts[0])
                        results.append((bbox.get_points().tobytes(), bbox.minpos.tobytes()))
                    self.assertEqual(results[0], results[1])
        # (most wedges have no extrema; those of radius 1e-7 are too small
        # next to their center for the test)
        self.assertGreater(fast, 600)

    def test_same_limits_as_matplotlib(self):
        sizes = np.random.default_rng(4).uniform(1, 2, 40)
        limits = []
        for mod, plt in SIDES:
            mod.rc_file(RC)
            fig, (ax1, ax2) = plt.subplots(1, 2)
            ax1.pie(sizes, frame=True)
            ax2.add_patch(mod.patches.Ellipse((1, 2), 3, 1, angle=30))
            ax2.add_patch(mod.patches.Wedge((0, 0), 2, 10, 300, width=0.5))
            ax2.add_patch(mod.patches.FancyBboxPatch((0, 0), 1, 2, boxstyle="round,pad=0.4"))
            ax2.autoscale_view()
            limits.append([(ax.dataLim.get_points().tobytes(), ax.dataLim.minpos.tobytes(),
                            ax.get_xlim(), ax.get_ylim()) for ax in (ax1, ax2)])
            plt.close(fig)
        self.assertEqual(limits[0], limits[1])


class DataLimitTests(unittest.TestCase):
    """`Bbox.update_from_path` against the NumPy reductions it replaces and
    against Matplotlib, bit for bit."""

    SPECIALS = np.array([0.0, -0.0, np.nan, -np.nan, np.inf, -np.inf,
                         5e-324, -5e-324, 1e308, -1e308])

    @staticmethod
    def numpy_result(bbox, path, ignore, updatex, updatey):
        if ignore:
            points = np.array([[np.inf, np.inf], [-np.inf, -np.inf]])
            minpos = np.array([np.inf, np.inf])
        else:
            points, minpos = bbox._points.copy(), bbox._minpos.copy()
        rs.transforms.Bbox._update_extents_numpy(path, points, minpos, updatex, updatey)
        out_points, out_minpos = bbox._points.copy(), bbox._minpos.copy()
        if np.any(points != bbox._points) or np.any(minpos != bbox._minpos):
            if updatex:
                out_points[:, 0], out_minpos[0] = points[:, 0], minpos[0]
            if updatey:
                out_points[:, 1], out_minpos[1] = points[:, 1], minpos[1]
        return out_points, out_minpos

    def test_same_bits_as_numpy(self):
        rng = np.random.default_rng(7)
        fallbacks = 0
        for _ in range(3000):
            n = int(rng.integers(1, 40))
            v = rng.normal(scale=10.0 ** rng.integers(-3, 4), size=(n, 2))
            if rng.random() < 0.7:
                k = int(rng.integers(1, n + 1))
                v.flat[rng.integers(0, 2 * n, size=k)] = rng.choice(self.SPECIALS, size=k)
            if rng.random() < 0.3:
                v = np.abs(v)
            if rng.random() < 0.2:
                v = np.asfortranarray(v)
            bbox = rs.transforms.Bbox([[rng.normal(), rng.normal()],
                                       [rng.normal() + 3, rng.normal() + 3]])
            bbox._minpos[:] = rng.choice([np.inf, 0.5, 2.0], size=2)
            ignore, updatex, updatey = (bool(rng.random() < p) for p in (0.5, 0.85, 0.85))
            if not (updatex or updatey):
                continue
            path = rs.path.Path(v)
            fallbacks += _path.vertex_extents(v) is None
            want = self.numpy_result(bbox, path, ignore, updatex, updatey)
            bbox.update_from_path(path, ignore=ignore, updatex=updatex, updatey=updatey)
            self.assertEqual(want[0].tobytes(), bbox._points.tobytes(), v)
            self.assertEqual(want[1].tobytes(), bbox._minpos.tobytes(), v)
        self.assertGreater(fallbacks, 0)  # both zero signs took the NumPy path

    def test_same_limits_as_matplotlib(self):
        rng = np.random.default_rng(3)
        x = np.linspace(-0.0, 5.0, 1000)
        y = rng.normal(size=1000)
        y[::97] = np.nan
        y[5] = np.inf
        limits = []
        for mod, plt in SIDES:
            mod.rc_file(RC)
            fig, ax = plt.subplots()
            ax.plot(x, y)
            ax.step(x, y + 1)
            ax.fill_between(x, 0, np.abs(y))
            ax.set_yscale("log")
            limits.append((ax.dataLim.get_points().tobytes(), ax.dataLim.minpos.tobytes(),
                           ax.get_xlim(), ax.get_ylim()))
            plt.close(fig)
        self.assertEqual(limits[0], limits[1])


class FillBetweenAutoscaleTests(unittest.TestCase):
    """fill_between collections added one after another, with and without a
    listener to the limits, against Matplotlib."""

    def run_side(self, mod, plt, listen, scale="linear"):
        mod.rc_file(RC)
        rng = np.random.default_rng(9)
        fig, ax = plt.subplots()
        ax.set_yscale(scale)
        calls = []
        if listen:
            ax.callbacks.connect("xlim_changed", lambda ax: calls.append(ax.get_xlim()))
        x = np.linspace(0, 10, 50)
        for i in range(6):
            ax.fill_between(x * (i + 1), rng.normal(size=50), i)
            ax.fill_betweenx(x, -i, rng.normal(size=50) + i)
        ax.violinplot([rng.normal(size=80) for _ in range(5)])
        ax.stackplot(x, rng.uniform(size=(3, 50)))
        out = (ax.dataLim.get_points().tobytes(), ax.get_xlim(), ax.get_ylim(), calls)
        pixels = canvas(fig)
        plt.close(fig)
        return out, pixels

    def test_same_as_matplotlib(self):
        for listen in (False, True):
            (ours, ours_px), (theirs, theirs_px) = (self.run_side(mod, plt, listen) for mod, plt in SIDES)
            self.assertEqual(ours, theirs)
            self.assertTrue(np.array_equal(ours_px, theirs_px))

    def test_later_limits_see_the_same_view(self):
        # (on a log scale, the data limits of lines added after the fills go
        # through the view limits, and their last bits depend on them)
        rng = np.random.default_rng(22)
        x = np.exp(rng.normal(size=(300, 20)))
        sides = []
        for mod, plt in SIDES:
            mod.rc_file(RC)
            fig, ax = plt.subplots()
            ax.set_yscale("log")
            ax.violinplot(x)
            ax.vlines(np.arange(5) + 0.5, 0.05, x.max(0)[:5])
            sides.append((ax.dataLim.get_points().tobytes(), ax.dataLim.minpos.tobytes(),
                          ax.get_xlim(), ax.get_ylim()))
            plt.close(fig)
        self.assertEqual(sides[0], sides[1])


def fill_cases():
    rng = np.random.default_rng(4)
    n = 500
    x = np.arange(n, dtype=float)
    y = rng.normal(size=n).cumsum()
    nan = y.copy()
    nan[[3, 50, 51, 200]] = np.nan
    nan[300] = np.inf
    zeros = np.where(np.arange(n) % 7 == 0, -0.0, y)
    zeros[::11] = 0.0
    return {
        "basic": ((x, y, y + 5), {}),
        "scalar y2": ((x, y), {}),
        "where": ((x, y, 0), {"where": y > 0}),
        "where interpolate": ((x, y, 0), {"where": y > 0, "interpolate": True}),
        "step": ((x, y, 0), {"step": "mid"}),
        "step where": ((x, y, 0), {"step": "pre", "where": y < 1}),
        "nan and inf": ((x, nan, -nan), {}),
        "masked": ((x, np.ma.masked_array(y, mask=rng.random(n) < 0.05), 2), {}),
        "integers": ((np.arange(n), rng.integers(-5, 5, n), 3), {}),
        "float32": ((x.astype(np.float32), y.astype(np.float32), 1), {}),
        "both zeros": ((x, zeros, 1), {}),  # (the extents of the points)
        "-0.0 only": ((x - 250.0, np.where(y > 0, y, -0.0), 0.5), {}),
        "positive": ((x + 1, np.abs(y) + 1, 1e-3), {}),
        "single points": ((x, y, 0), {"where": np.arange(n) % 2 == 0}),
        "one point": (([1.0], [2.0], [3.0]), {}),
        "nowhere": ((x, y, 0), {"where": np.zeros(n, bool)}),
        "lists": ((list(range(20)), list(y[:20]), 0.5), {}),
    }


class FillBetweenVertsTests(unittest.TestCase):
    """The polygons and data box of FillBetweenPolyCollection made in the
    Rust core where it may (the data limits without stacking the points,
    and each closed polygon in one array), against Matplotlib."""

    @staticmethod
    def state(coll):
        paths = [(p.vertices.tobytes(), p.vertices.shape, p.vertices.flags.c_contiguous,
                  None if p.codes is None else p.codes.tobytes(), p.should_simplify,
                  p.simplify_threshold, p._interpolation_steps, p.readonly)
                 for p in coll.get_paths()]
        return paths, coll._bbox.get_points().tobytes(), coll._bbox.minpos.tobytes()

    def test_same_as_matplotlib(self):
        for name, (args, kwargs) in fill_cases().items():
            for direction in ("x", "y"):
                with self.subTest(name, direction=direction):
                    sides = []
                    for mod, plt in SIDES:
                        mod.rc_file(RC)
                        fig, ax = plt.subplots()
                        fill = ax.fill_between if direction == "x" else ax.fill_betweenx
                        coll = fill(*args, **kwargs)
                        made = self.state(coll)
                        limits = (ax.dataLim.get_points().tobytes(), ax.dataLim.minpos.tobytes())
                        coll.set_data(args[0], args[1], 7.5)
                        sides.append((made, limits, self.state(coll)))
                        plt.close(fig)
                    self.assertEqual(sides[0], sides[1])

    def test_shortcuts_taken(self):
        calls = []
        for fn in ("fill_extents", "fill_polygon"):
            original = getattr(_path, fn)

            def spy(*args, original=original, fn=fn):
                calls.append(fn)
                return original(*args)

            self.addCleanup(setattr, _path, fn, original)
            setattr(_path, fn, spy)
        fig, ax = rplt.subplots()
        ax.stackplot(np.arange(50), np.random.default_rng(3).uniform(size=(3, 50)))
        ax.fill_betweenx(np.linspace(0, 1, 9), 0, 1, where=[1, 1, 0, 1, 1, 1, 0, 1, 1])
        rplt.close(fig)
        self.assertEqual((calls.count("fill_extents"), calls.count("fill_polygon")), (4, 6))


def pie_cases():
    rng = np.random.default_rng(21)
    x = rng.uniform(1, 2, 30)
    labels = [f"w{i}" for i in range(30)]
    explode = np.where(np.arange(30) % 4 == 0, 0.1, 0.0)
    return {
        "default": lambda ax: ax.pie(x),
        "labels": lambda ax: ax.pie(x, labels=labels, autopct="%1.0f%%", rotatelabels=True),
        "styles": lambda ax: ax.pie(x, explode=explode, colors=["C1", (0.2, 0.4, 0.6), "#abc"],
                                    hatch=["/", "", "x", "o"], labels=labels),
        "donut": lambda ax: ax.pie(
            x, labels=list(range(30)), startangle=90, counterclock=False, labeldistance=1.1,
            wedgeprops=dict(width=0.3, edgecolor="w", lw=2, alpha=0.6),
            textprops=dict(color="0.3", size=7), autopct=lambda p: f"{p:.1f}"),
        "frame": lambda ax: ax.pie(x / x.sum() / 1.5, normalize=False, frame=True, center=(1, -2),
                                   radius=2, wedgeprops=dict(fill=False, linestyle="--")),
        "format": lambda ax: ax.pie_label(ax.pie(x, labeldistance=None), "{absval:.1f} ({frac:.0%})",
                                          distance=0.7),
        "half": lambda ax: ax.pie([5, 1, 1, 1, 1, 1, 1, 1, 1, 1], labels=list("abcdefghij")),
        "few": lambda ax: ax.pie([1, 2, 3], labels=["a", "b", "c"]),
        "facecolor": lambda ax: ax.pie(x, wedgeprops=dict(facecolor="r")),
        "shadow": lambda ax: ax.pie(x[:12], shadow=True),
    }


def _same_value(test, a, b, where):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        test.assertEqual((a.dtype, a.shape, a.tobytes()), (b.dtype, b.shape, b.tobytes()), where)
    elif isinstance(a, rs.path.Path):
        _same_value(test, a.vertices, b.vertices, where)
        _same_value(test, a.codes, b.codes, where)
    elif isinstance(a, rs.font_manager.FontProperties):
        test.assertEqual(a, b, where)
    elif isinstance(a, (type(None), bool, int, float, str, tuple, np.generic)):
        test.assertEqual((type(a), repr(a)), (type(b), repr(b)), where)
    else:
        test.assertIs(type(a), type(b), where)


class PieArtistTests(unittest.TestCase):
    """Pie wedges and labels copied from a prototype (`axes._pie`), against
    the loops creating each one and against Matplotlib."""

    def run_case(self, plot, fast, change=False):
        from matplotlib_rs.axes import _pie
        rs.rc_file(RC)
        saved = _pie.MIN_ARTISTS
        _pie.MIN_ARTISTS = saved if fast else 10 ** 9
        try:
            fig, ax = rplt.subplots(figsize=(5, 4), dpi=60)
            plot(ax)
        finally:
            _pie.MIN_ARTISTS = saved
        children = list(ax._children)
        limits = (ax.dataLim.get_points().tobytes(), ax.dataLim.minpos.tobytes(),
                  ax.ignore_existing_data_limits, ax.get_xlim(), ax.get_ylim())
        if change:
            wedges = [a for a in children if isinstance(a, rs.patches.Wedge)]
            texts = [a for a in children if isinstance(a, rs.text.Text)]
            wedges[1].set_facecolor("k")
            wedges[2].remove()
            if texts:
                texts[0].set_fontsize(15)
                texts[1].set_rotation(30)
        return fig, ax, children, limits

    def test_same_artists_as_the_loops(self):
        for name, plot in pie_cases().items():
            fig1, ax1, fast, lim1 = self.run_case(plot, True)
            fig2, ax2, slow, lim2 = self.run_case(plot, False)
            self.assertEqual(lim1, lim2, name)
            self.assertEqual([type(a) for a in fast], [type(a) for a in slow], name)
            for a, b in zip(fast, slow):
                # (a copy creates its callback registry on first use)
                self.assertEqual(set(a.__dict__) - {"_callbacks"}, set(b.__dict__) - {"_callbacks"}, name)
                for k in set(a.__dict__) - {"_callbacks"}:
                    _same_value(self, a.__dict__[k], b.__dict__[k], f"{name}: {k}")
                self.assertIs(a._remove_method.__self__, ax1._children)
                if type(a) not in (rs.patches.Wedge, rs.text.Text):
                    continue  # (e.g. shadows, which follow their wedge when drawn)
                # The Rust handle holds the state a full synchronisation gives.
                h = a._h
                before = h.state_digest() if hasattr(h, "state_digest") else h.state_hash()
                a._rs_sync()
                after = h.state_digest() if hasattr(h, "state_digest") else h.state_hash()
                self.assertEqual(before, after, f"{name}: {a}")
            # Mutable attributes are not shared by artists the loop keeps apart.
            for kind in (rs.patches.Wedge, rs.text.Text):
                fa = [a for a in fast if type(a) is kind]
                sa = [a for a in slow if type(a) is kind]
                for k in (fa[0].__dict__ if len(fa) > 1 else ()):
                    if k in ("clipbox", "_remove_method", "_rs_switch"):
                        continue  # (copies share these, as bar's do)
                    if isinstance(sa[0].__dict__[k], (type(None), bool, int, float, str, tuple,
                                                      np.generic, enum.Enum)):
                        continue  # (immutable)
                    self.assertEqual(fa[0].__dict__[k] is fa[1].__dict__[k],
                                     sa[0].__dict__[k] is sa[1].__dict__[k], f"{name}: {k}")
            self.assertTrue(np.array_equal(canvas(fig1), canvas(fig2)), name)
            rplt.close(fig1)
            rplt.close(fig2)

    def test_changed_artists_draw_as_the_loops(self):
        for name, plot in pie_cases().items():
            fig1, *_ = self.run_case(plot, True, change=True)
            fig2, *_ = self.run_case(plot, False, change=True)
            self.assertTrue(np.array_equal(canvas(fig1), canvas(fig2)), name)
            rplt.close(fig1)
            rplt.close(fig2)

    def test_the_copies_are_used(self):
        from matplotlib_rs.axes import _pie
        calls = []
        saved = {fn: getattr(_pie, fn) for fn in ("wedges", "texts")}
        for fn, orig in saved.items():
            def spy(*args, _orig=orig, _fn=fn):
                out = _orig(*args)
                calls.append((_fn, out is not None))
                return out
            setattr(_pie, fn, spy)
        try:
            for name in ("labels", "few", "facecolor", "shadow"):
                calls.clear()
                fig, *_ = self.run_case(pie_cases()[name], True)
                rplt.close(fig)
                expected = {"labels": [("wedges", True), ("texts", True), ("texts", True)],
                            "few": [("wedges", False), ("texts", False)],
                            "facecolor": [("wedges", False), ("texts", True)],
                            "shadow": [("texts", True)]}[name]
                self.assertEqual(calls, expected, name)
        finally:
            for fn, orig in saved.items():
                setattr(_pie, fn, orig)

    def test_error_adds_the_wedges_before(self):
        sides = []
        for mod, plt in SIDES:
            mod.rc_file(RC)
            fig, ax = plt.subplots()
            colors = ["r"] * 10 + ["not a color"]
            with self.assertRaises(ValueError):
                ax.pie(np.ones(20), colors=colors)
            sides.append((len(ax.patches), ax.dataLim.get_points().tobytes()))
            plt.close(fig)
        self.assertEqual(sides[0], sides[1])

    def test_same_as_matplotlib(self):
        for name, plot in pie_cases().items():
            sides = []
            for mod, plt in SIDES:
                fig, ax, _ = figure(mod, plt, plot)
                sides.append(((ax.dataLim.get_points().tobytes(), ax.dataLim.minpos.tobytes(),
                               ax.get_xlim(), ax.get_ylim()), canvas(fig)))
                plt.close(fig)
            self.assertEqual(sides[0][0], sides[1][0], name)
            self.assertTrue(np.array_equal(sides[0][1], sides[1][1]), name)


def violin_cases():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(300, 20))
    return {
        "default": lambda ax: ax.violinplot(x),
        "horizontal": lambda ax: ax.violinplot(
            x, orientation="horizontal", showmeans=True, showmedians=True,
            quantiles=[[0.1, 0.9]] * 20, widths=np.linspace(0.3, 0.9, 20)),
        "colors": lambda ax: ax.violinplot(
            x, positions=np.arange(20) * 0.5 - 3, facecolor=["C1", (0.2, 0.4, 0.6, 0.5), "#abc"],
            linecolor="k"),
        "log": lambda ax: (ax.set_yscale("log"), ax.violinplot(np.exp(x)))[1],
        "after": lambda ax: (ax.plot([0, 30], [-5, 1]), ax.set_xscale("symlog"),
                             ax.violinplot(x, showmeans=True))[2],
        "shared": lambda ax: (ax.twinx(), ax.violinplot(x))[1],
        "low": lambda ax: ax.violinplot(x, side="low"),
        "few": lambda ax: ax.violinplot(x[:, :3]),
        "units": lambda ax: (ax.plot(["a", "b"], [0, 1]), ax.violinplot(x[:, :10] + 1))[1],
    }


class ViolinBodyTests(unittest.TestCase):
    """Violin bodies copied from a prototype (`axes._violin`), against the
    loop filling each one and against Matplotlib."""

    def run_case(self, plot, fast, change=False):
        from matplotlib_rs.axes import _violin
        rs.rc_file(RC)
        saved = _violin.MIN_BODIES
        _violin.MIN_BODIES = saved if fast else 10 ** 9
        try:
            fig, ax = rplt.subplots(figsize=(5, 4), dpi=60)
            try:
                bodies = plot(ax)["bodies"]
            except (TypeError, ValueError) as error:
                bodies = error
        finally:
            _violin.MIN_BODIES = saved
        children = list(ax._children)
        limits = (ax.dataLim.get_points().tobytes(), ax.dataLim.minpos.tobytes(),
                  ax.ignore_existing_data_limits, ax.get_xlim(), ax.get_ylim())
        if change and not isinstance(bodies, Exception):
            bodies[0].set_edgecolor("r")
            bodies[1].set_facecolor("k")
            bodies[2].remove()
            bodies[-1].set_alpha(1)
            bodies[-2].set_array([0.5])
            bodies[-2].set_clim(0, 1)
        return fig, ax, children, limits

    def test_same_artists_as_the_loop(self):
        kind = rs.collections.FillBetweenPolyCollection
        for name, plot in violin_cases().items():
            fig1, ax1, fast, lim1 = self.run_case(plot, True)
            fig2, ax2, slow, lim2 = self.run_case(plot, False)
            self.assertEqual(lim1, lim2, name)
            self.assertEqual([type(a) for a in fast], [type(a) for a in slow], name)
            for a, b in zip(fast, slow):
                if type(a) is not kind:
                    continue
                # (a copy creates its callback registry on first use)
                self.assertEqual(set(a.__dict__) - {"_callbacks"}, set(b.__dict__) - {"_callbacks"}, name)
                for k in set(a.__dict__) - {"_callbacks"}:
                    _same_value(self, a.__dict__[k], b.__dict__[k], f"{name}: {k}")
                self.assertIs(a._remove_method.__self__, ax1._children)
            # Mutable attributes are not shared by bodies the loop keeps apart.
            fa = [a for a in fast if type(a) is kind]
            sa = [a for a in slow if type(a) is kind]
            for k in (fa[0].__dict__ if len(fa) > 1 else ()):
                if k in ("clipbox", "_remove_method", "_rs_switch", "_callbacks"):
                    continue  # (copies share these, as bar's do)
                if isinstance(sa[0].__dict__[k], (type(None), bool, int, float, str, tuple,
                                                  np.generic, enum.Enum)):
                    continue  # (immutable)
                self.assertEqual(fa[0].__dict__[k] is fa[1].__dict__[k],
                                 sa[0].__dict__[k] is sa[1].__dict__[k], f"{name}: {k}")
            for a in fa:
                # (each body's colorizer notifies that body)
                bound = a._colorizer.callbacks.callbacks["changed"][a._id_colorizer]()
                self.assertIs(bound.__self__, a, name)
            self.assertTrue(np.array_equal(canvas(fig1), canvas(fig2)), name)
            rplt.close(fig1)
            rplt.close(fig2)

    def test_changed_bodies_draw_as_the_loop(self):
        for name, plot in violin_cases().items():
            fig1, *_ = self.run_case(plot, True, change=True)
            fig2, *_ = self.run_case(plot, False, change=True)
            self.assertTrue(np.array_equal(canvas(fig1), canvas(fig2)), name)
            rplt.close(fig1)
            rplt.close(fig2)

    def test_the_copies_are_used(self):
        from matplotlib_rs.axes import _violin
        calls = []
        orig = _violin.bodies

        def spy(*args):
            out = orig(*args)
            calls.append(out is not None)
            return out
        _violin.bodies = spy
        try:
            for name, expected in [("default", True), ("horizontal", True), ("colors", True),
                                   ("log", True), ("after", True), ("shared", False),
                                   ("low", False), ("few", False),
                                   ("units", False)]:
                calls.clear()
                fig, *_ = self.run_case(violin_cases()[name], True)
                rplt.close(fig)
                self.assertEqual(calls, [expected], name)
        finally:
            _violin.bodies = orig

    def test_same_as_matplotlib(self):
        for name, plot in violin_cases().items():
            sides = []
            for mod, plt in SIDES:
                fig, ax, _ = figure(mod, plt, plot)
                sides.append(((ax.dataLim.get_points().tobytes(), ax.dataLim.minpos.tobytes(),
                               ax.get_xlim(), ax.get_ylim()), canvas(fig)))
                plt.close(fig)
            self.assertEqual(sides[0][0], sides[1][0], name)
            self.assertTrue(np.array_equal(sides[0][1], sides[1][1]), name)


class WorkerTests(unittest.TestCase):
    def test_child_process_draws_after_fork(self):
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("no fork on this platform")
        import warnings
        fig, ax, _ = figure(rs, rplt, many_markers)
        expected = canvas(fig).tobytes()  # (starts the worker threads)
        context = multiprocessing.get_context("fork")
        queue = context.Queue()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            child = context.Process(target=_draw_in_child, args=(fig, queue))
            child.start()
        try:
            self.assertEqual(queue.get(timeout=120), expected)
        finally:
            child.join(10)
            if child.is_alive():
                child.kill()
        self.assertEqual(child.exitcode, 0)
        self.assertEqual(canvas(fig).tobytes(), expected)
        rplt.close(fig)

    def test_pending_changes_belong_to_the_root_figure(self):
        from unittest.mock import patch
        from matplotlib_rs import artist
        from matplotlib_rs.figure import Figure

        first, second = Figure(), Figure()
        ax = first.subfigures().subplots()
        other = second.subplots()
        line, = ax.plot([0, 1])
        sibling, = other.plot([2, 3])
        with (patch.object(line, "_rs_sync", wraps=line._rs_sync) as sync,
              patch.object(sibling, "_rs_sync", wraps=sibling._rs_sync) as sync_other):
            line.set_color("red")
            # Setting ticks on an unrelated figure used to drain every
            # worker's pending changes, even during another worker's draw.
            other.tick_params(length=8)
            sync.assert_not_called()
            with artist._rs_drawing(first):
                sibling.set_color("green")
                second._rs_sync_all()
                first._rs_sync_all()
            sync_other.assert_called_once_with()
            sync.assert_not_called()
            first._rs_sync_all()
            sync.assert_called_once_with()

    def test_threads_drawing_at_the_same_time(self):
        # (a renderer belongs to the thread that created it, and must be
        # freed by it: every thread draws figures of its own and collects
        # them itself; PNG compression releases the GIL, so the threads'
        # parallel loops overlap)
        rs.rc_file(RC)
        from matplotlib_rs.figure import Figure
        freeing = threading.Lock()
        gc.disable()
        self.addCleanup(gc.enable)

        def save(seed):
            fig = Figure(figsize=(6, 4), dpi=80)
            ax = fig.subplots()
            many_markers(ax, 3000, seed).set_label("markers")
            ax.plot([-2, 2], [seed - 2, 2 - seed], label=f"line {seed}")
            ax.legend()
            out = io.BytesIO()
            fig.savefig(out, format="png")
            with freeing:
                fig = ax = None
                gc.collect()
            return out.getvalue()

        expected = [save(seed) for seed in range(4)]
        results = [[] for _ in expected]

        def work(seed):
            for _ in range(3):
                results[seed].append(save(seed))

        threads = [threading.Thread(target=work, args=(seed,)) for seed in range(len(expected))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(300)
        for seed, r in enumerate(results):
            self.assertEqual(r, [expected[seed]] * 3)
        # (what a legend keeps while it draws is per thread, and gone)
        self.assertIsNone(roffsetbox._rs_kept.extents)


# --- colours, transforms and Python-drawn Axes -------------------------------

def rgba_rows():
    f = np.random.default_rng(3).uniform(size=(30, 4))
    return {
        "rows": list(f), "rgb rows": list(f[:, :3]), "float32": list(f.astype(np.float32)),
        "float16 rgb": list(f[:, :3].astype(np.float16)), "big-endian": list(f.astype(">f8")),
        "strided": list(f[:, ::-1]), "tuple": tuple(f[:4]),
        "nan and -0": [np.array([np.nan, 0.5, -0.0, 1.0])] * 3,
        # (not rows of one kind: converted one colour at a time)
        "mixed lengths": [f[0], f[1, :3]], "ints": [np.array([0, 1, 1, 1])] * 2,
        "masked": [np.ma.array(f[0], mask=[0, 1, 0, 0])] * 2,
        "2-D rows": [f[:1]] * 2, "with a name": [f[0], "red", "none"],
        "bools": [np.array([True, False, True, True])] * 2,
    }


class RgbaRowsTests(unittest.TestCase):
    def test_same_bits_as_matplotlib(self):
        for name, c in rgba_rows().items():
            for alpha in (None, 0.25, np.linspace(0, 1, len(c))):
                with self.subTest(name, alpha=alpha):
                    try:
                        expected = mpl.colors.to_rgba_array(c, alpha)
                    except ValueError as e:
                        with self.assertRaises(ValueError) as got:
                            rs.colors.to_rgba_array(c, alpha)
                        self.assertEqual(str(got.exception), str(e))
                        continue
                    got = rs.colors.to_rgba_array(c, alpha)
                    self.assertEqual((got.dtype, got.shape, got.flags.c_contiguous),
                                     (expected.dtype, expected.shape, expected.flags.c_contiguous))
                    self.assertEqual(got.tobytes(), expected.tobytes())

    def test_out_of_range_values_raise_as_matplotlib(self):
        for c in ([np.array([0.1, 1.5, 0.2, 1.0])], [np.zeros(4), np.array([0.1, -0.5, 0.2])],
                  [np.array([0.1, np.inf, 0.2])]):
            with self.assertRaises(ValueError) as expected:
                mpl.colors.to_rgba_array(c)
            with self.assertRaises(ValueError) as got:
                rs.colors.to_rgba_array(c)
            self.assertEqual(str(got.exception), str(expected.exception))

    def test_rows_are_not_converted_one_at_a_time(self):
        from unittest.mock import patch
        rows = rgba_rows()["rows"]
        with patch.object(rs.colors, "to_rgba", wraps=rs.colors.to_rgba) as to_rgba:
            rs.colors.to_rgba_array(rows)
        # (only the attempt to read the whole sequence as one colour)
        self.assertEqual(to_rgba.call_count, 1)

    def test_bar3d_same_as_matplotlib(self):
        def bars(ax):
            x, y = np.indices((4, 3)).reshape(2, -1)
            ax.bar3d(x, y, 0, 0.8, 0.8, x + y + 1, color=["C1", "C2", "C3"] * 4)
        figs = [figure(m, p, bars, subplot_kw={"projection": "3d"}) for m, p in SIDES]
        np.testing.assert_array_equal(canvas(figs[0][0]), canvas(figs[1][0]))
        rplt.close(figs[0][0])
        mplt.close(figs[1][0])


class AffineTransformTests(unittest.TestCase):
    def test_same_bits_and_errors_as_matplotlib(self):
        from matplotlib import _path as mpl_path
        rng = np.random.default_rng(5)
        m = np.array([[2.0, 0.1, 3.0], [0.2, 1.5, -1.0], [0.0, 0.0, 1.0]])
        big = rng.normal(size=(1001, 2)) * 1e3
        points = {
            "rows": big, "float32": big.astype(np.float32), "ints": np.arange(10).reshape(5, 2),
            "strided": big[::3], "fortran": np.asfortranarray(big), "list": [[1.0, 2.0], [3.0, 4.0]],
            "point": np.array([1.0, -2.0]), "row of an array": big[5], "tuple point": (1.5, 2.5),
            "empty": np.zeros((0, 2)), "empty, 3 columns": np.zeros((0, 3)),
            "special values": np.array([[np.nan, -0.0], [np.inf, -np.inf], [1e308, 5e-324]]),
            "objects": np.array([[1.0, 2.0]], dtype=object), "read-only": np.frombuffer(big.tobytes()).reshape(-1, 2),
            "3 values": np.array([1.0, 2.0, 3.0]), "3 columns": np.ones((3, 3)),
            "3-D": np.ones((2, 2, 2)), "0-D": np.array(1.0),
        }
        matrices = {"float64": m, "float32": m.astype(np.float32), "list": m.tolist(), "None": None,
                    "fortran": np.asfortranarray(m), "ints": np.eye(3, dtype=int), "2 x 3": np.ones((2, 3))}

        def call(f, pts, mtx):
            try:
                r = f(pts, mtx)
            except Exception as e:
                return type(e), str(e)
            return type(r), r.dtype, r.shape, r.flags.c_contiguous, r.tobytes()

        for pname, pts in points.items():
            for mname, mtx in matrices.items():
                with self.subTest(pname, matrix=mname):
                    self.assertEqual(call(_path.affine_transform, pts, mtx),
                                     call(mpl_path.affine_transform, pts, mtx))


def python_drawn_scenes():
    th = np.linspace(0, 2 * np.pi, 200)

    def polar(ax):
        line, = ax.plot(th, 1 + 0.4 * np.sin(4 * th))
        text = ax.text(1.0, 1.2, "polar")
        return line, text

    def space(ax):
        line, = ax.plot(np.cos(th), np.sin(th), th / 5)
        text = ax.text(0, 0, 1, "3D")
        ax.plot_trisurf([0, 1, 0, 1], [0, 0, 1, 1], [0, 1, 1, 2])
        return line, text

    return {"polar": polar, "3d": space}


class PythonDrawnAxesTests(unittest.TestCase):
    def test_changes_after_a_draw_are_drawn(self):
        for proj, scene in python_drawn_scenes().items():
            with self.subTest(proj):
                images = []
                for m, p in SIDES:
                    fig, ax, (line, text) = figure(m, p, scene, subplot_kw={"projection": proj})
                    first = canvas(fig)
                    line.set_color("C3")
                    line.set_linewidth(3)
                    text.set_text("changed")
                    text.set_color("C2")
                    ax.xaxis.get_major_ticks()[0].label1.set_color("C1")
                    images.append((first, canvas(fig)))
                    p.close(fig)
                (rs_first, rs_changed), (mpl_first, mpl_changed) = images
                np.testing.assert_array_equal(rs_first, mpl_first)
                np.testing.assert_array_equal(rs_changed, mpl_changed)
                self.assertFalse(np.array_equal(rs_first, rs_changed))

    def test_their_artists_are_not_queued(self):
        for proj, scene in python_drawn_scenes().items():
            with self.subTest(proj):
                fig, ax, (line, text) = figure(rs, rplt, scene, subplot_kw={"projection": proj})
                fig.canvas.draw()
                line.set_color("C3")
                text.set_text("changed")
                self.assertNotIn(line, fig._rs_dirty)
                self.assertNotIn(text, fig._rs_dirty)
                rplt.close(fig)

    def test_artists_of_the_rust_model_are_queued(self):
        def scene(ax):
            line, = ax.plot([0, 1], [1, 0])
            return line, ax.text(0.5, 0.5, "added")

        def change(ax, line, text):
            # (reading the ticks pushes the changes made so far)
            label = ax.xaxis.get_major_ticks()[0].label1
            line.set_color("C3")
            text.set_color("C2")
            label.set_color("C1")
            return label

        images = []
        for m, p in SIDES:
            fig, ax, (line, text) = figure(m, p, scene)
            fig.canvas.draw()
            label = change(ax, line, text)
            if m is rs:
                for a in (line, text, label):
                    self.assertIn(a, fig._rs_dirty)
            images.append(canvas(fig))
            p.close(fig)
        np.testing.assert_array_equal(*images)


if __name__ == "__main__":
    unittest.main()
