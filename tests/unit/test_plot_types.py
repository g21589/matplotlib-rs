"""Shortcuts taken by the official plot types, against Matplotlib:

- streamlines integrated, and the paths of plain arrows made, in the Rust core;
- the faces of voxels found at once;
- artists made in a state kept from others like them, as long as no rcParam
  changes;
- the lines and labels of ticks, and colorizers, made when first used;
- round markers drawn on several threads, and the mask of a clip path kept for
  the artists that share it;
- `pyplot.savefig` not drawing the frame again that it just saved.
"""
import io
from pathlib import Path
import sys
import unittest
from unittest import mock
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib as mpl
import matplotlib.patches
import matplotlib.pyplot as mplt
import matplotlib_rs as rs
import matplotlib_rs.patches
import matplotlib_rs.pyplot as rplt
from matplotlib_rs import _axis_py, _mplrs, patches as rpatches, streamplot as rstreamplot
from matplotlib_rs.backends.backend_agg import FigureCanvasAgg

RC = Path(__file__).resolve().parents[1] / "mplrc/matplotlibrc"
SIDES = ((rs, rplt), (mpl, mplt))


def pixels(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


class Case(unittest.TestCase):
    def setUp(self):
        for module, _ in SIDES:
            module.rc_file(RC)

    def tearDown(self):
        for module, pyplot in SIDES:
            pyplot.close("all")
            module.rc_file(RC)

    def both(self, plot, **kwargs):
        """``plot(module, pyplot)`` with both, which must return equal values."""
        ours, theirs = (plot(*side, **kwargs) for side in SIDES)
        self.same(ours, theirs)
        return ours

    def same(self, a, b, where=""):
        if isinstance(b, (list, tuple)):
            self.assertEqual(len(a), len(b), where)
            for i, (x, y) in enumerate(zip(a, b)):
                self.same(x, y, f"{where}[{i}]")
        elif isinstance(b, np.ndarray):
            self.assertEqual(np.shape(a), b.shape, where)
            np.testing.assert_array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b), where)
            np.testing.assert_array_equal(np.ma.getdata(a), np.ma.getdata(b), where)
        else:
            self.assertEqual(a, b, where)


class Streamplot(Case):
    @staticmethod
    def field(kind, nx=23, ny=17):
        rng = np.random.default_rng(kind)
        x, y = np.linspace(-3, 2, nx), np.linspace(-1, 1.5, ny)
        X, Y = np.meshgrid(x, y)
        u, v = 1 + Y - X ** 2, np.sin(3 * X) * Y + .3
        if kind == 1:
            u, v = rng.normal(size=(2, ny, nx))
        elif kind == 2:
            u[4:7, 5:9] = np.nan
            v = np.ma.array(v, mask=rng.random(v.shape) < .05)
        elif kind == 3:
            u, v = np.round(u).astype(np.float32), np.zeros_like(v)
        return x, y, u, v

    def compare(self, kind, xscale="linear", **kwargs):
        def plot(module, pyplot):
            fig, ax = pyplot.subplots(figsize=(4, 3))
            x, y, u, v = self.field(kind)
            ax.set_xscale(xscale)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                made = ax.streamplot(x, y, u, v, **kwargs)
            return ([p.vertices for p in made.lines.get_paths()],
                    [(p.vertices, p.codes) for p in made.arrows.get_paths()],
                    [(p.get_path().vertices, p.get_path().codes, p.get_facecolor(),
                      p.get_linewidth(), p.get_zorder(), p.get_window_extent().extents,
                      vars(p.get_arrowstyle()), vars(p.get_connectionstyle()))
                     for p in ax.patches],
                    ax.dataLim.get_points(), ax.dataLim.minpos, ax.get_xlim(), ax.get_ylim(),
                    pixels(fig))
        return self.both(plot)

    def test_same_as_matplotlib(self):
        for kind, kwargs in [
                (0, {}), (0, {"density": (.4, .9), "num_arrows": 3}),
                (0, {"color": self.field(0)[2], "linewidth": abs(self.field(0)[3])}),
                (0, {"start_points": [[-3, -1], [0, 0], [2, 1.5]]}),
                (0, {"broken_streamlines": False, "density": .3}),
                (0, {"xscale": "symlog", "arrowstyle": "->"}),
                (1, {"minlength": .3, "maxlength": 2.}),
                (1, {"integration_direction": "backward", "arrowsize": 2}),
                (1, {"integration_max_step_scale": .4, "integration_max_error_scale": 3.}),
                (2, {}), (3, {"arrowstyle": "fancy"})]:
            with self.subTest(kind=kind, **{k: str(v)[:20] for k, v in kwargs.items()}):
                self.compare(kind, **kwargs)

    def test_done_in_rust(self):
        fig, ax = rplt.subplots()
        with mock.patch.object(rstreamplot._mplrs, "streamlines",
                               wraps=_mplrs.streamlines) as streamlines, \
             mock.patch.object(rpatches._mplrs, "arrow_data_paths",
                               wraps=_mplrs.arrow_data_paths) as arrows:
            ax.streamplot(*self.field(0))
        self.assertEqual(streamlines.call_count, 1)
        self.assertEqual(arrows.call_count, len(ax.patches))

    def test_arrows_are_independent(self):
        fig, ax = rplt.subplots()
        ax.streamplot(*self.field(0))
        a, b = ax.patches[:2]
        a.get_arrowstyle().head_length = 9
        a.set_positions((0, 0), (1, 1))
        self.assertNotEqual(b.get_arrowstyle().head_length, 9)
        self.assertNotEqual(b._posA_posB, a._posA_posB)
        a.remove()
        self.assertNotIn(a, ax.patches)


class Arrows(Case):
    def test_paths_same_as_matplotlib(self):
        rng = np.random.default_rng(0)
        styles = ["-", "->", "<-", "<->", "-|>", "<|-", "<|-|>", "|-|", "fancy",
                  "-|>,head_length=1.5,head_width=.7"]
        cases = []
        for i in range(400):
            a, b = rng.uniform(0, 300, (2, 2))
            if i % 9 == 0:
                b = a + rng.uniform(-5, 5, 2)
            if i % 50 == 0:
                b = a.copy()
            cases.append((tuple(a), tuple(b), dict(
                arrowstyle=styles[i % len(styles)],
                connectionstyle=["arc3", "arc3,rad=.3", "arc3,rad=-1.2", "angle3"][i % 4],
                shrinkA=[2, 0, 7.5][i % 3], shrinkB=[2, 0, 3][i % 3],
                mutation_scale=[1, 10, 23.5][i % 3], mutation_aspect=[1, .6, None][i % 3],
                linewidth=[0, 1, 2.5][i % 3])))

        def plot(module, pyplot):
            out = []
            for a, b, kwargs in cases:
                try:
                    arrow = module.patches.FancyArrowPatch(a, b, **kwargs)
                    path, filled = arrow._get_path_in_displaycoord()
                    paths, filled = ((path, filled) if np.iterable(filled)
                                     else ([path], [filled]))
                    out.append(([(p.vertices, p.codes) for p in paths],
                                [bool(f) for f in filled], arrow.get_path().vertices))
                except Exception as e:
                    out.append(type(e).__name__)
            return out
        self.both(plot)

    def test_drawn_the_same_as_matplotlib(self):
        def plot(module, pyplot):
            fig, ax = pyplot.subplots(figsize=(4, 3))
            for i, kwargs in enumerate([
                    {}, {"alpha": .4}, {"fc": "none", "ec": "r"}, {"ec": (0, 0, 1, .3)},
                    {"ls": "--"}, {"hatch": "//"}, {"lw": 0}, {"clip_on": False},
                    {"path_effects": [module.patheffects.withStroke(linewidth=5)]},
                    {"aa": False}, {"snap": True}, {"capstyle": "butt", "joinstyle": "miter"}]):
                ax.add_patch(module.patches.FancyArrowPatch(
                    (-.1, i / 12), (.9, i / 13 + .1), mutation_scale=15,
                    arrowstyle="-|>", **kwargs))
            ax.annotate("text", (.2, .2), (.6, .8), arrowprops=dict(arrowstyle="->"))
            return pixels(fig)
        import matplotlib.patheffects  # noqa: F401
        import matplotlib_rs.patheffects  # noqa: F401
        self.both(plot)


class Voxels(Case):
    def test_same_as_matplotlib(self):
        rng = np.random.default_rng(0)
        filled = rng.random((5, 4, 6)) < .4
        colors = rng.random((5, 4, 6, 4)).round(2)
        grid = np.indices((6, 5, 7)) * 1.5
        masked = np.ma.array(filled, mask=rng.random(filled.shape) < .2)
        for args, kwargs in [((filled,), {}), ((filled,), {"edgecolor": "k", "shade": False}),
                             ((filled,), {"facecolors": colors}), ((masked,), {}),
                             ((*grid, filled), {"alpha": .5}), ((np.ones((1, 1, 1)),), {}),
                             ((np.zeros((2, 2, 2)),), {})]:
            def plot(module, pyplot):
                fig, ax = pyplot.subplots(subplot_kw={"projection": "3d"}, figsize=(3, 3))
                made = ax.voxels(*args, **kwargs)
                return ([tuple(map(int, k)) for k in made],
                        [p.get_facecolor() for p in made.values()],
                        ax.get_xlim(), ax.get_ylim(), ax.get_zlim(), pixels(fig))
            with self.subTest(n=len(args), **{k: str(v)[:9] for k, v in kwargs.items()}):
                self.both(plot)


class KeptStates(Case):
    """Artists made after an rcParam changed follow it."""

    CHANGES = [
        {}, {"lines.linewidth": 4, "lines.linestyle": "--", "lines.marker": "s"},
        {"patch.linewidth": 3, "patch.edgecolor": "r", "patch.force_edgecolor": True},
        {"font.size": 14, "text.color": "g", "font.weight": "bold"},
        {"xtick.color": "r", "ytick.labelsize": 6, "grid.color": "b", "grid.linewidth": 3},
        {"xtick.major.size": 9, "ytick.direction": "in", "axes.grid": True},
        {"axes.edgecolor": "m", "axes.linewidth": 3, "axes.facecolor": ".9"},
        {"image.cmap": "gray", "lines.antialiased": False, "patch.antialiased": False},
        {"path.sketch": (2, 60, 3)}, {}]

    def plot(self, module, pyplot, projection=None):
        out = []
        for change in self.CHANGES:
            with module.rc_context(change):
                fig, ax = pyplot.subplots(figsize=(3, 2.4), subplot_kw={"projection": projection})
                ax.plot([0, 1, 2], [1, 3, 2], label="line")
                ax.scatter([0, 1], [2, 1], c=[3, 4])
                if projection is None:
                    ax.bar([0, 1], [1, 2])
                    ax.fill_between([0, 1], [0, 1])
                    ax.grid(True, axis="x")
                ax.legend()
                ax.set_title("title")
            # (drawn after the change is undone, as in Matplotlib)
            out.append(pixels(fig))
            pyplot.close(fig)
        return out

    def test_two_dimensional(self):
        self.both(self.plot)

    def test_polar(self):
        self.both(self.plot, projection="polar")

    def test_three_dimensional(self):
        self.both(self.plot, projection="3d")

    def test_axes_made_during_a_change(self):
        def plot(module, pyplot):
            fig = pyplot.figure(figsize=(4, 4))
            fig.add_subplot(311).plot([1, 2, 3])
            with module.rc_context({"font.weight": "bold", "xtick.labelsize": 15,
                                    "xtick.major.pad": 7, "grid.linewidth": 5,
                                    "ytick.color": "r"}):
                ax = fig.add_subplot(312)
                ax.plot([1, 2, 3])
                ax.grid(True)
            fig.add_subplot(313).grid(True)
            return pixels(fig)
        self.both(plot)

    def test_property_cycle_of_arrays(self):
        def plot(module, pyplot):
            out = []
            for n in (3, 4, 3):
                colors = module.colormaps["viridis"](np.linspace(0, 1, n))
                for width in (3, 4):
                    module.rcParams["axes.prop_cycle"] = module.cycler(color=colors[:, :width])
                    fig, ax = pyplot.subplots(figsize=(3, 2))
                    ax.plot(np.arange(6).reshape(2, 3))
                    out.append(pixels(fig))
            return out
        self.both(plot)

    def test_states_are_not_shared(self):
        (a,), (b,) = (rplt.figure().add_subplot().plot([1, 2], "o-") for _ in range(2))
        a.get_markerfacecolor()
        a.set(color="r", marker="s", linestyle=":", linewidth=7)
        self.assertEqual((b.get_marker(), b.get_linestyle()), ("o", "-"))
        self.assertNotEqual(b.get_linewidth(), 7)
        p, q = (rs.patches.Rectangle((0, 0), 1, 1) for _ in range(2))
        p.set(facecolor="r", hatch="/", capstyle="round")
        self.assertIsNone(q.get_hatch())
        self.assertEqual(q.get_capstyle(), "butt")
        t, u = (rs.text.Text(0, 0, "t") for _ in range(2))
        t.get_fontproperties().set_size(30)
        self.assertNotEqual(u.get_size(), 30)


class LateParts(Case):
    def test_ticks_same_as_matplotlib(self):
        def plot(module, pyplot, projection):
            out = []
            for prepare in range(4):
                fig, ax = pyplot.subplots(subplot_kw={"projection": projection}, figsize=(3, 3))
                ax.plot([0, 1, 2], [1, 3, 2])
                if prepare == 1:
                    ax.tick_params(axis="x", color="r", labelcolor="b", length=9, width=3)
                elif prepare == 2:
                    ax.set_xticks([.5, 1.5], ["a", "b"], color="r")
                    ax.xaxis.get_major_ticks()[0].tick1line.set_color("g")
                    ax.xaxis.get_major_ticks()[1].label2.set(visible=True, text="c")
                elif prepare == 3:
                    ax.set_yticklabels([])
                    ax.minorticks_on()
                fig.canvas.draw()
                for axis in (ax.xaxis, ax.yaxis):
                    for tick in axis.get_major_ticks():
                        for name in ("tick1line", "tick2line", "gridline"):
                            line = getattr(tick, name)
                            out.append((line.get_visible(), line.get_color(),
                                        line.get_linewidth(), str(line.get_marker()),
                                        line.get_markersize(), line.get_linestyle(),
                                        np.asarray(line.get_xdata()),
                                        np.asarray(line.get_ydata()), line.get_zorder()))
                        for name in ("label1", "label2"):
                            text = getattr(tick, name)
                            out.append((text.get_visible(), text.get_text(), text.get_color(),
                                        text.get_size(), text.get_ha(), text.get_va(),
                                        text.get_rotation(), text.get_position()))
                out.append(pixels(fig))
            return out
        for projection in ("polar", "3d", "mollweide"):
            with self.subTest(projection):
                self.both(plot, projection=projection)

    def test_parts_are_made_once_and_belong_to_the_tick(self):
        fig, ax = rplt.subplots(subplot_kw={"projection": "3d"})
        fig.canvas.draw()
        first, second = ax.xaxis.get_major_ticks()[2:4]
        self.assertTrue(first._rs_late)
        for name in _axis_py._TICK_PARTS:
            part = getattr(first, name)
            self.assertIs(getattr(first, name), part)
            self.assertIsNot(getattr(second, name), part)
            self.assertIs(part.get_figure(), fig)
            self.assertIs(part.axes, getattr(second, name).axes)
        with self.assertRaises(AttributeError):
            first.label3

    def test_colorizers(self):
        def plot(module, pyplot):
            fig, ax = pyplot.subplots(figsize=(3, 3))
            a, b = (ax.scatter([1, 2, 3], [i, i, i], s=200) for i in (1, 2))
            calls = []
            a.callbacks.connect("changed", lambda c: calls.append(c is a))
            a.set_array([1, 2, 3])
            a.set_cmap("gray")
            a.set_clim(0, 4)
            b.set(array=[3, 2, 1], norm="log")
            fig.colorbar(b)
            self.assertIsNot(a.colorizer, b.colorizer)
            return (calls, a.get_clim(), b.get_clim(), a.get_cmap().name, b.get_cmap().name,
                    type(b.norm).__name__, pixels(fig))
        self.both(plot)


class Collections(Case):
    def test_round_markers_on_threads(self):
        rng = np.random.default_rng(0)
        for n in (1, 31, 32, 90, 257):
            x, y, z = rng.random((3, n))

            def plot(module, pyplot):
                fig = pyplot.figure(figsize=(5, 2.5))
                fig.add_subplot(121).scatter(x, y, s=20 + 200 * z, c=z, alpha=.6, edgecolors="k")
                fig.add_subplot(122, projection="3d").scatter(x, y, z)
                return pixels(fig)
            with self.subTest(n):
                self.both(plot)

    def test_3d_collection_without_projection(self):
        def plot(module, pyplot):
            fig, ax = pyplot.subplots(subplot_kw={"projection": "3d"}, figsize=(3, 3))
            points = ax.scatter([0, 1], [0, 1], zs=0, zdir="y", c=["r", "b"], label="a")
            colors = points.get_facecolor(), points.get_edgecolor()
            ax.legend()  # (its handle is a 3D collection that has no axes)
            return colors, pixels(fig)
        self.both(plot)


class ClipPaths(Case):
    def test_shared_and_own_clip_paths(self):
        # The mask stays as the first artist with the clip path snapped it, and
        # a clip path is told from others by its vertices, wherever these are.
        def plot(module, pyplot, projection, transform, shared, order):
            fig, ax = pyplot.subplots(figsize=(3, 3), subplot_kw={"projection": projection})
            ax.set(xlim=(0, 1), ylim=(0, 1))
            circle = module.path.Path.circle((.51, .47), .33)
            for i, kind in enumerate(order):
                if kind == "line":
                    a, = ax.plot([.1, .9, .2], [.2, .8, .9], lw=30)
                elif kind == "markers":
                    a, = ax.plot([.2, .45, .8], [.4, .8, .5], "s", ms=25, alpha=.6)
                elif kind == "patch":
                    a = ax.add_patch(module.patches.Rectangle((.4, .1), .3, .5, color="C3"))
                else:
                    a = ax.scatter([.2, .5, .8], [.3, .8, .6], s=900)
                a.set_clip_path(circle if shared else circle.deepcopy(), getattr(ax, transform))
            return pixels(fig)
        kinds = ["line", "markers", "patch", "collection"]
        for projection, transform in ((None, "transAxes"), (None, "transData"),
                                      ("polar", "transAxes")):
            for shared in (True, False):
                for i in range(4):
                    order = kinds[i:] + kinds[:i]
                    with self.subTest(projection=projection, transform=transform,
                                      shared=shared, order=order):
                        self.both(plot, projection=projection, transform=transform,
                                  shared=shared, order=order)


class SavedFrames(Case):
    def draws(self, fig, **kwargs):
        """The number of times ``pyplot.savefig`` draws *fig*."""
        draw = type(fig.canvas).draw
        with mock.patch.object(FigureCanvasAgg, "draw", autospec=True, side_effect=draw) as m:
            out = io.BytesIO()
            rplt.savefig(out, **kwargs)
        self.assertFalse(fig.stale)
        return m.call_count

    def test_not_drawn_again(self):
        for projection in (None, "3d", "polar"):
            fig, ax = rplt.subplots(subplot_kw={"projection": projection})
            ax.plot([1, 2], [1, 2])
            self.assertEqual(self.draws(fig), 1)
            frame = np.asarray(fig.canvas.buffer_rgba()).copy()
            np.testing.assert_array_equal(frame, pixels(fig))
            ax.set_title("changed")
            self.assertTrue(fig.stale)
            self.assertEqual(self.draws(fig), 1)

    def test_drawn_again_where_it_matters(self):
        fig, ax = rplt.subplots()
        ax.plot([1, 2])
        for kwargs in ({"dpi": 50}, {"transparent": True}, {"facecolor": "r"},
                       {"bbox_inches": "tight"}):
            with self.subTest(**kwargs):
                self.assertGreater(self.draws(fig, **kwargs), 1)
                frame = np.asarray(fig.canvas.buffer_rgba()).copy()
                np.testing.assert_array_equal(frame, pixels(fig))
        self.assertEqual(self.draws(fig), 1)
        events = []
        cid = fig.canvas.mpl_connect("draw_event", events.append)
        self.assertEqual(self.draws(fig), 2)
        self.assertEqual(len(events), 2)
        fig.canvas.mpl_disconnect(cid)

        class Own(rs.lines.Line2D):
            pass
        line = ax.add_line(Own([0, 1], [0, 1]))
        self.assertEqual(self.draws(fig), 2)
        line.remove()
        self.assertEqual(self.draws(fig), 1)
        with mock.patch.object(rs.artist.Artist, "_any_animated", False):
            ax.lines[0].set_animated(True)
            self.assertEqual(self.draws(fig), 2)

    def test_same_files_as_matplotlib(self):
        def plot(module, pyplot):
            from PIL import Image
            fig, ax = pyplot.subplots(figsize=(3, 2))
            ax.plot([1, 2], "o-")
            out = []
            for kwargs in ({}, {"dpi": 60}, {"transparent": True}, {"bbox_inches": "tight"}, {}):
                file = io.BytesIO()
                pyplot.savefig(file, **kwargs)
                image = Image.open(file)
                out.append((image.mode, image.info.get("dpi"), np.asarray(image),
                            np.asarray(fig.canvas.buffer_rgba()).copy()))
                ax.set_xlim(0, 2)
            return out
        self.both(plot)


if __name__ == "__main__":
    unittest.main()
