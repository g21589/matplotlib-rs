"""Lines of ``plot`` created when they are first read (axes/_plot.py): the
canvases, files, data limits and property cycles of figures whose lines were
never created are those of Matplotlib and of lines created at once
(``MPLRS_LAZY=0``); reading the returned list or the Axes' children creates
them, as plot would have; the data limits, ``relim``, tight boxes and the
best place of a legend do not."""
import io
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib as mpl
import matplotlib.pyplot as mplt
import matplotlib_rs as rs
import matplotlib_rs.pyplot as rplt
from matplotlib_rs.axes import _base_rs, _plot

RC = Path(__file__).resolve().parents[1] / "mplrc/matplotlibrc"


def pending(lines):
    """Whether the lines of *lines* (as plot returned them) are not created
    yet (the lines of the last turn of the cycle aside)."""
    return (type(lines) is _base_rs._PendingList and lines._pending is not None
            and all(m is None for m in lines._pending.made))


def scenarios():
    """name: (plot(ax) returning plot's lines, whether they stay pending
    through a draw)."""
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(100, 64)).cumsum(axis=0)
    x = np.linspace(-1, 1, 100)
    ints = rng.integers(0, 9, size=(50, 40))
    walks = np.cumsum(rng.normal(size=(1000, 32)), axis=0)
    Z = Y.copy()
    Z[:, 0] = np.nan  # (a first line without points)
    Z[5:9, 3] = np.nan
    Z[0, 4] = np.inf
    S = Y[:30, :40].copy()
    S[:, 0] = 0.0
    S[:, 1] = -0.0
    S[0, 3], S[1, 3] = 0.0, -0.0  # (both zeros in one line: NumPy decides)

    def prop_cycle(ax):
        ax.set_prop_cycle(color=["r", "g", "b"], linestyle=["-", "--", ":"])
        return ax.plot(Y[:, :37])

    def log(ax):
        ax.set_yscale("log")
        return ax.plot(np.abs(Y) + 0.1)

    def zorder(ax):
        ax.bar([10, 50], [5, -5], width=30, zorder=2.5)
        return ax.plot(Y, zorder=2.5, lw=3)

    def two_calls(ax):
        ax.plot(Y[:, :40])
        return ax.plot(Y[:, 20:] + 5, "--")

    def after_a_line(ax):
        ax.plot([5, 6], [-0.0, 1.0])
        return ax.plot(np.abs(Y))

    def relim(ax):
        lines = ax.plot(Y)
        ax.plot([-0.0, 3], [2, 4])
        ax.set_xlim(10, 20)
        ax.relim()
        ax.autoscale_view()
        return lines

    def legend_best(ax):
        lines = ax.plot(Y)
        ax.plot([0, 99], [0, 0], "k", label="zero")
        ax.legend(loc="best")
        return lines

    def labelled(ax):
        lines = ax.plot(Y[:, :40], label="walk")
        ax.legend(fontsize=4)
        return lines

    def legend_of_labels(ax):
        # (labels alone: the first handles in the order of the children)
        lines = ax.plot(Y)
        ax.legend(["first", "second", "third"], fontsize=6, loc="upper left")
        ax.get_figure().legend(labels=["one", "two"], fontsize=6, loc="lower right")
        return lines

    return {
        "basic": (lambda ax: ax.plot(Y), True),
        "x and y": (lambda ax: ax.plot(x, Y, lw=0.8, alpha=0.7), True),
        "format": (lambda ax: ax.plot(Y[:, :40], "o-", markersize=2), True),
        "markers": (lambda ax: ax.plot(Y[::4, :33], ".", ms=3), True),
        "one color": (lambda ax: ax.plot(Y, color="k", lw=0.5), True),
        "integers": (lambda ax: ax.plot(np.arange(50), ints), True),
        "float32": (lambda ax: ax.plot(Y.astype(np.float32)), True),
        "2D x": (lambda ax: ax.plot(np.arange(30.0)[:, None] * np.arange(1, 46),
                                    np.ones((30, 45)) * np.arange(45)), True),
        "2D x, 1D y": (lambda ax: ax.plot(np.arange(30.0)[:, None] * np.arange(1, 46),
                                          np.arange(30.0)), True),
        "non-finite": (lambda ax: ax.plot(Z), True),
        "signed zeros": (lambda ax: ax.plot(np.zeros(30) * -1.0, S), True),
        "prop cycle": (prop_cycle, True),
        "dashes": (lambda ax: ax.plot(Y, dashes=[2, 1], gapcolor="y", lw=1), True),
        "log": (log, True),
        "zorder": (zorder, True),
        "two calls": (two_calls, True),
        "after a line": (after_a_line, True),
        "single points": (lambda ax: ax.plot(np.ones((1, 50)) * np.arange(50), "o"), True),
        "long lines": (lambda ax: ax.plot(walks, lw=0.3), True),
        "invisible": (lambda ax: ax.plot(Y, visible=False), True),
        "relim": (relim, True),
        "legend best": (legend_best, True),
        "labelled": (labelled, False),  # (the legend shows every line)
        "legend of labels": (legend_of_labels, False),  # (it takes the first lines)
    }


def render(module, pyplot, plot, **kwargs):
    module.rc_file(RC)
    fig, ax = pyplot.subplots(figsize=(6, 4), dpi=80, **kwargs)
    return fig, ax, plot(ax)


def canvas(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def state(ax):
    """The data limits (to the sign of zeros), view limits and place in the
    property cycle of *ax*."""
    return (ax.dataLim.get_points().tobytes(), ax.dataLim.minpos.tobytes(),
            ax.viewLim.get_points().tolist(), ax.ignore_existing_data_limits,
            ax._get_lines._prop_cycle._idx)


class LazyEnv:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.old = os.environ.get("MPLRS_LAZY")
        os.environ["MPLRS_LAZY"] = self.value

    def __exit__(self, *exc):
        if self.old is None:
            del os.environ["MPLRS_LAZY"]
        else:
            os.environ["MPLRS_LAZY"] = self.old


def vector(fig, fmt):
    """The file *fmt* of *fig*, without its varying parts."""
    rs.rcParams["svg.hashsalt"] = "lazy lines"
    buf = io.BytesIO()
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    try:
        fig.savefig(buf, format=fmt, metadata={"Date": None} if fmt != "eps" else None)
    finally:
        if epoch is None:
            del os.environ["SOURCE_DATE_EPOCH"]
        else:
            os.environ["SOURCE_DATE_EPOCH"] = epoch
    return buf.getvalue()


class LazyPlotTests(unittest.TestCase):
    def test_canvases(self):
        for name, (plot, stays) in scenarios().items():
            with self.subTest(name):
                fig, ax, lines = render(rs, rplt, plot)
                self.assertTrue(pending(lines) or not stays)
                lazy = canvas(fig)
                self.assertEqual(pending(lines), stays)
                lazy_state = state(ax)
                n = len(lines)
                rplt.close(fig)
                with LazyEnv("0"):
                    fig, ax, lines = render(rs, rplt, plot)
                    self.assertIs(type(lines), list)
                    eager = canvas(fig)
                    self.assertEqual(state(ax), lazy_state)
                    rplt.close(fig)
                fig, ax, lines = render(mpl, mplt, plot)
                reference = canvas(fig)
                self.assertEqual(state(ax), lazy_state)
                self.assertEqual(len(lines), n)
                mplt.close(fig)
                np.testing.assert_array_equal(lazy, eager)
                np.testing.assert_array_equal(lazy, reference)

    def test_lines(self):
        # Reading the list (or the children) creates the lines, once: those
        # plot creates at once, with the same attributes and data, each its
        # own copy of its column.
        rng = np.random.default_rng(4)
        Y = rng.normal(size=(40, 45))
        x = np.arange(40, dtype=np.int32)
        made = {}
        for lazy in ("1", "0"):
            with LazyEnv(lazy):
                fig, ax, _ = render(rs, rplt, lambda ax: ax.plot([0, 1], [1, 0]))
                lines = ax.plot(x, Y, "o-", ms=2, label="_hidden")
                self.assertEqual(pending(lines), lazy == "1")
                canvas(fig)
                self.assertEqual(pending(lines), lazy == "1")
                self.assertEqual(len(lines), 45)
                self.assertEqual(len(ax.lines), 46)
                self.assertEqual(pending(lines), lazy == "1")
                self.assertIs(lines[3], ax.lines[4])
                self.assertIs(lines[3], ax.get_children()[4])
                self.assertFalse(pending(lines))
                self.assertEqual(len({id(line) for line in lines}), 45)
                made[lazy] = (fig, ax, lines)
        (_, ax1, lazy), (_, ax0, eager) = made["1"], made["0"]
        Y[0, 0] = 99  # (the lines have copies)
        getters = ("get_label", "get_color", "get_linestyle", "get_linewidth", "get_marker",
                   "get_markersize", "get_markerfacecolor", "get_markeredgecolor",
                   "get_markeredgewidth", "get_alpha", "get_zorder", "get_visible",
                   "get_clip_on", "get_drawstyle", "get_fillstyle", "get_antialiased",
                   "get_dash_capstyle", "get_solid_joinstyle", "get_gapcolor",
                   "_get_in_autoscale", "get_animated", "get_in_layout", "get_gid")
        for a, b in zip(lazy, eager):
            for getter in getters:
                self.assertEqual(getattr(a, getter)(), getattr(b, getter)(), getter)
            for orig in (True, False):
                for get in ("get_xdata", "get_ydata"):
                    u, v = getattr(a, get)(orig=orig), getattr(b, get)(orig=orig)
                    self.assertEqual(u.dtype, v.dtype)
                    np.testing.assert_array_equal(u, v)
            np.testing.assert_array_equal(a.get_path().vertices, b.get_path().vertices)
            self.assertEqual(a.get_clip_box().bounds, b.get_clip_box().bounds)
            self.assertIs(a.get_transform(), ax1.transData)
            self.assertIs(a.axes, ax1)
            self.assertIs(a.get_figure(), ax1.get_figure())
            self.assertEqual(a._remove_method, ax1._children.remove)
        self.assertEqual(lazy[0].get_ydata()[0], made["0"][2][0].get_ydata()[0])
        self.assertFalse(any(np.shares_memory(a.get_ydata(), b.get_ydata())
                             for a, b in zip(lazy, lazy[1:])))
        rplt.close("all")

    def test_labels_and_cycle(self):
        # The automatic labels of the lines are their places among the
        # children; the property cycle is where plot leaves it, whatever its
        # length and where it stood.
        rng = np.random.default_rng(5)
        for ncols, start, colors in ((32, 0, None), (45, 3, None), (41, 1, ["r", "g", "b"]),
                                     (40, 0, ["k"]), (64, 7, None)):
            with self.subTest(ncols=ncols, start=start, colors=colors):
                Y = rng.normal(size=(20, ncols))
                results = []
                for lazy in ("1", "0"):
                    with LazyEnv(lazy):
                        fig, ax, _ = render(rs, rplt, lambda ax: None)
                        if colors is not None:
                            ax.set_prop_cycle(color=colors)
                        for i in range(start):
                            ax.plot([i, i + 1])
                        ax.bar([0, 1], [1, 2])
                        lines = ax.plot(Y)
                        self.assertEqual(pending(lines), lazy == "1")
                        idx = ax._get_lines._prop_cycle._idx
                        results.append((idx, [(a.get_label(), a.get_color()) for a in lines],
                                        [c.get_label() for c in ax._children]))
                        rplt.close(fig)
                self.assertEqual(results[0], results[1])

    def test_labels_given(self):
        Y = np.ones((10, 40)) * np.arange(40)
        fig, ax, lines = render(rs, rplt, lambda ax: ax.plot(Y, label="all"))
        self.assertTrue(pending(lines))
        handles, labels = ax.get_legend_handles_labels()
        self.assertEqual(labels, ["all"] * 40)
        self.assertEqual(handles, list(lines))
        rplt.close(fig)

    def test_data_limits(self):
        # The limits of the lines added at once are those of the lines
        # added one after the other, to the sign of zeros, whatever the
        # limits were (and whether they were to be ignored).
        rng = np.random.default_rng(6)
        Y = rng.normal(size=(30, 40))
        cases = {
            "fresh": (lambda ax: None, Y),
            "ignored": (lambda ax: ax.update_datalim([[0.5, 0.5]]), Y),
            "existing": (lambda ax: ax.plot([-5, 50], [0, 0]), Y),
            "existing, ignore": (lambda ax: (ax.plot([-5, 50], [0, 0]),
                                             setattr(ax, "ignore_existing_data_limits", True)), Y),
            "all nan first": (lambda ax: None, np.where(np.arange(40) == 0, np.nan, Y)),
            "all nan": (lambda ax: None, np.full((30, 40), np.nan)),
            "zeros": (lambda ax: ax.plot([0.0], [-0.0]), np.where(Y > 0, 0.0, -0.0)),
            "both zeros": (lambda ax: None, np.tile(np.where(np.arange(30) % 2, 0.0, -0.0)[:, None], 40)),
            "positive": (lambda ax: None, np.abs(Y) + 1e-300),
        }
        for name, (before, data) in cases.items():
            with self.subTest(name):
                results = []
                for lazy in ("1", "0"):
                    with LazyEnv(lazy):
                        fig, ax, _ = render(rs, rplt, lambda ax: None)
                        before(ax)
                        lines = ax.plot(np.arange(30) * -1.0, data)
                        self.assertEqual(pending(lines), lazy == "1")
                        results.append(state(ax))
                        ax.relim()
                        results.append(state(ax))
                        rplt.close(fig)
                fig, ax, _ = render(mpl, mplt, lambda ax: None)
                before(ax)
                ax.plot(np.arange(30) * -1.0, data)
                reference = state(ax)
                ax.relim()
                self.assertEqual(results, [reference, state(ax)] * 2)
                mplt.close(fig)

    def test_changes(self):
        def mutate(module, pyplot):
            fig, ax, lines = render(module, pyplot, lambda ax: ax.plot(np.ones((5, 40)) * np.arange(40)))
            other = ax.plot(np.zeros((5, 40)) + np.arange(5)[:, None])
            first = canvas(fig)
            lines[3].set_color("red")
            lines[4].set_linewidth(4)
            lines[6].remove()
            lines[7].set_data([0, 4], [0, 40])
            for line in other[::2]:
                line.remove()
            ax.relim()
            ax.autoscale_view()
            return first, canvas(fig), [c.get_label() for c in ax._children]

        lazy = mutate(rs, rplt)
        reference = mutate(mpl, mplt)
        np.testing.assert_array_equal(lazy[0], reference[0])
        np.testing.assert_array_equal(lazy[1], reference[1])
        self.assertEqual(lazy[2], reference[2])
        rplt.close("all")
        mplt.close("all")

    def test_cleared(self):
        # As Axes.clear leaves the lines that exist.
        results = []
        for module, pyplot in ((rs, rplt), (mpl, mplt)):
            fig, ax, lines = render(module, pyplot, lambda ax: ax.plot(np.ones((5, 40))))
            ax.clear()
            line = lines[0]
            try:
                line.remove()
            except NotImplementedError as error:
                removed = str(error)
            results.append((len(ax.lines), len(lines), line.axes, line.get_figure(), removed))
            canvas(fig)
            pyplot.close(fig)
        self.assertEqual(results[0], results[1])

    def test_tight_boxes(self):
        # Lines not created yet are fully clipped to the Axes, as the lazy
        # bars and boxplots: plot creates the lines at once where they are
        # not (for some sizes, the clip box of the Axes' Rectangle patch is
        # not exactly the Axes box), and tight boxes leave the others out,
        # as Matplotlib leaves out fully clipped lines; the files are those
        # of lines created at once, saved at other resolutions too.
        Y = np.random.default_rng(8).normal(size=(30, 40))
        rs.rc_file(RC)
        fig, ax = rplt.subplots(figsize=(4, 3), dpi=60)
        self.assertIs(type(ax.plot(Y)), list)
        rplt.close(fig)
        for save_dpi in (150, 72):
            with self.subTest(save_dpi=save_dpi):
                files = []
                for lazy in ("1", "0"):
                    with LazyEnv(lazy):
                        rs.rc_file(RC)
                        fig, ax = rplt.subplots(figsize=(6, 4.8), dpi=100)
                        lines = ax.plot(Y, lw=4)
                        ax.set_xlim(5, 10)
                        for layout in (False, True):
                            if layout:
                                fig.tight_layout()
                            buf = io.BytesIO()
                            fig.savefig(buf, format="png", dpi=save_dpi, bbox_inches="tight")
                            files.append(buf.getvalue())
                        self.assertEqual(pending(lines), lazy == "1")
                        rplt.close(fig)
                self.assertEqual(files[:2], files[2:])

    def test_not_created(self):
        # Drawing, saving, laying out, relim, a legend in the best place and
        # the lengths of the lists create no line.
        Y = np.random.default_rng(9).normal(size=(60, 50)).cumsum(axis=0)
        fig, ax, lines = render(rs, rplt, lambda ax: ax.plot(Y))
        ax.plot([0, 59], [0, 0], label="zero")
        ax.legend(loc="best")
        fig.tight_layout()
        for fmt in ("png", "svg", "pdf"):
            fig.savefig(io.BytesIO(), format=fmt)
        ax.relim()
        self.assertEqual((len(lines), len(ax.lines)), (50, 51))
        self.assertTrue(lines and pending(lines))
        rplt.close(fig)

    def test_vector_files(self):
        plot, _ = scenarios()["format"]
        for fmt in ("svg", "pdf", "eps"):
            with self.subTest(fmt):
                fig, ax, lines = render(rs, rplt, plot)
                lazy = vector(fig, fmt)
                self.assertTrue(pending(lines))
                rplt.close(fig)
                with LazyEnv("0"):
                    fig, ax, lines = render(rs, rplt, plot)
                    eager = vector(fig, fmt)
                    rplt.close(fig)
                self.assertEqual(lazy, eager)

    def test_eager_fallbacks(self):
        Y = np.random.default_rng(10).normal(size=(20, 40))
        fig, ax, _ = render(rs, rplt, lambda ax: None)
        polar = fig.add_subplot(2, 2, 4, projection="polar")
        dates = np.arange("2024-01-01", "2024-01-21", dtype="datetime64[D]")
        cases = {
            "few lines": lambda: ax.plot(Y[:, :_plot.MIN_LINES - 1]),
            "long lines": lambda: ax.plot(np.ones((_plot.MAX_POINTS + 1, 40))),
            "labels": lambda: ax.plot(Y, label=[f"l{i}" for i in range(40)]),
            "steps": lambda: ax.plot(Y, drawstyle="steps"),
            "markevery": lambda: ax.plot(Y, marker="o", markevery=3),
            "picker": lambda: ax.plot(Y, picker=True),
            "animated": lambda: ax.plot(Y, animated=True),
            "transform": lambda: ax.plot(Y, transform=ax.transAxes),
            "clip_on": lambda: ax.plot(Y, clip_on=False),
            "rasterized": lambda: ax.plot(Y, rasterized=True),
            "data": lambda: ax.plot("x", "y", data={"x": np.arange(20), "y": Y}),
            "two groups": lambda: ax.plot(Y, Y, "o", Y),
            "nested lists": lambda: ax.plot(Y.tolist()),
            "masked": lambda: ax.plot(np.ma.masked_greater(Y, 1)),
            "bools": lambda: ax.plot(Y > 0),
            "polar": lambda: polar.plot(Y),
            "dates": lambda: fig.add_subplot(2, 2, 3).plot(dates, Y),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, plot in cases.items():
                with self.subTest(name):
                    lines = plot()
                    self.assertIs(type(lines), list)
            with LazyEnv("0"):
                self.assertIs(type(ax.plot(Y)), list)
            with self.subTest("conflict"):
                with self.assertWarnsRegex(UserWarning, "redundantly defined"):
                    self.assertIs(type(ax.plot(Y, "r", color="b")), list)
        # methods plot relies on, replaced on the instance or the class: the
        # replacements make every line
        get_lines = ax._get_lines
        for owner, name in ((ax, "add_line"), (type(ax), "add_line"),
                            (type(ax), "_update_line_limits"), (type(ax), "_set_artist_props"),
                            (get_lines, "_make_line"), (type(get_lines), "_make_line")):
            calls = []
            original = getattr(owner, name)  # (a function on a class, else a bound method)

            def counting(*args, original=original, calls=calls):
                calls.append(None)
                return original(*args)

            where = getattr(owner, "__name__", type(owner).__name__)
            with self.subTest(f"{where}.{name}"), mock.patch.object(owner, name, counting):
                self.assertIs(type(ax.plot(Y)), list)
                self.assertGreaterEqual(len(calls), Y.shape[1])
        self.assertTrue(pending(ax.plot(Y)))
        rplt.close(fig)


if __name__ == "__main__":
    unittest.main()
