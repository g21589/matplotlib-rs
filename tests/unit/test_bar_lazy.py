"""Bars created when they are first read (axes/_bar.py, `_pending_bars`):
the canvases, files and limits of figures whose bars were never created are
those of Matplotlib and of bars created at once (``MPLRS_LAZY=0``); reading
the container, its patches or the Axes' children creates them; the container
behaves as the tuple of its bars."""
import copy
import io
import os
from pathlib import Path
import pickle
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib as mpl
import matplotlib.pyplot as mplt
import matplotlib_rs as rs
import matplotlib_rs.pyplot as rplt
from matplotlib_rs.axes import _bar
from matplotlib_rs.container import BarContainer

RC = Path(__file__).resolve().parents[1] / "mplrc/matplotlibrc"
N = 400


def pending(container):
    """Whether the bars of *container* are not created yet."""
    if not isinstance(container, _bar._PendingBarContainer) or container._rs_items is not None:
        return False
    batch = container._rs_bars._pending
    return batch is not None and batch.made == [None]


def scenarios():
    rng = np.random.default_rng(7)
    h = rng.uniform(1, 10, N)
    s = rng.normal(size=N)
    d = rng.normal(size=20000)
    d3 = rng.normal(size=(5000, 3))
    return {
        "basic": lambda ax: ax.bar(np.arange(N), h),
        "barh": lambda ax: ax.barh(np.arange(N), s, height=0.6, color="tab:green",
                                   edgecolor="k", linewidth=0.2),
        "face colors": lambda ax: ax.bar(np.arange(N), h, color=["r", "g", "b"], edgecolor="k"),
        "face colors alpha": lambda ax: ax.bar(np.arange(N), s, color=["C0", "C1"], alpha=0.4),
        "edge only": lambda ax: ax.bar(np.arange(N), h, fill=False, edgecolor="C2"),
        "hatch": lambda ax: ax.bar(np.arange(N), h, hatch="//", edgecolor="k"),
        "log": lambda ax: ax.bar(np.arange(N), h * 100, log=True),
        "zorder dashed": lambda ax: (ax.plot([0, N], [0, 10], lw=3),
                                     ax.bar(np.arange(N), h, zorder=0.5, linestyle="--",
                                            edgecolor="r", linewidth=1.2)),
        "errorbars": lambda ax: ax.bar(np.arange(N), h, yerr=h / 10, capsize=1),
        "labelled legend": lambda ax: (ax.bar(np.arange(N), h, label="bars"), ax.legend()),
        "unlabelled legend": lambda ax: (ax.bar(np.arange(N), h), ax.plot([0, N], [5, 5], label="l"),
                                         ax.legend()),
        "hist": lambda ax: ax.hist(d, bins=300),
        "hist label": lambda ax: (ax.hist(d, bins=300, label="d"), ax.legend()),
        "hist stacked": lambda ax: (ax.hist(d3, bins=100, stacked=True, label=["a", "b", "c"]),
                                    ax.legend()),
        "hist side by side": lambda ax: ax.hist(d3, bins=60),
        "hist styled": lambda ax: ax.hist(d, bins=200, edgecolor="k", linewidth=0.3),
        "hist horizontal": lambda ax: ax.hist(d, bins=200, orientation="horizontal"),
        "two calls": lambda ax: (ax.bar(np.arange(N), h), ax.bar(np.arange(N), -h / 2, color="C3")),
        "removed": lambda ax: ax.bar(np.arange(N), h).remove(),
        "changed bar": lambda ax: ax.bar(np.arange(N), h)[10].set_height(30),
        "bar label": lambda ax: ax.bar_label(ax.bar(np.arange(40), h[:40]), fmt="%.1f"),
    }


def render(module, pyplot, plot, **kwargs):
    module.rc_file(RC)
    fig, ax = pyplot.subplots(figsize=(6, 4), dpi=80, **kwargs)
    plot(ax)
    return fig, ax


def canvas(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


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
    """The file *fmt* of *fig*, without its varying parts (the PS backend
    writes the time, or SOURCE_DATE_EPOCH, as its creation date)."""
    rs.rcParams["svg.hashsalt"] = "lazy bars"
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


class LazyBarTests(unittest.TestCase):
    def test_canvases(self):
        for name, plot in scenarios().items():
            with self.subTest(name):
                fig, ax = render(rs, rplt, plot)
                lazy = canvas(fig)
                limits = (ax.dataLim.get_points().tolist(), ax.viewLim.get_points().tolist())
                rplt.close(fig)
                with LazyEnv("0"):
                    fig, ax = render(rs, rplt, plot)
                    eager = canvas(fig)
                    rplt.close(fig)
                fig, ax = render(mpl, mplt, plot)
                reference = canvas(fig)
                self.assertEqual(limits, (ax.dataLim.get_points().tolist(),
                                          ax.viewLim.get_points().tolist()))
                mplt.close(fig)
                np.testing.assert_array_equal(lazy, eager)
                np.testing.assert_array_equal(lazy, reference)

    def test_not_created(self):
        h = np.arange(1, N + 1, dtype=float)
        fig, axs = render(rs, rplt, lambda ax: None, ncols=2, sharey=True)
        bc = axs[0].bar(np.arange(N), h)
        axs[1].hist(np.random.default_rng(1).normal(size=5000), bins=100)
        hist_bars = axs[1].containers[0]
        axs[1].plot([0, 1], label="line")
        axs[1].legend()
        fig.tight_layout()
        for fmt in ("png", "svg", "pdf"):
            fig.savefig(io.BytesIO(), format=fmt)
        self.assertTrue(pending(bc) and pending(hist_bars))
        self.assertEqual((len(bc), len(axs[0].patches), len(axs[1].patches)), (N, N, 100))
        self.assertTrue(bc and repr(bc) == f"<BarContainer object of {N} artists>")
        self.assertTrue(pending(bc))
        # reading creates the bars, once, the same objects everywhere
        self.assertIs(bc[3], bc.patches[3])
        self.assertFalse(pending(bc))
        self.assertIs(bc[3], axs[0].patches[3])
        self.assertEqual([b.get_height() for b in bc[:5]], list(h[:5]))
        self.assertEqual(bc[-1].sticky_edges.y, [0])
        self.assertEqual(len({id(b) for b in bc}), N)
        rplt.close(fig)

    def test_legend(self):
        # A legend in the best place creates no bar: it reads the bounds of
        # the bars, and its handle copies a stand-in of the first bar.  Its
        # place and handles are those of a legend of bars created at once.
        rng = np.random.default_rng(2)
        h = rng.uniform(1, 9, N)
        d = rng.normal(size=3000)
        keys = ("_edgecolor", "_facecolor", "_original_edgecolor", "_original_facecolor",
                "_fill", "_hatch", "_hatch_color", "_original_hatchcolor", "_linewidth",
                "_unscaled_dash_pattern", "_dash_pattern", "_gapcolor", "_alpha", "_visible",
                "_label", "_sketch", "_path_effects", "_clipon", "_transformSet")
        results = []
        for lazy in ("1", "0"):
            with LazyEnv(lazy):
                fig, axs = render(rs, rplt, lambda ax: None, ncols=2)
                bc = axs[0].bar(np.arange(N), h, color=["C3", "C4"], edgecolor="k", hatch="/",
                                alpha=0.7, yerr=h / 9, label="bars")
                axs[0].barh(np.arange(N) / 40, -h, height=0.02, left=-1, label="left")
                legs = [axs[0].legend()]
                hist_bars = axs[1].hist(d, bins=150, label="hist")[2]
                legs.append(axs[1].legend(handles=[hist_bars], labels=["all bins"]))
                image = canvas(fig)
                if lazy == "1":
                    self.assertTrue(pending(bc))
                    self.assertTrue(all(pending(c) for c in axs[0].containers[1:]))
                    self.assertTrue(pending(hist_bars))
                handles = [[{k: getattr(a, k) for k in keys}
                            | {"sticky": (a.sticky_edges.x, a.sticky_edges.y),
                               "transform": a.get_transform().get_matrix()}
                            for a in leg.legend_handles] for leg in legs]
                results.append((image, [leg.get_window_extent().bounds for leg in legs],
                                handles))
                rplt.close(fig)
        np.testing.assert_array_equal(results[0][0], results[1][0])
        self.assertEqual(results[0][1], results[1][1])
        np.testing.assert_equal(results[0][2], results[1][2])

    def test_tuple(self):
        fig, ax = render(rs, rplt, lambda ax: None)
        bc = ax.bar(np.arange(N), np.ones(N))
        other = ax.bar(np.arange(N), np.ones(N))
        self.assertTrue(pending(bc))
        self.assertIsInstance(bc, tuple)
        self.assertIsInstance(bc, BarContainer)
        items = tuple(bc)
        self.assertEqual(len(items), N)
        self.assertEqual(bc, items)
        self.assertEqual(items, bc)
        self.assertNotEqual(bc, other)
        self.assertEqual(hash(bc), hash(items))
        self.assertEqual(list(reversed(bc)), list(items[::-1]))
        self.assertIn(items[5], bc)
        self.assertEqual(bc.index(items[7]), 7)
        self.assertEqual(bc.count(items[7]), 1)
        self.assertEqual(bc[2:4], items[2:4])
        self.assertEqual(bc + (1,), items + (1,))
        self.assertEqual((1,) + bc, (1,) + items)
        self.assertEqual(bc * 2, items * 2)
        self.assertEqual(sorted(bc, key=id), sorted(items, key=id))
        a, *rest = bc
        self.assertIs(a, items[0])
        self.assertEqual(np.asarray(bc, dtype=object).shape, (N,))
        self.assertEqual(ax.containers.index(other), 1)
        c = copy.copy(bc)
        self.assertIs(type(c), BarContainer)
        self.assertEqual(tuple(c), items)
        rplt.close(fig)

    def test_pickle(self):
        # Rust handles are not picklable: pickling fails as for bars created
        # at once, after creating the bars, and reduces to a BarContainer.
        fig, ax = render(rs, rplt, lambda ax: ax.bar(np.arange(N), np.arange(N) % 5))
        bc = ax.containers[0]
        with LazyEnv("0"):
            eager = ax.bar(np.arange(N), np.arange(N) % 5)
        for c in (bc, eager):
            with self.assertRaisesRegex(TypeError, "cannot pickle"):
                pickle.dumps(c)
        func, args, state = bc.__reduce_ex__(4)
        rebuilt = func(*args)
        rebuilt.__dict__.update(state)
        self.assertIs(type(rebuilt), BarContainer)
        self.assertEqual(tuple(rebuilt), tuple(bc))
        self.assertEqual(type(rebuilt.patches), list)
        self.assertEqual(rebuilt.datavalues.tolist(), list(np.arange(N) % 5))
        rplt.close(fig)

    def test_changes(self):
        def mutate(module, pyplot):
            fig, ax = render(module, pyplot, lambda ax: None)
            bars = ax.bar(np.arange(N), np.ones(N), color=["C0", "C1"])
            other = ax.bar(np.arange(N), -np.ones(N))
            first = canvas(fig)
            bars[3].set_height(4)
            bars[4].set_facecolor("red")
            bars[6].remove()
            other.remove()
            ax.relim()
            ax.autoscale_view()
            return first, canvas(fig), bars

        lazy = mutate(rs, rplt)
        reference = mutate(mpl, mplt)
        np.testing.assert_array_equal(lazy[0], reference[0])
        np.testing.assert_array_equal(lazy[1], reference[1])
        bars = lazy[2]
        self.assertEqual([tuple(b.get_facecolor()) for b in bars[:2]],
                         [tuple(b.get_facecolor()) for b in reference[2][:2]])
        self.assertEqual(len({b._h.ident() for b in bars}), N)
        rplt.close("all")
        mplt.close("all")

    def test_relim_and_sharing(self):
        def run(module, pyplot):
            fig, axs = render(module, pyplot, lambda ax: None, nrows=2, sharex=True)
            axs[0].bar(np.arange(N) - 50, np.linspace(-3, 5, N))
            axs[1].barh(np.arange(10), np.arange(10))
            axs[0].relim(visible_only=True)
            axs[0].autoscale_view()
            out = canvas(fig)
            return out, [ax.viewLim.get_points().tolist() for ax in axs]

        lazy = run(rs, rplt)
        reference = run(mpl, mplt)
        self.assertEqual(lazy[1], reference[1])
        np.testing.assert_array_equal(lazy[0], reference[0])
        rplt.close("all")
        mplt.close("all")

    def test_cleared(self):
        fig, ax = render(rs, rplt, lambda ax: None)
        bc = ax.bar(np.arange(N), np.ones(N))
        ax.clear()
        self.assertEqual(len(ax.patches), 0)
        self.assertEqual(len(bc), N)
        self.assertIsNone(bc[0].axes)
        canvas(fig)
        rplt.close(fig)

    def test_vector_files(self):
        plot = scenarios()["face colors"]
        for fmt in ("svg", "pdf", "eps"):
            with self.subTest(fmt):
                fig, ax = render(rs, rplt, plot)
                lazy = vector(fig, fmt)
                self.assertTrue(pending(ax.containers[0]))
                rplt.close(fig)
                with LazyEnv("0"):
                    fig, ax = render(rs, rplt, plot)
                    eager = vector(fig, fmt)
                    rplt.close(fig)
                self.assertEqual(lazy, eager)

    def test_eager_fallbacks(self):
        fig, ax = render(rs, rplt, lambda ax: None)
        cases = [
            ax.bar(np.arange(N), np.ones(N), edgecolor=["k", "r"]),
            ax.bar(np.arange(N), np.ones(N), animated=True),
            ax.bar(np.arange(N), np.ones(N), clip_on=False),
        ]
        with LazyEnv("0"):
            cases.append(ax.bar(np.arange(N), np.ones(N)))
        self.assertEqual([pending(c) for c in cases], [False] * 4)
        self.assertTrue(pending(ax.bar(np.arange(N), np.ones(N))))
        rplt.close(fig)


if __name__ == "__main__":
    unittest.main()
