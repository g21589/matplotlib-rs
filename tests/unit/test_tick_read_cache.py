"""Reads of the ticks that skip the Rust model while it is unchanged give
what reading it again gives.

The views of the ticks (``majorTicks``, ``get_major_ticks(n)``, the tick and
grid lines of a tick, ``Tick.get_loc()``, its size, pad and direction) are
not read from the Rust model again while no change has been made to it
(``_mplrs.model_gen``), nor to what the reading follows (the locators and the
tick parameters), and no artist waits to be pushed to it; a view of a tick
without a location is read again only once the state of its Rust object or
the location of the tick has changed.  After each step of a sequence of
changes, what the ticks read must be what they read when every cache is
bypassed and every view is read again, and a read with nothing changed must
use the caches.
"""
import contextlib
import datetime
import itertools
import math
from pathlib import Path
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import numpy as np

import matplotlib_rs as mpl
import matplotlib_rs.pyplot as plt
from matplotlib_rs import artist as martist
from matplotlib_rs import axis as maxis
from matplotlib_rs import lines as mlines
from matplotlib_rs import ticker as mticker
from matplotlib_rs import cycler

LINE_GETTERS = ("get_xdata", "get_ydata", "get_visible", "get_color", "get_markeredgecolor",
                "get_markerfacecolor", "get_markersize", "get_markeredgewidth", "get_marker",
                "get_linestyle", "get_linewidth", "get_alpha", "get_zorder", "get_clip_on",
                "get_label", "get_drawstyle", "get_antialiased", "get_snap", "get_gid",
                "get_url", "get_animated", "get_sketch_params", "get_fillstyle",
                "get_solid_capstyle", "get_dash_capstyle", "get_dash_joinstyle")
TEXT_GETTERS = ("get_text", "get_position", "get_visible", "get_color", "get_fontsize",
                "get_rotation", "get_horizontalalignment", "get_verticalalignment",
                "get_alpha", "get_zorder", "get_fontfamily", "get_fontweight")
TICK_GETTERS = ("get_loc", "get_pad", "get_tickdir", "get_tick_padding", "get_visible")


def value(v):
    """A form of *v* to compare that keeps its type."""
    if isinstance(v, np.ndarray):
        return ("ndarray", v.dtype.str, [value(x) for x in v.tolist()])
    if isinstance(v, (list, tuple)):
        return (type(v).__name__, [value(x) for x in v])
    if isinstance(v, np.generic):
        return (type(v).__name__, value(v.item())[1])
    if isinstance(v, float) and math.isnan(v):
        return ("float", "nan")
    if v is None or isinstance(v, (bool, int, float, str)):
        return (type(v).__name__, v)
    return (type(v).__name__, repr(v))


def tick_state(state, key, tick, labels=True):
    for getter in TICK_GETTERS:
        state[key, getter] = value(getattr(tick, getter)())
    for attr in ("_size", "_width", "_base_pad", "_tickdir"):
        state[key, attr] = value(getattr(tick, attr))
    for part in ("tick1line", "tick2line", "gridline"):
        line = getattr(tick, part)
        state[key, part] = id(line)
        for getter in LINE_GETTERS:
            state[key, part, getter] = value(getattr(line, getter)())
    for part in ("label1", "label2") if labels else ():
        text = getattr(tick, part)
        state[key, part] = id(text)
        for getter in TEXT_GETTERS:
            state[key, part, getter] = value(getattr(text, getter)())


def axis_state(axis, held=()):
    """What the ticks of *axis* read, through the public API (none of it
    autoscales or updates the ticks); first the ticks *held*, given out
    before (as reading the lists of the ticks may read the views again; but
    for their labels, which reading the lists reads again)."""
    state = {}
    for i, tick in enumerate(held):
        tick_state(state, ("held", i), tick, labels=False)
    # (first those that may grow the tick lists)
    for name, read in (("get_major_ticks(3)", lambda: axis.get_major_ticks(3)),
                       ("get_minor_ticks(2)", lambda: axis.get_minor_ticks(2)),
                       ("majorTicks", lambda: axis.majorTicks),
                       ("minorTicks", lambda: axis.minorTicks)):
        state[name] = [id(t) for t in read()]
    state["get_ticks_position"] = axis.get_ticks_position()
    state["get_tick_padding"] = value(axis.get_tick_padding())
    for which, ticks in (("major", axis.majorTicks), ("minor", axis.minorTicks)):
        for i, tick in enumerate(ticks):
            tick_state(state, (which, i), tick)
    return state


def axes_of(figures):
    return [((i, j, axis.axis_name), axis)
            for i, fig in enumerate(figures)
            for j, ax in enumerate(fig.get_axes())
            for axis in (ax.xaxis, ax.yaxis)]


def figure_state(figures, held=None):
    held = held or {}
    return {key: axis_state(axis, held.get(key, ())) for key, axis in axes_of(figures)}


def warm(figures):
    """Fill the caches of the reads of the ticks (the views made by a first
    read are queued to be pushed to the model, so read twice); return the
    ticks given out, by axis."""
    figure_state(figures)
    figure_state(figures)
    return {key: [*axis.majorTicks, *axis.minorTicks] for key, axis in axes_of(figures)}


@contextlib.contextmanager
def uncached(figures, held):
    """Within it, the reads of the ticks read the Rust model again: their
    caches are dropped, the count of changes is a new one each time, and the
    views are read again whether or not the Rust objects have changed."""
    ticks = [t for ticks in held.values() for t in ticks]
    for _, axis in axes_of(figures):
        axis.__dict__.pop("_rs_made_ticks", None)
        ticks += axis.__dict__.get("_tick_cache", {}).values()
    for tick in ticks:
        for attr in ("_rs_line_read", "_rs_loc_read", "_rs_attrs_read"):
            tick.__dict__.pop(attr, None)
    fresh = itertools.count(-1, -1)
    with mock.patch.object(maxis, "_model_gen", lambda: next(fresh)), \
            mock.patch.object(martist._RsOwned, "_rs_read_key", lambda view, h: object()):
        yield


class Scene:
    """The figures that the steps change."""

    def __init__(self):
        self.fig, self.ax = plt.subplots()
        self.ax.plot([0, 10], [0, 1])
        self.figures = [self.fig]

    def draw(self):
        for fig in self.figures:
            fig.canvas.draw()


def swap_ticker(s):
    """Give the x axis another Ticker, as sharing an axis does (no call to
    the Rust model)."""
    ticker = maxis.Ticker()
    ticker.locator = mticker.FixedLocator([2, 4, 6])
    ticker.formatter = s.ax.xaxis.major.formatter
    s.ax.xaxis.major = ticker


def shared(s):
    fig, (a, b) = plt.subplots(2, sharex=True)
    a.plot([0, 5], [0, 1])
    b.plot([1, 3], [2, 4])
    s.figures.append(fig)
    s.shared = (a, b)


def subfigures(s):
    fig = plt.figure()
    left, right = fig.subfigures(1, 2)
    left.subplots().plot([0, 1], [0, 2])
    right.subplots().bar(["a", "b"], [3, 1])
    s.figures.append(fig)


STEPS = [
    ("nothing", lambda s: None),
    # (before the ticks have locations: the colours take the form given,
    # those of the Rust ticks staying the same)
    ("tick_params same colours", lambda s: s.ax.tick_params(axis="x", colors=(0.0, 0.0, 0.0, 1.0))),
    ("draw", Scene.draw),
    ("set_xlim", lambda s: s.ax.set_xlim(2, 7)),
    ("draw", Scene.draw),
    ("tick_params", lambda s: s.ax.tick_params(axis="x", colors="red", length=8,
                                               direction="in", pad=7, width=2)),
    ("tick_params labels", lambda s: s.ax.tick_params(axis="y", labelsize=14, labelrotation=30)),
    ("grid", lambda s: s.ax.grid(True, color="0.5", linestyle="--")),
    ("draw", Scene.draw),
    ("set_ticks_position", lambda s: (s.ax.xaxis.set_ticks_position("top"),
                                      s.ax.yaxis.set_ticks_position("both"))),
    ("tick_bottom", lambda s: s.ax.xaxis.tick_bottom()),
    ("set_xticks ints", lambda s: s.ax.set_xticks([1, 2, 3])),
    ("draw", Scene.draw),
    ("set_xticks labels", lambda s: s.ax.set_xticks([1.5, 2.5], labels=["a", "b"])),
    ("draw", Scene.draw),
    ("Ticker.locator", lambda s: setattr(s.ax.xaxis.major, "locator",
                                         mticker.FixedLocator([3, 4, 5]))),
    ("draw", Scene.draw),
    ("Axis.major", swap_ticker),
    ("draw", Scene.draw),
    ("set_major_locator", lambda s: s.ax.yaxis.set_major_locator(mticker.MaxNLocator(3))),
    ("set_major_formatter", lambda s: s.ax.yaxis.set_major_formatter("{x:.2f}")),
    ("draw", Scene.draw),
    ("tick line set", lambda s: (s.ax.xaxis.majorTicks[0].tick1line.set_color("g"),
                                 s.ax.xaxis.majorTicks[-1].tick1line.set_markersize(12))),
    ("gridline set", lambda s: s.ax.yaxis.majorTicks[0].gridline.set_linestyle(":")),
    # (the x axis is read first: its views are read before any list of ticks)
    ("x gridline set", lambda s: s.ax.xaxis.majorTicks[1].gridline.set_linestyle("-.")),
    ("tick line set_visible", lambda s: s.ax.yaxis.majorTicks[-1].tick2line.set_visible(False)),
    ("tick line set_xdata", lambda s: s.ax.xaxis.majorTicks[0].tick1line.set_xdata([2.75])),
    ("label set", lambda s: s.ax.xaxis.majorTicks[0].label1.set_text("x")),
    ("draw", Scene.draw),
    ("Tick.label1", lambda s: setattr(s.ax.xaxis.majorTicks[1], "label1",
                                      s.ax.xaxis.majorTicks[2].label1)),
    ("Tick.tick1line", lambda s: setattr(s.ax.yaxis.majorTicks[1], "tick1line",
                                         s.ax.yaxis.majorTicks[2].tick1line)),
    ("get_major_ticks(5)", lambda s: s.ax.xaxis.get_major_ticks(5)),
    ("update_position", lambda s: s.ax.xaxis.majorTicks[0].update_position(3.25)),
    ("set_pad", lambda s: s.ax.yaxis.majorTicks[0].set_pad(11)),
    ("minorticks_on", lambda s: s.ax.minorticks_on()),
    ("minor tick_params", lambda s: s.ax.tick_params(which="minor", length=5, color="b")),
    ("draw", Scene.draw),
    ("rcParams", lambda s: mpl.rcParams.update({"xtick.color": "purple",
                                                "ytick.major.size": 9})),
    ("reset_ticks", lambda s: s.ax.xaxis.reset_ticks()),
    ("draw", Scene.draw),
    ("tick_params reset", lambda s: s.ax.tick_params(reset=True, axis="both", length=2)),
    ("draw", Scene.draw),
    ("cycle colours", lambda s: s.ax.tick_params(colors="C1", grid_color="C2")),
    ("draw", Scene.draw),
    ("axes.prop_cycle", lambda s: mpl.rcParams.update(
        {"axes.prop_cycle": cycler(color=["r", "g", "b"])})),
    ("draw", Scene.draw),
    ("set_xscale log", lambda s: (s.ax.set_xscale("log"), s.ax.set_xlim(1, 1000))),
    ("draw", Scene.draw),
    ("cla", lambda s: (s.ax.cla(), s.ax.plot([0, 3], [1, 2]))),
    ("draw", Scene.draw),
    ("twinx", lambda s: s.ax.twinx().plot([0, 1], [5, 6])),
    ("draw", Scene.draw),
    ("twin set_ylim", lambda s: s.fig.get_axes()[1].set_ylim(4, 8)),
    ("draw", Scene.draw),
    ("set_axis_off", lambda s: s.ax.set_axis_off()),
    ("set_axis_on", lambda s: s.ax.set_axis_on()),
    ("xaxis set_visible", lambda s: s.ax.xaxis.set_visible(False)),
    ("draw", Scene.draw),
    ("dates", lambda s: (s.ax.cla(), s.ax.plot([datetime.date(2020, 1, 1),
                                               datetime.date(2020, 3, 1)], [0, 1]))),
    ("draw", Scene.draw),
    ("categories", lambda s: (s.ax.cla(), s.ax.plot(["a", "b", "c"], [1, 2, 3]))),
    ("draw", Scene.draw),
    ("shared axes", shared),
    ("draw", Scene.draw),
    ("shared set_xlim", lambda s: s.shared[1].set_xlim(0.5, 2.5)),
    ("draw", Scene.draw),
    ("subfigures", subfigures),
    ("draw", Scene.draw),
    ("another figure's ticks", lambda s: s.figures[1].get_axes()[0].tick_params(length=12)),
    ("draw", Scene.draw),
]


class TickReadCacheTest(unittest.TestCase):
    def setUp(self):
        context = mpl.rc_context()
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.addCleanup(plt.close, "all")

    def test_cached_reads_are_what_reading_again_gives(self):
        # (first the ticks given out before, then, as reading the views of
        # ticks again queues them, first the lists of the ticks)
        for held_first in (True, False):
            with mpl.rc_context():
                scene = Scene()
                for i, (name, step) in enumerate(STEPS):
                    held = warm(scene.figures)
                    step(scene)
                    first = held if held_first else None
                    cached = figure_state(scene.figures, first)
                    with uncached(scene.figures, held):
                        read = figure_state(scene.figures, first)
                    with self.subTest(f"{i}: {name}", held_first=held_first):
                        diff = {k: (cached.get(k), read.get(k)) for k in {*cached, *read}
                                if cached.get(k) != read.get(k)}
                        self.assertEqual(diff, {})
            plt.close("all")

    def test_unchanged_reads_use_the_caches(self):
        scene = Scene()
        scene.draw()
        warm(scene.figures)
        # (lists not read before give out new handles of the lines of the
        # ticks: the views keep theirs)
        scene.ax.xaxis.get_major_ticks(5)
        scene.ax.yaxis.get_minor_ticks(1)
        held = warm(scene.figures)
        refreshes = []
        real_refresh = mlines._RsLine2D._rs_refresh

        def refresh(view):
            refreshes.append(view)
            return real_refresh(view)

        ax = scene.ax
        tick = ax.xaxis.majorTicks[1]
        loc_read, attrs_read = tick._rs_loc_read, tick._rs_attrs_read
        made = dict(ax.xaxis._rs_made_ticks)
        with mock.patch.object(mlines._RsLine2D, "_rs_refresh", refresh), \
                mock.patch.object(type(ax.xaxis), "_rs_sync_tick_views",
                                  return_value=False) as sync:
            before = maxis._model_gen()
            state = figure_state(scene.figures, held)
            self.assertEqual(maxis._model_gen(), before)
        self.assertEqual(refreshes, [])
        sync.assert_not_called()
        self.assertIs(tick._rs_loc_read, loc_read)
        self.assertIs(tick._rs_attrs_read, attrs_read)
        self.assertEqual(ax.xaxis._rs_made_ticks, made)
        with uncached(scene.figures, held):
            self.assertEqual(figure_state(scene.figures, held), state)

    def test_views_of_ticks_without_locations_are_read_once_they_have_them(self):
        scene = Scene()
        ax = scene.ax
        ticks = ax.xaxis.get_major_ticks(3)  # (no locations yet)
        warm(scene.figures)
        reads = []
        real_read = mlines._RsLine2D._rs_read

        def read(view, g):
            reads.append(view)
            return real_read(view, g)

        with mock.patch.object(mlines._RsLine2D, "_rs_read", read):
            # (another change of the model: the views of the ticks stay)
            ax.lines[0].set_linewidth(3)
            unpositioned = [value(t.tick1line.get_xdata()) for t in ticks]
            self.assertEqual(reads, [])
            # (the draw gives the ticks locations, -2, 0 and 2: that of the
            # second is the data its lines have already)
            scene.draw()
            positioned = [value(t.tick1line.get_xdata()) for t in ticks]
        self.assertEqual({id(v) for v in reads}, {id(t.tick1line) for t in ticks})
        self.assertEqual(unpositioned, [value([0])] * 3)
        self.assertEqual(positioned, [value((np.float64(v),)) for v in (-2, 0, 2)])
        with uncached(scene.figures, {}):
            self.assertEqual([value(t.tick1line.get_xdata()) for t in ticks], positioned)

    def test_changes_made_by_other_threads_are_read(self):
        # (the count of changes is the same for all threads)
        scene = Scene()
        scene.draw()
        held = warm(scene.figures)
        loc = held[0, 0, "x"][1].get_loc()

        def work():
            scene.ax.set_xlim(3, 4)
            scene.ax.tick_params(length=6)
            scene.draw()

        worker = threading.Thread(target=work)
        worker.start()
        worker.join()
        cached = figure_state(scene.figures, held)
        self.assertNotEqual(held[0, 0, "x"][1].get_loc(), loc)
        with uncached(scene.figures, held):
            self.assertEqual(figure_state(scene.figures, held), cached)


if __name__ == "__main__":
    unittest.main()
