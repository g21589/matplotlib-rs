"""Projections drawn by Python get matplotlib's own axis classes, also when
they make their axes from ``matplotlib.axis`` classes or subclasses of them.

The Rust core draws the axes of rectilinear Axes, whose ``matplotlib.axis``
objects are views of its own.  Other projections are drawn by Python, with
matplotlib's own axis code: a projection's ``XAxis(self)`` is one of those,
and a subclass of ``XAxis`` or ``XTick`` (e.g. the gallery's skewt) gets a
twin class, whose instances are instances of the subclass on matplotlib's
own classes (``super()``, ``dir()``, ``properties()``, copies work).
"""
from pathlib import Path
import copy
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib_rs.pyplot as plt
from matplotlib_rs import _axis_py
from matplotlib_rs import axis as maxis
from matplotlib_rs.axes import Axes
from matplotlib_rs.projections import register_projection


class MarkedTick(maxis.XTick):
    drawn = 0

    def draw(self, renderer):
        MarkedTick.drawn += 1
        super().draw(renderer)


class MarkedXAxis(maxis.XAxis):
    def _get_tick(self, major):
        return MarkedTick(self.axes, None, major=major)


class MarkedAxes(Axes):
    name = "marked_axis_test"

    def _init_axis(self):
        self.xaxis = MarkedXAxis(self)
        self.spines.top.register_axis(self.xaxis)
        self.spines.bottom.register_axis(self.xaxis)
        self.yaxis = maxis.YAxis(self)
        self.spines.left.register_axis(self.yaxis)
        self.spines.right.register_axis(self.yaxis)


register_projection(MarkedAxes)


class ProjectionAxisTest(unittest.TestCase):
    def make(self):
        fig = plt.figure()
        self.addCleanup(plt.close, fig)
        return fig, fig.add_subplot(projection="marked_axis_test")

    def test_classes(self):
        fig, ax = self.make()
        self.assertIsInstance(ax.xaxis, MarkedXAxis)
        self.assertIsInstance(ax.xaxis, _axis_py.XAxis)
        self.assertEqual(type(ax.xaxis).__name__, "MarkedXAxis")
        self.assertIs(type(ax.yaxis), _axis_py.YAxis)
        tick = ax.xaxis.get_major_ticks()[0]
        self.assertIsInstance(tick, MarkedTick)
        self.assertIsInstance(tick, _axis_py.XTick)
        # rectilinear Axes keep the Rust-backed ones
        _, rect = plt.subplots()
        self.addCleanup(plt.close, rect.figure)
        self.assertIsInstance(rect.xaxis, maxis.XAxis)

    def test_drawn_with_subclass_methods(self):
        fig, ax = self.make()
        MarkedTick.drawn = 0
        fig.canvas.draw()
        self.assertGreater(MarkedTick.drawn, 0)

    def test_introspection(self):
        fig, ax = self.make()
        props = ax.xaxis.properties()
        self.assertIn("pickradius", props)
        self.assertTrue(set(dir(ax.xaxis)) >= {"get_pickradius", "_get_tick"})
        for name in dir(type(ax.xaxis)):
            getattr(type(ax.xaxis), name)

    def test_copy(self):
        fig, ax = self.make()
        fig.canvas.draw()
        axis = copy.copy(ax.xaxis)
        self.assertIs(type(axis), type(ax.xaxis))
        self.assertIsInstance(axis, MarkedXAxis)
        self.assertEqual(axis.get_major_locator(), ax.xaxis.get_major_locator())

    def test_tick_with_matplotlib_arguments(self):
        # a tick made as matplotlib makes them is one of matplotlib's own
        _, ax = plt.subplots()
        self.addCleanup(plt.close, ax.figure)
        tick = maxis.XTick(ax, 0.5, major=False)
        self.assertIsInstance(tick, _axis_py.XTick)
        self.assertEqual(tick.get_loc(), 0.5)
        self.assertFalse(tick._major)


if __name__ == "__main__":
    unittest.main()
