"""Reading the ticks of an axis neither autoscales nor updates them, as in
matplotlib 3.11.

matplotlib's ``Axis.get_ticks_position``, ``get_major_ticks(n)``,
``get_minor_ticks(n)``, ``get_tick_padding`` and the ``majorTicks`` and
``minorTicks`` lists read the tick objects without applying a pending
autoscale (no ``xlim_changed`` or ``ylim_changed``, the view limits stay
stale) and without moving or labelling the ticks.  The readers of the tick
locations (``get_major_ticks()``, ``get_gridlines``, ``get_ticklabels``, ...)
autoscale, and a draw moves and labels the ticks: the tick objects given out
are the ones it updates, and ``majorTicks`` stays the same list, grown, until
the ticks are reset.  The expected values below are matplotlib 3.11's.
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib_rs.pyplot as plt

MINUS = "\N{MINUS SIGN}"


class TickGettersTest(unittest.TestCase):
    def figure(self):
        """A figure whose view limits wait for an autoscale, and the list of
        the limit changes of its Axes."""
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        ax.plot([0, 10], [0, 1])
        changes = []
        ax.callbacks.connect("xlim_changed", lambda ax: changes.append("x"))
        ax.callbacks.connect("ylim_changed", lambda ax: changes.append("y"))
        return fig, ax, changes

    def test_tick_getters_do_not_autoscale(self):
        getters = {
            "get_ticks_position": lambda ax: (ax.xaxis.get_ticks_position(),
                                              ax.yaxis.get_ticks_position()),
            "get_major_ticks(n)": lambda ax: ax.xaxis.get_major_ticks(3),
            "get_minor_ticks(n)": lambda ax: ax.yaxis.get_minor_ticks(2),
            "majorTicks": lambda ax: ax.xaxis.majorTicks[0].get_loc(),
            "minorTicks": lambda ax: ax.yaxis.minorTicks[0].label1.get_text(),
            "get_tick_padding": lambda ax: ax.xaxis.get_tick_padding(),
            "tick_top": lambda ax: ax.xaxis.tick_top(),
        }
        for name, getter in getters.items():
            with self.subTest(name):
                fig, ax, changes = self.figure()
                getter(ax)
                self.assertEqual(changes, [])
                self.assertEqual(ax._stale_viewlims, {"x": True, "y": True})
                self.assertEqual(ax.get_xlim(), (-0.5, 10.5))
                self.assertEqual(changes, ["x", "y"])

    def test_location_readers_autoscale(self):
        readers = {
            "get_major_ticks()": lambda ax: ax.xaxis.get_major_ticks(),
            "get_gridlines": lambda ax: ax.xaxis.get_gridlines(),
            "get_ticklabels": lambda ax: ax.xaxis.get_ticklabels(),
            "get_ticklocs": lambda ax: ax.yaxis.get_ticklocs(minor=True),
        }
        for name, reader in readers.items():
            with self.subTest(name):
                fig, ax, changes = self.figure()
                reader(ax)
                self.assertEqual(changes, ["x", "y"])
                self.assertEqual(ax._stale_viewlims, {"x": False, "y": False})

    def test_ticks_position(self):
        fig, ax, changes = self.figure()
        self.assertEqual(ax.xaxis.get_ticks_position(), "bottom")
        self.assertEqual(ax.yaxis.get_ticks_position(), "left")
        ax.xaxis.tick_top()
        self.assertEqual(ax.xaxis.get_ticks_position(), "top")
        ax.yaxis.set_ticks_position("both")
        self.assertEqual(ax.yaxis.get_ticks_position(), "default")
        ax.tick_params(axis="x", labelbottom=True)
        self.assertEqual(ax.xaxis.get_ticks_position(), "unknown")
        ax.minorticks_on()
        ax.tick_params(axis="y", which="minor", right=False)
        self.assertEqual(ax.yaxis.get_ticks_position(), "unknown")
        self.assertEqual(changes, [])

    def test_ticks_updated_by_draw(self):
        fig, ax, changes = self.figure()
        ticks = ax.xaxis.get_major_ticks(3)
        self.assertEqual([t.get_loc() for t in ticks], [0, 0, 0])
        self.assertEqual([t.label1.get_text() for t in ticks], ["", "", ""])
        fig.canvas.draw()
        self.assertEqual(changes, ["x", "y"])
        self.assertEqual(ax.xaxis.get_major_ticks(3), ticks)
        self.assertEqual([t.get_loc() for t in ticks], [-2, 0, 2])
        self.assertEqual([t.label1.get_position()[0] for t in ticks], [-2, 0, 2])
        self.assertEqual([t.label1.get_text() for t in ticks], [MINUS + "2", "0", "2"])
        ax.set_xlim(0, 100)
        fig.canvas.draw()
        self.assertEqual([t.get_loc() for t in ticks], [0, 20, 40])
        self.assertEqual([t.label1.get_text() for t in ticks], ["0", "20", "40"])
        self.assertEqual([t.gridline.get_xdata()[0] for t in ticks], [0, 20, 40])
        # (a tick moved by hand goes back where the draw puts it)
        ticks[1].update_position(25)
        self.assertEqual(ticks[1].get_loc(), 25)
        self.assertEqual(ticks[1].label1.get_position()[0], 25)
        self.assertEqual(ticks[1].tick1line.get_xdata()[0], 25)
        fig.canvas.draw()
        self.assertEqual(ticks[1].get_loc(), 20)
        self.assertEqual(ticks[1].label1.get_position()[0], 20)
        self.assertEqual(ticks[1].tick1line.get_xdata()[0], 20)

    def test_held_tick_labels(self):
        fig, ax, changes = self.figure()
        ticks = ax.yaxis.get_minor_ticks(2)
        ax.minorticks_on()
        fig.canvas.draw()
        locs = list(ax.yaxis.get_minorticklocs()[:2])
        self.assertEqual([round(v, 6) for v in locs], [-0.05, 0.05])
        self.assertEqual([t.get_loc() for t in ticks], locs)
        self.assertEqual([t.label1.get_position()[1] for t in ticks], locs)
        self.assertEqual([t.label1.get_text() for t in ticks], ["", ""])
        ax.yaxis.set_minor_formatter("{x:.2f}")
        self.assertEqual([t.label1.get_text() for t in ticks], ["", ""])
        fig.canvas.draw()
        self.assertEqual([t.label1.get_text() for t in ticks], [MINUS + "0.05", "0.05"])

    def test_set_ticks_with_labels(self):
        fig, ax, changes = self.figure()
        ax.set_xticks([1, 2, 3], ["a", "b", "c"])
        ticks = ax.xaxis.get_major_ticks(3)
        self.assertEqual([t.get_loc() for t in ticks], [1, 2, 3])
        self.assertEqual([t.label1.get_text() for t in ticks], ["a", "b", "c"])
        self.assertEqual([t.label1.get_position()[0] for t in ticks], [1, 2, 3])

    def test_major_ticks_list(self):
        fig, ax, changes = self.figure()
        ticks = ax.xaxis.majorTicks
        self.assertIs(ax.xaxis.majorTicks, ticks)
        self.assertEqual(len(ticks), 1)
        ax.xaxis.get_major_ticks(5)
        self.assertEqual(len(ticks), 5)
        self.assertEqual(changes, [])
        fig.canvas.draw()
        self.assertEqual([t.get_loc() for t in ticks], [-2, 0, 2, 4, 6, 8, 10, 12])
        self.assertIs(ax.xaxis.majorTicks, ticks)
        ax.xaxis.reset_ticks()
        self.assertIsNot(ax.xaxis.majorTicks, ticks)
        self.assertEqual(len(ax.xaxis.majorTicks), 1)
        # (the ticks no longer in the axis keep their locations and labels)
        self.assertEqual(ticks[1].get_loc(), 0)
        self.assertEqual(ticks[1].label1.get_text(), "0")
        fig.canvas.draw()
        self.assertEqual(ticks[2].get_loc(), 2)
        self.assertEqual(ax.xaxis.majorTicks[2].get_loc(), 2)
        self.assertIsNot(ax.xaxis.majorTicks[2], ticks[2])

    def test_scale_change_keeps_ticks(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        ax.plot([1, 10, 100], [1, 50, 1000])
        fig.canvas.draw()
        ticks = ax.yaxis.get_major_ticks()
        major_ticks = ax.yaxis.majorTicks
        ax.set_yscale("log")
        self.assertIs(ax.yaxis.majorTicks, major_ticks)
        self.assertIs(ax.yaxis.majorTicks[0], ticks[0])
        fig.canvas.draw()
        locs = list(ax.yaxis.get_majorticklocs()[:4])
        self.assertEqual([round(v, 6) for v in locs], [0.1, 1, 10, 100])
        self.assertEqual([t.get_loc() for t in ticks[:4]], locs)
        self.assertEqual(ticks[1].label1.get_text(), r"$\mathdefault{10^{0}}$")
        self.assertEqual(ticks[1].label1.get_position()[1], 1)

    def test_tick_location_types(self):
        # (the locations as the locators give them: ints for categories, the
        # dtype of the array of a FixedLocator)
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        ax.plot(["a", "b", "c"], [1, 2, 3])
        ax.set_yticks([1, 2, 3])
        renderer = fig.canvas.get_renderer()
        ax.xaxis.get_tightbbox(renderer)
        ax.yaxis.get_tightbbox(renderer)
        self.assertEqual([t.get_loc() for t in ax.xaxis.get_major_ticks()], [0, 1, 2])
        self.assertEqual({type(t.get_loc()) for t in ax.xaxis.get_major_ticks()}, {int})
        self.assertEqual({type(t.get_loc()) for t in ax.yaxis.get_major_ticks()},
                         {type(ax.yaxis.get_majorticklocs()[0])})

    def test_tick_padding(self):
        fig, ax, changes = self.figure()
        self.assertEqual(ax.xaxis.get_tick_padding(), 3.5)
        ax.tick_params(axis="x", which="minor", length=10, direction="inout")
        self.assertEqual(ax.xaxis.get_tick_padding(), 5)
        self.assertEqual(changes, [])


if __name__ == "__main__":
    unittest.main()
