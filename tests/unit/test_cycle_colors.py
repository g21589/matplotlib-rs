"""Colours given as entries of the property cycle ("C1") follow the cycle of
the time texts and lines are drawn, as matplotlib 3.11 resolves them as
Text and Line2D draw; the artists keep the colour they were given.

The Rust core resolves the colours as the artists are synced: those with
colours of the cycle, and the tick parameters with such colours, are
synced again when the colours of the cycle change.
"""
from pathlib import Path
import io
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import numpy as np
import matplotlib_rs as mpl
import matplotlib_rs.pyplot as plt
from matplotlib_rs import colors as mcolors

OTHER = ["red", "green", "blue", "orange", "purple", "black"]


def rgba(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="rgba")
    w, h = fig.canvas.get_width_height()
    return np.frombuffer(buf.getvalue(), np.uint8).reshape(h, w, 4)


class Ordered(list):
    """A figure's queue of artists to sync (`artist._sync_dirty`), in a
    known order."""

    def add(self, a):
        if a not in self:
            self.append(a)

    def discard(self, a):
        if a in self:
            self.remove(a)

    def pop(self):
        if not self:
            raise KeyError("pop from an empty set")
        return super().pop(0)


class CycleColorTest(unittest.TestCase):
    def setUp(self):
        cycle = mpl.rcParams["axes.prop_cycle"]
        self.addCleanup(mpl.rcParams.__setitem__, "axes.prop_cycle", cycle)

    def figure(self):
        fig = plt.figure(figsize=(1, 1), dpi=50)
        self.addCleanup(plt.close, fig)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        ax.set(xlim=(0, 1), ylim=(0, 1))
        return fig, ax

    def test_line_drawn_with_the_cycle_of_its_draw(self):
        fig, ax = self.figure()
        ax.plot([0, 1], [0.5, 0.5], color="C1", linewidth=20)
        self.assertEqual(tuple(rgba(fig)[25, 25, :3]), (255, 127, 14))
        mpl.rcParams["axes.prop_cycle"] = plt.cycler(color=OTHER)
        self.assertEqual(tuple(rgba(fig)[25, 25, :3]), (0, 128, 0))
        with plt.rc_context({"axes.prop_cycle": plt.cycler(color=["k", "b"])}):
            self.assertEqual(tuple(rgba(fig)[25, 25, :3]), (0, 0, 255))
        self.assertEqual(tuple(rgba(fig)[25, 25, :3]), (0, 128, 0))
        self.assertEqual(ax.lines[0].get_color(), "C1")

    def test_format_string_colour(self):
        # matplotlib resolves a colour of the cycle in a format string as it
        # parses it: the line keeps that colour.
        fig, ax = self.figure()
        line, = ax.plot([0, 1], [0.5, 0.5], "C1", linewidth=20)
        rgba(fig)
        mpl.rcParams["axes.prop_cycle"] = plt.cycler(color=OTHER)
        self.assertEqual(tuple(rgba(fig)[25, 25, :3]), (255, 127, 14))
        self.assertEqual(line.get_color(), mcolors.to_rgba("#ff7f0e"))

    def test_lines_of_one_plot_call(self):
        # (made as a batch when their colours are not of the cycle)
        fig, ax = self.figure()
        lines = ax.plot(np.array([0.0, 1.0]), np.full((2, 40), 0.5),
                        color="C2", linewidth=20)
        rgba(fig)
        mpl.rcParams["axes.prop_cycle"] = plt.cycler(color=OTHER)
        self.assertEqual(tuple(rgba(fig)[25, 25, :3]), (0, 0, 255))
        self.assertEqual({ln.get_color() for ln in lines}, {"C2"})

    def test_text_read_during_the_sync_of_another_artist(self):
        # (as the sync of an axis with tick parameters of cycle colours reads
        # its texts again: those not synced yet are synced first)
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        label = ax.set_xlabel("x", color="C1")
        fig.canvas.draw()

        class Other:
            def get_figure(self, root=True):
                return fig

            def _rs_sync(self):
                label._rs_refresh()

        mpl.rcParams["axes.prop_cycle"] = plt.cycler(color=OTHER)
        fig._rs_dirty = Ordered([Other(), *fig._rs_dirty])
        fig.canvas.draw()
        self.assertEqual(label.get_color(), "C1")
        self.assertEqual(label._h.get("color"), mcolors.to_rgba("green"))

    def test_texts_and_ticks(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        title = ax.set_title("title", color="C3")
        ax.set_xlabel("x", color="C1")
        ax.tick_params(axis="y", colors="C2")
        fig.canvas.draw()
        mpl.rcParams["axes.prop_cycle"] = plt.cycler(color=OTHER)
        fig.canvas.draw()
        self.assertEqual(title._h.get("color"), mcolors.to_rgba("orange"))
        self.assertEqual(ax.xaxis.label._h.get("color"), mcolors.to_rgba("green"))
        self.assertEqual(ax.xaxis.label.get_color(), "C1")
        tick = ax.yaxis.get_major_ticks()[0]
        self.assertEqual(tick.tick1line._h.get("color"), mcolors.to_rgba("blue"))
        self.assertEqual(tick.label1._h.get("color"), mcolors.to_rgba("blue"))


if __name__ == "__main__":
    unittest.main()
