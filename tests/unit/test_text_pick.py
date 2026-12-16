"""Texts that the Rust core draws behave as matplotlib's own after a draw.

matplotlib's ``Text.draw`` keeps its renderer, which ``Text.contains`` (and so
picking) and ``get_window_extent`` use, and the draw of an Axes moves its
titles, axis labels and offset texts.  The expected values below are
matplotlib 3.11's.
"""
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib_rs.pyplot as plt
from matplotlib_rs.backend_bases import MouseEvent
from matplotlib_rs.backends.backend_agg import RendererAgg
from matplotlib_rs.text import Text


def center(bbox):
    return (bbox.x0 + bbox.x1) / 2, (bbox.y0 + bbox.y1) / 2


def drawn_extents(axis, renderer):
    """The extents of the tick labels of *axis* that its draw draws (those
    of the ticks in the view)."""
    lo, hi = sorted(axis.get_view_interval())
    i = 0 if axis.axis_name == "x" else 1
    return [t.get_window_extent(renderer) for t in axis.get_ticklabels()
            if lo <= t.get_position()[i] <= hi]


class TextRendererTest(unittest.TestCase):
    def setUp(self):
        self.fig, self.ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
        self.addCleanup(plt.close, self.fig)

    def picked(self, x, y):
        got = []
        cid = self.fig.canvas.mpl_connect("pick_event", lambda e: got.append(e.artist))
        try:
            MouseEvent("button_press_event", self.fig.canvas, x, y, 1)._process()
        finally:
            self.fig.canvas.mpl_disconnect(cid)
        return got

    def test_draw_keeps_the_renderer(self):
        fig, ax = self.fig, self.ax
        texts = {
            "text": ax.text(0.5, 0.5, "text"),
            "title": ax.set_title("title"),
            "empty left title": ax._left_title,
            "xlabel": ax.set_xlabel("x"),
            "ylabel": ax.set_ylabel("y"),
            "figure text": fig.text(0.1, 0.1, "figure text"),
            "suptitle": fig.suptitle("suptitle"),
            # (Text.draw keeps the renderer before it returns early)
            "invisible": ax.text(0.2, 0.2, "invisible", visible=False),
            "empty": ax.text(0.3, 0.3, ""),
        }
        for name, t in texts.items():
            self.assertIsNone(t._renderer, name)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for name, t in texts.items():
            self.assertIs(t._renderer, renderer, name)
        for t in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.get_offset_text()]:
            self.assertIs(t._renderer, renderer)

    def test_contains_and_pick(self):
        fig, ax = self.fig, self.ax
        ax.plot([0, 1e6], [0, 2e7])
        text = ax.text(0.2, 0.5, "text", transform=ax.transAxes, picker=True)
        early = ax.get_yticklabels()[2]  # (taken before the first draw)
        # Without a renderer (before the first draw), contains is False.
        x, y = ax.transAxes.transform((0.2, 0.5)) + 3
        event = MouseEvent("motion_notify_event", fig.canvas, x, y)
        self.assertFalse(text.contains(event)[0])
        fig.canvas.draw()
        self.assertTrue(text.contains(event)[0])
        texts = [text, ax.set_title("title"), ax.set_xlabel("x label"),
                 ax.set_ylabel("y label"), fig.text(0.02, 0.02, "figure text"),
                 fig.suptitle("suptitle")]
        fig.canvas.draw()
        self.assertIs(early, ax.get_yticklabels()[2])
        texts += [ax.get_xticklabels()[1], early,
                  ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()]
        for t in texts:
            t.set_picker(True)
            x, y = center(t.get_window_extent())
            self.assertTrue(
                t.contains(MouseEvent("motion_notify_event", fig.canvas, x, y))[0], t.get_text())
            self.assertIn(t, self.picked(x, y), t.get_text())
        x, y = center(text.get_window_extent())
        self.assertFalse(text.contains(MouseEvent("motion_notify_event", fig.canvas, x, y + 100))[0])
        # A draw that moves the ticks also moves (and changes) their labels.
        label = ax.get_xticklabels()[1]
        ax.set_xlim(0, 10)
        fig.canvas.draw()
        x, y = center(label.get_window_extent())
        self.assertTrue(label.contains(MouseEvent("motion_notify_event", fig.canvas, x, y))[0])
        self.assertIn(label, self.picked(x, y))
        self.assertIs(label, ax.get_xticklabels()[1])

    def test_annotation_and_legend_text(self):
        fig, ax = self.fig, self.ax
        ann = ax.annotate("note", (0.5, 0.5), xytext=(0.1, 0.8), textcoords="axes fraction",
                          arrowprops=dict(arrowstyle="->"))
        ax.plot([0, 1], label="line")
        legend_text = ax.legend(loc="lower right").get_texts()[0]
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        self.assertIs(ann._renderer, renderer)
        self.assertIs(legend_text._renderer, renderer)
        # (the renderer is still valid after the draw)
        width = ann.get_window_extent().width
        ann.set_text("a much longer note")
        self.assertGreater(ann.get_window_extent().width, width)
        for t in (ann, legend_text):
            t.set_picker(True)
            x, y = center(Text.get_window_extent(t))
            self.assertIn(t, self.picked(x, y))

    def test_window_extent_keeps_the_renderer(self):
        # (as Text.get_window_extent, for a text that is not empty)
        fig, ax = self.fig, self.ax
        xlabel = ax.set_xlabel("x")
        ylabel = ax.set_ylabel("y")
        xlabel.get_window_extent()
        ax.yaxis.get_offset_text().get_window_extent()
        self.assertIs(xlabel._renderer, fig.canvas.get_renderer())
        self.assertIsNone(ax.yaxis.get_offset_text()._renderer)
        renderer = RendererAgg(640, 480, 100)
        ylabel.get_window_extent(renderer)
        self.assertIs(ylabel._renderer, renderer)

    def test_texts_not_drawn(self):
        fig, ax = self.fig, self.ax
        animated = ax.text(0.5, 0.5, "animated", animated=True)
        figure_animated = fig.text(0.5, 0.5, "figure animated", animated=True)
        hidden_ax = fig.add_axes((0.1, 0.1, 0.2, 0.2))
        hidden = hidden_ax.set_title("in a hidden axes")
        hidden_ax.set_visible(False)
        fig.canvas.draw()
        self.assertIsNone(animated._renderer)
        self.assertIsNone(figure_animated._renderer)
        self.assertIsNone(hidden._renderer)
        # Saving draws the animated artists of an Axes (never those of the
        # figure).
        fig.savefig(io.BytesIO(), format="png")
        self.assertIs(animated._renderer, fig.canvas.get_renderer())
        self.assertIsNone(figure_animated._renderer)

    def test_other_draws(self):
        fig, ax = self.fig, self.ax
        t = ax.text(0.5, 0.5, "text")
        fig.draw_without_rendering()
        self.assertIs(t._renderer, fig.canvas.get_renderer())
        fig.savefig(io.BytesIO(), format="svg")
        self.assertEqual(type(t._renderer).__name__, "MixedModeRenderer")
        fig.savefig(io.BytesIO(), format="png", dpi=50)
        self.assertIsNot(t._renderer, fig.canvas.get_renderer())
        fig.canvas.draw()
        self.assertIs(t._renderer, fig.canvas.get_renderer())
        t._renderer = None
        self.assertIsNone(t._renderer)
        fig.canvas.draw()
        self.assertIs(t._renderer, fig.canvas.get_renderer())

    def test_texts_that_leave_keep_their_renderer(self):
        fig, ax = self.fig, self.ax
        removed = ax.text(0.5, 0.5, "removed")
        child = ax.text(0.2, 0.2, "child")
        title = ax.set_title("title")
        xlabel = ax.set_xlabel("x")
        figure_text = fig.text(0.1, 0.1, "figure text")
        removed_figure_text = fig.text(0.1, 0.2, "removed figure text")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ticklabel = ax.get_xticklabels()[0]
        removed.remove()
        removed_figure_text.remove()
        ax.cla()
        # The axis label is reset (by its _reset_visual_defaults); the new
        # title and ticks are new texts.
        self.assertIsNone(xlabel._renderer)
        self.assertIsNone(ax.title._renderer)
        self.assertIsNone(ax.get_xticklabels()[0]._renderer)
        fig.canvas.draw()
        for t in (removed, removed_figure_text, child, title, ticklabel):
            self.assertIs(t._renderer, renderer, t.get_text())
        self.assertIs(xlabel._renderer, renderer)
        fig.clear()
        fig.canvas.draw()
        self.assertIs(figure_text._renderer, renderer)


class DrawPositionsTest(unittest.TestCase):
    """The positions that the draw of an Axes gives to its texts."""

    def setUp(self):
        self.fig, self.ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
        self.addCleanup(plt.close, self.fig)

    def test_labels_and_offset_texts(self):
        fig, ax = self.fig, self.ax
        ax.plot([0, 1e6], [0, 2e7])
        xlabel = ax.set_xlabel("x label")
        ylabel = ax.set_ylabel("y label")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labelpad = 4 * fig.dpi / 72
        offsetpad = 3 * fig.dpi / 72
        xticks = drawn_extents(ax.xaxis, renderer)
        yticks = drawn_extents(ax.yaxis, renderer)
        self.assertAlmostEqual(xlabel.get_position()[1], min(b.y0 for b in xticks) - labelpad)
        self.assertAlmostEqual(ylabel.get_position()[0], min(b.x0 for b in yticks) - labelpad)
        xoffset = ax.xaxis.get_offset_text()
        yoffset = ax.yaxis.get_offset_text()
        self.assertEqual(xoffset.get_text(), "1e6")
        self.assertEqual(yoffset.get_text(), "1e7")
        self.assertAlmostEqual(xoffset.get_position()[1], min(b.y0 for b in xticks) - offsetpad)
        self.assertAlmostEqual(yoffset.get_position()[1], ax.bbox.y1 + offsetpad)

    def test_title_above_top_ticks(self):
        fig, ax = self.fig, self.ax
        ax.xaxis.tick_top()
        title = ax.set_title("title")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # The title (before its pad) sits on the tick labels, not on the
        # empty offset text (a point above them).
        top = max(b.y1 for b in drawn_extents(ax.xaxis, renderer))
        _, y = ax.transAxes.transform((0, title.get_position()[1]))
        self.assertAlmostEqual(y, top, places=6)
        self.assertAlmostEqual(ax.xaxis.get_tightbbox(renderer).y1, top, places=6)
        ax.xaxis.tick_bottom()
        fig.canvas.draw()
        self.assertEqual(title.get_position(), (0.5, 1.0))
        self.assertIs(type(title.get_position()[1]), float)


if __name__ == "__main__":
    unittest.main()
