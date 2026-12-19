"""Each Axes is drawn at the position its own axes locator gives it, and
keeps the state matplotlib 3.11 leaves it in.

matplotlib's ``Axes.draw`` applies the axes locator and then draws the
Axes, one Axes after the other, in zorder order.  A locator applied later
may move an Axes drawn before (``make_axes_area_auto_adjustable`` with
``use_axes`` takes the tight bboxes of other Axes without their locators,
which applies their aspect again): the Axes was drawn where its own locator
put it, and keeps the position (and the label positions) the later locator
left it with.  The Rust core draws all Axes after the locators of all of
them are applied, so it is told where each one was drawn.
"""
from pathlib import Path
import io
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import numpy as np
import matplotlib_rs.pyplot as plt
from matplotlib_rs.mpl_toolkits.axes_grid1.axes_divider import (
    make_axes_area_auto_adjustable)


def rgba(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="rgba")
    w, h = fig.canvas.get_width_height()
    return np.frombuffer(buf.getvalue(), np.uint8).reshape(h, w, 4)


class DrawPositionTest(unittest.TestCase):
    def make(self, ax2_zorder=None):
        # the second figure of the gallery's
        # make_room_for_ylabel_using_axesgrid
        fig = plt.figure()
        self.addCleanup(plt.close, fig)
        ax1 = fig.add_axes((0, 0, 1, 0.5))
        ax2 = fig.add_axes((0, 0.5, 1, 0.5))
        if ax2_zorder is not None:
            ax2.set_zorder(ax2_zorder)
        ax1.set_yticks([0.5], labels=["very long label"])
        ax1.set_ylabel("Y label")
        ax2.set_title("Title")
        make_axes_area_auto_adjustable(ax1, pad=0.1, use_axes=[ax1, ax2])
        make_axes_area_auto_adjustable(ax2, pad=0.1, use_axes=[ax1, ax2])
        return fig, ax1, ax2

    def assertDrawnRight(self, img, ax):
        # the Axes (its frame, labels and ticks) is drawn right of the
        # figure's left edge, in its lower half
        h = img.shape[0]
        lower = img[h // 2 + 5:, :5, :3]
        self.assertTrue((lower == 255).all(), "an Axes was drawn at x = 0")

    def test_axes_drawn_at_its_own_locator_position(self):
        fig, ax1, ax2 = self.make()
        img = rgba(fig)
        self.assertDrawnRight(img, ax1)
        # ax2's locator, applied after ax1 was drawn, left ax1 where it was
        # added, and its y-label where that puts it
        self.assertEqual(tuple(ax1.get_position().bounds), (0, 0, 1, 0.5))
        x0 = ax1.yaxis.label.get_position()[0]
        self.assertLess(x0, 0)
        r = fig.canvas.get_renderer()
        self.assertAlmostEqual(ax1.yaxis.label.get_window_extent(r).x1, x0)
        # the next draws are the same
        p2 = tuple(ax2.get_position().bounds)
        np.testing.assert_array_equal(rgba(fig), img)
        self.assertEqual(tuple(ax2.get_position().bounds), p2)
        self.assertEqual(ax1.yaxis.label.get_position()[0], x0)

    def test_draw_order_follows_zorder(self):
        # drawn before ax1, ax2 leaves it where ax1's own locator put it
        fig, ax1, ax2 = self.make(ax2_zorder=-1)
        img = rgba(fig)
        self.assertDrawnRight(img, ax1)
        self.assertGreater(ax1.get_position().x0, 0.1)
        self.assertEqual(tuple(ax2.get_position().bounds), (0, 0.5, 1, 0.5))
        self.assertGreater(ax1.yaxis.label.get_position()[0], 0)

    def test_label_set_back_after_a_draw(self):
        # a label the draw moved, set back to where it was before the draw,
        # has its extent taken there
        fig = plt.figure()
        self.addCleanup(plt.close, fig)
        fig.add_axes((0.3, 0.1, 0.6, 0.8)).set_ylabel("Y label")
        label = fig.axes[0].yaxis.label
        label.set_x(-50.0)
        r = fig.canvas.get_renderer()
        before = label.get_window_extent(r).bounds
        fig.canvas.draw()
        self.assertNotEqual(label.get_position()[0], -50.0)
        label.set_x(-50.0)
        self.assertEqual(label.get_window_extent(r).bounds, before)

if __name__ == "__main__":
    unittest.main()
