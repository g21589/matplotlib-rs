"""Titles of Axes with twins, child Axes or aligned titles sit where
matplotlib 3.11 puts them, and offset texts keep matplotlib's coordinates.

matplotlib's ``Axes._update_title_position`` places the titles above the top
x-axis (its tick labels and label), or else the box, of every Axes in a
group: the Axes itself, its twins (``twinx``, ``twiny``), its child Axes
(insets, ``secondary_xaxis``) and the Axes that ``fig.align_titles()``
aligns it with, and above the y-axis offset text of any of them that
overlaps the title.  A colorbar's box is its outline, extensions included.
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import numpy as np
import matplotlib_rs.pyplot as plt
from matplotlib_rs import transforms as mtransforms

EPS = 1e-6


class TitlePositionTest(unittest.TestCase):
    def draw(self, fig):
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        return fig.canvas.get_renderer()

    def assertAbove(self, title, top, renderer):
        self.assertGreater(title.get_text(), "")
        self.assertGreaterEqual(title.get_window_extent(renderer).y0, top - EPS)

    def test_twin_top_axis(self):
        fig, ax = plt.subplots()
        twin = ax.twiny()
        twin.set_xlabel("twin top label")
        titles = [ax.set_title("Title"), ax.set_title("L", loc="left"), ax.set_title("R", loc="right")]
        r = self.draw(fig)
        top = twin.xaxis.get_tightbbox(r).y1
        self.assertGreater(top, ax.bbox.y1 + 20)
        for t in titles:
            self.assertAbove(t, top, r)

    def test_twin_offset_text(self):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1e6])
        twin = ax.twinx()
        twin.plot([0, 1], [0, 2e7])
        t = ax.set_title("Right title", loc="right")
        r = self.draw(fig)
        offset = twin.yaxis.offsetText
        self.assertEqual(offset.get_text(), "1e7")
        self.assertAbove(t, offset.get_window_extent(r).y1, r)

    def test_inset(self):
        fig, ax = plt.subplots()
        inset = ax.inset_axes([0.6, 0.7, 0.35, 0.5])
        t = ax.set_title("Title", loc="right")
        r = self.draw(fig)
        self.assertGreater(inset.bbox.y1, ax.bbox.y1)
        self.assertAbove(t, inset.bbox.y1, r)

    def test_secondary_xaxis(self):
        fig, ax = plt.subplots()
        sec = ax.secondary_xaxis("top", functions=(lambda x: x * 100, lambda x: x / 100))
        sec.set_xlabel("percent")
        t = ax.set_title("Title")
        r = self.draw(fig)
        self.assertAbove(t, sec.xaxis.get_tightbbox(r).y1, r)

    def test_twin_of_inset(self):
        fig, ax = plt.subplots()
        inset = ax.inset_axes([0.5, 0.4, 0.4, 0.4])
        twin = inset.twiny()
        twin.set_xlabel("twin of the inset")
        t = inset.set_title("inset title")
        r = self.draw(fig)
        self.assertAbove(t, twin.xaxis.get_tightbbox(r).y1, r)

    def test_align_titles(self):
        # Each Axes looks at the Axes it is aligned with, at its own twins and
        # at its own child Axes, not at the child Axes of the others.
        fig, (a, b, c) = plt.subplots(1, 3)
        b.xaxis.tick_top()
        sec = c.secondary_xaxis("top")
        sec.set_xlabel("secondary")
        titles = [a.set_title("A"), b.set_title("B", loc="left"), c.set_title("C", loc="right")]
        fig.align_titles()
        r = self.draw(fig)
        b_top = b.xaxis.get_tightbbox(r).y1
        sec_top = sec.xaxis.get_tightbbox(r).y1
        self.assertGreater(sec_top, b_top + 5)
        for t in titles:
            self.assertAbove(t, b_top, r)
        self.assertAbove(titles[2], sec_top, r)
        y0 = [t.get_window_extent(r).y0 for t in titles]
        self.assertAlmostEqual(y0[0], y0[1], places=6)
        self.assertLess(y0[0], sec_top)

    def test_align_titles_with_polar(self):
        # The polar Axes is drawn by Python code, the other one by the Rust
        # core: each title looks at the top of the other Axes.
        for top_label in (False, True):
            with self.subTest(top_label=top_label):
                fig = plt.figure(figsize=(8, 3))
                p = fig.add_subplot(121, projection="polar")
                b = fig.add_subplot(122)
                if top_label:
                    b.xaxis.tick_top()
                    b.xaxis.set_label_position("top")
                    b.set_xlabel("top label")
                titles = [p.set_title("polar"), b.set_title("rect")]
                fig.align_titles()
                r = self.draw(fig)
                p_top, b_top = p.xaxis.get_tightbbox(r).y1, b.xaxis.get_tightbbox(r).y1
                self.assertGreater(b_top if top_label else p_top, max(p.bbox.y1, b.bbox.y1) + 20)
                for t in titles:
                    self.assertAbove(t, max(p_top, b_top), r)

    def test_draw_axes_alone(self):
        # Axes.draw without a figure draw places its child Axes, and its
        # titles above them and above its twins.
        for y, h in [(0.5, 0.45), (0.7, 0.5)]:
            with self.subTest(inset=(y, h)):
                fig, ax = plt.subplots()
                self.addCleanup(plt.close, fig)
                inset = ax.inset_axes([0.6, y, 0.35, h])
                twin = ax.twiny()
                twin.set_xlabel("twin top label")
                t = ax.set_title("Title", loc="right")
                r = fig.canvas.get_renderer()
                ax.draw(r)
                self.assertAlmostEqual(inset.bbox.y1, ax.bbox.y0 + (y + h) * ax.bbox.height, places=6)
                self.assertAbove(t, max(inset.bbox.y1, twin.xaxis.get_tightbbox(r).y1), r)

    def test_draw_axes_alone_inset_offset_text(self):
        # (the inset's limits, and so its offset text, come from its data)
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        inset = ax.inset_axes([0.7, 0.6, 0.28, 0.38])
        inset.plot([0, 1], [0, 2e6])
        t = ax.set_title("A rather long right title", loc="right")
        r = fig.canvas.get_renderer()
        ax.draw(r)
        offset = inset.yaxis.offsetText
        self.assertEqual(offset.get_text(), "1e6")
        self.assertAbove(t, offset.get_window_extent(r).y1, r)

    def test_draw_axes_alone_aligned(self):
        # The Axes aligned with the one drawn are not drawn, but their
        # x-axis decorations (from data added since the last draw) and
        # offset texts are updated as their tight bboxes are taken.
        fig, (a, b) = plt.subplots(1, 2)
        self.addCleanup(plt.close, fig)
        b.xaxis.tick_top()
        ta = a.set_title("A")
        b.set_title("B")
        fig.align_titles()
        fig.canvas.draw()
        b.plot([0, 2e7], [0, 3e6])
        r = fig.canvas.get_renderer()
        a.draw(r)
        self.assertEqual(b.xaxis.offsetText.get_text(), "1e7")
        self.assertEqual(b.yaxis.offsetText.get_text(), "1e6")
        self.assertAbove(ta, b.xaxis.get_tightbbox(r).y1, r)

    def test_draw_axes_alone_twin_formatter(self):
        # (a formatter set on a twin after the last draw)
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        twin = ax.twiny()
        t = ax.set_title("Title")
        fig.canvas.draw()
        twin.xaxis.set_major_formatter(lambda x, pos: f"{x:.1f}\nsecond line")
        r = fig.canvas.get_renderer()
        ax.draw(r)
        top = twin.xaxis.get_tightbbox(r).y1
        self.assertGreater(top, ax.bbox.y1 + 25)
        self.assertAbove(t, top, r)

    def test_draw_axes_alone_view_limits(self):
        # An Axes drawn alone updates the view limits of the Axes aligned
        # with it only when one of its titles is placed automatically, as it
        # takes the tight bbox of their axes that are shown.
        cases = [("", None, True, True, False), ("Title", 1.02, True, True, False),
                 ("Title", None, True, True, True), ("Title", None, False, False, False),
                 # (the x axis is at the bottom: only the y axis counts)
                 ("Title", None, True, False, False), ("Title", None, False, True, True)]
        for title, y, xvisible, yvisible, updated in cases:
            with self.subTest(title=title, y=y, xvisible=xvisible, yvisible=yvisible):
                fig, (a, b) = plt.subplots(1, 2)
                self.addCleanup(plt.close, fig)
                a.set_title(title, y=y)
                fig.align_titles()
                b.plot([0, 1], [0, 1])
                b.xaxis.set_visible(xvisible)
                b.yaxis.set_visible(yvisible)
                a.draw(fig.canvas.get_renderer())
                self.assertEqual(b._stale_viewlims, {"x": not updated, "y": not updated})
        # and of an x axis on top
        for xvisible in (True, False):
            with self.subTest(top=True, xvisible=xvisible):
                fig, (a, b) = plt.subplots(1, 2)
                self.addCleanup(plt.close, fig)
                a.set_title("Title")
                fig.align_titles()
                b.plot([0, 1], [0, 1])
                b.xaxis.tick_top()
                b.xaxis.set_visible(xvisible)
                b.yaxis.set_visible(False)
                a.draw(fig.canvas.get_renderer())
                self.assertEqual(b._stale_viewlims, {"x": not xvisible, "y": not xvisible})

    def test_unaligned_titles_stay(self):
        # without align_titles, a neighbour's top ticks don't move a title
        fig, (a, b) = plt.subplots(1, 2)
        b.xaxis.tick_top()
        ta, tb = a.set_title("A"), b.set_title("B")
        r = self.draw(fig)
        self.assertEqual(ta.get_position()[1], 1.0)
        self.assertGreater(tb.get_window_extent(r).y0, ta.get_window_extent(r).y0 + 5)

    def test_colorbar_outline(self):
        for kwargs in [dict(extend="max"), dict(extend="both", orientation="horizontal")]:
            with self.subTest(**kwargs):
                fig, ax = plt.subplots()
                cb = fig.colorbar(ax.imshow(np.arange(4.0).reshape(2, 2)), **kwargs)
                t = cb.ax.set_title("colorbar")
                r = self.draw(fig)
                top = cb.outline.get_window_extent(r).y1
                if kwargs["extend"] == "max":
                    self.assertGreater(top, cb.ax.bbox.y1 + 5)
                self.assertAbove(t, top, r)

    def test_twin_positions_after_draw(self):
        # The twin of an Axes made with add_axes places itself with a locator
        # at draw time, and setting its position sets the positions of all
        # twins: they end up with the position of the last one drawn.
        # (Axes.get_position() would apply the aspect of an Axes without a
        # locator again, and so set the positions: read what the draw left.)
        for zorder in (None, 1, -1):
            with self.subTest(zorder=zorder):
                fig = plt.figure(figsize=(6.4, 4.8))
                ax = fig.add_axes([0.13, 0.11, 0.77, 0.77])
                twin = ax.twinx()
                original = ax.get_position(original=True).get_points()
                located = mtransforms.TransformedBbox(
                    mtransforms.Bbox.unit(), ax.transAxes - fig.transSubfigure).get_points()
                # (the bounds of the locator differ in the last bits)
                self.assertFalse(np.array_equal(original, located))
                if zorder:
                    ax.set_zorder(zorder)  # 1: drawn after its twin
                self.draw(fig)
                expected = original if zorder == 1 else located
                np.testing.assert_array_equal(ax._position.get_points(), expected)
                np.testing.assert_array_equal(twin._position.get_points(), expected)

    def test_titles_set_after_a_draw(self):
        # (the titles are made before the Rust axes has them: a draw before
        # set_title must not leave them at the x of a new Rust text, nor
        # read that x back)
        def scene(draw_first, twin):
            fig, ax = plt.subplots()
            self.addCleanup(plt.close, fig)
            if twin:
                ax.twinx()
            if draw_first:
                fig.canvas.draw()
            titles = [ax.set_title(loc, loc=loc) for loc in ("left", "center", "right")]
            fig.canvas.draw()
            return np.asarray(fig.canvas.buffer_rgba()).copy(), titles

        for twin in (False, True):
            with self.subTest(twin=twin):
                expected, _ = scene(False, twin)
                image, titles = scene(True, twin)
                np.testing.assert_array_equal(image, expected)
                for t, x in zip(titles, (0.0, 0.5, 1.0)):
                    self.assertEqual(t.get_position(), (x, 1.0))
                    self.assertIs(type(t.get_position()[0]), float)

    def test_inset_offset_text(self):
        # an inset's y-axis offset text above the Axes lifts the title that
        # it overlaps (its limits come from the inset's data)
        fig, ax = plt.subplots()
        inset = ax.inset_axes([0.7, 0.6, 0.28, 0.38])
        inset.plot([0, 1], [0, 2e6])
        t = ax.set_title("A rather long right title", loc="right")
        r = self.draw(fig)
        offset = inset.yaxis.offsetText
        self.assertEqual(offset.get_text(), "1e6")
        self.assertGreater(offset.get_window_extent(r).y1, ax.bbox.y1 + 3)
        self.assertAbove(t, offset.get_window_extent(r).y1, r)


class OffsetTextPositionTest(unittest.TestCase):
    """matplotlib initializes the x of the offset texts to the ints 0 and 1,
    and keeps them: only their y is computed."""

    def positions(self, fig):
        self.addCleanup(plt.close, fig)
        out = []
        for _ in range(2):
            fig.canvas.draw()
            out.append([(a.xaxis.offsetText.get_position()[0], a.yaxis.offsetText.get_position()[0])
                        for a in fig.axes])
        self.assertEqual(out[0], out[1])
        return out[1]

    def assertExactly(self, got, expected):
        self.assertEqual(got, expected)
        self.assertEqual([tuple(map(type, g)) for g in got], [tuple(map(type, e)) for e in expected])

    def test_twins(self):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1e6])
        ax.twinx().plot([0, 1], [0, 2e7])
        ax.twiny().set_xlim(0, 3e6)
        self.assertExactly(self.positions(fig), [(1, 0), (1, 1), (1, 0)])

    def test_ticks_on_top_and_right(self):
        fig, ax = plt.subplots()
        ax.xaxis.tick_top()
        ax.yaxis.tick_right()
        ax.plot([0, 1e7], [0, 1e6])
        self.assertExactly(self.positions(fig), [(1, 1)])

    def test_tick_label_x(self):
        # (a tick label is created at x=0 and then placed at its tick)
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        ax.set_xlim(-0.2, 1)
        fig.canvas.draw()
        xs = [t.get_position()[0] for t in ax.xaxis.get_ticklabels()]
        self.assertIn(0.0, xs)
        for x in xs:
            self.assertIsInstance(x, float)

    def test_set_tick_params(self):
        fig, ax = plt.subplots()
        ax.xaxis.set_tick_params(which="both", top=True, labeltop=True, bottom=False, labelbottom=False)
        ax.yaxis.set_tick_params(which="both", right=True, labelright=True, left=False, labelleft=False)
        self.assertExactly(self.positions(fig), [(1, 0)])


if __name__ == "__main__":
    unittest.main()
