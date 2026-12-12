"""Agg retained-frame behavior, including writes outside canvas.draw()."""
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib_rs.pyplot as plt
from matplotlib_rs.backends.backend_agg import RendererAgg


class RedrawCacheTest(unittest.TestCase):
    def setUp(self):
        self.fig, self.ax = plt.subplots(figsize=(3, 2), dpi=80)
        self.addCleanup(plt.close, self.fig)
        self.canvas = self.fig.canvas
        self.line, = self.ax.plot(np.arange(5000), np.sin(np.arange(5000) / 100))

    def frame(self):
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba()).copy()

    def test_environment_default(self):
        with patch.object(self.fig, "draw", wraps=self.fig.draw) as draw:
            self.frame()
            self.frame()
            self.assertEqual(draw.call_count, 1 if os.getenv("MPLRS_REDRAW_CACHE") == "1" else 2)

    def test_opt_in_and_disable(self):
        self.canvas.set_redraw_cache(False)
        with patch.object(self.fig, "draw", wraps=self.fig.draw) as draw:
            self.frame()
            self.frame()
            self.assertEqual(draw.call_count, 2)
            self.canvas.set_redraw_cache()
            first = self.frame()
            np.testing.assert_array_equal(first, self.frame())
            self.assertEqual(draw.call_count, 3)
            self.canvas.set_redraw_cache(False)
            self.frame()
            self.frame()
            self.assertEqual(draw.call_count, 5)

    def test_invalidation(self):
        self.canvas.set_redraw_cache()
        old = self.frame()
        for change in (lambda: self.line.set_color("red"),
                       lambda: self.line.set_ydata(np.zeros(5000)),
                       lambda: self.ax.set_xlim(0, 100),
                       lambda: self.ax.set_title("new title"),
                       lambda: self.fig.set_size_inches(4, 3),
                       lambda: self.fig.set_dpi(100),
                       self.line.remove):
            change()
            new = self.frame()
            self.assertFalse(np.array_equal(old, new))
            self.fig.stale = True
            np.testing.assert_array_equal(new, self.frame())
            old = new

    def test_new_owned_and_borrowed_buffers_clear_correctly(self):
        from matplotlib_rs.artist import Artist

        renderer = RendererAgg(240, 160, 80)
        blank = np.asarray(renderer.buffer_rgba()).copy()
        self.assertTrue(np.all(blank == [255, 255, 255, 0]))
        renderer.clear()
        np.testing.assert_array_equal(blank, renderer.buffer_rgba())
        self.fig.draw(renderer)
        self.assertFalse(np.array_equal(blank, renderer.buffer_rgba()))
        renderer.clear()
        np.testing.assert_array_equal(blank, renderer.buffer_rgba())

        class ClearOnTop(Artist):
            zorder = 100

            def draw(self, target):
                # Even a brand-new proxy for a draw in progress may have
                # pixels in the underlying buffer.
                target.clear()

        self.fig.add_artist(ClearOnTop())
        np.testing.assert_array_equal(blank, self.frame())

    def test_other_renderer_clears_stale(self):
        self.canvas.set_redraw_cache()
        old = self.frame()
        self.line.set_color("orange")
        self.fig.draw(RendererAgg(240, 160, 80))
        self.assertFalse(self.fig.stale)
        self.assertFalse(np.array_equal(old, self.frame()))

    def test_canvas_writes(self):
        self.canvas.set_redraw_cache()
        original = self.frame()
        region = self.canvas.copy_from_bbox(self.fig.bbox)
        self.canvas.renderer.clear()
        np.testing.assert_array_equal(original, self.frame())
        self.line.set_visible(False)
        empty = self.frame()
        self.canvas.restore_region(region)
        np.testing.assert_array_equal(empty, self.frame())

    def test_layout_runs_on_each_draw(self):
        self.fig.set_layout_engine("tight")
        self.canvas.set_redraw_cache()
        with patch.object(self.fig, "draw", wraps=self.fig.draw) as draw:
            self.frame()
            self.frame()
            self.assertEqual(draw.call_count, 2)

    def test_callbacks_and_save(self):
        self.canvas.set_redraw_cache()
        self.frame()
        events = []
        cid = self.canvas.mpl_connect("draw_event", events.append)
        self.frame()
        self.frame()
        self.assertEqual(len(events), 2)
        self.canvas.mpl_disconnect(cid)
        self.frame()
        with patch.object(self.fig, "draw", wraps=self.fig.draw) as draw:
            self.fig.savefig(io.BytesIO(), format="png")
            self.assertTrue(draw.called)

    def test_exception_does_not_keep_a_partial_frame(self):
        self.canvas.set_redraw_cache()
        old = self.frame()
        self.fig.stale = True
        with patch.object(self.fig, "draw", side_effect=ValueError):
            with self.assertRaises(ValueError):
                self.canvas.draw()
        self.fig.stale = False
        np.testing.assert_array_equal(old, self.frame())


if __name__ == "__main__":
    unittest.main()
