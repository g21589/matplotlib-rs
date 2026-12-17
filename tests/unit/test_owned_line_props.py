"""Properties of the artists the Rust core owns (grid, tick and axis lines,
tick and axis labels, titles) read back as matplotlib 3.11 gives them: path
effects, the cap and join styles of the grid lines, and the size, width and
pad of ticks made in an rc_context.
"""
from pathlib import Path
import io
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import numpy as np
import matplotlib_rs.pyplot as plt
import matplotlib_rs.patheffects as pe


def rgba(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="rgba")
    w, h = fig.canvas.get_width_height()
    return np.frombuffer(buf.getvalue(), np.uint8).reshape(h, w, 4)


class OwnedLinePropsTest(unittest.TestCase):
    def subplots(self, **kw):
        fig, ax = plt.subplots(**kw)
        self.addCleanup(plt.close, fig)
        return fig, ax

    def test_grid_lines(self):
        fig, ax = self.subplots()
        effects = [pe.withStroke(linewidth=3, foreground="w")]
        ax.grid(True, path_effects=effects, dash_capstyle="round",
                solid_joinstyle="bevel", linestyle="--")
        for when in ("before", "after the draw", "for new ticks"):
            if when == "for new ticks":
                ax.set_xlim(0, 3)
            if when != "before":
                fig.canvas.draw()
            lines = ax.xaxis.get_gridlines()
            with self.subTest(when=when):
                self.assertTrue(all(ln.get_path_effects() is effects for ln in lines))
                self.assertEqual({ln.get_dash_capstyle() for ln in lines}, {"round"})
                self.assertEqual({ln.get_solid_capstyle() for ln in lines}, {"projecting"})
                self.assertEqual({ln.get_solid_joinstyle() for ln in lines}, {"bevel"})
                self.assertEqual({ln.get_linestyle() for ln in lines}, {"--"})
        self.assertEqual(len(ax.xaxis.get_gridlines()), 7)

    def test_grid_line_style_changed_on_the_line(self):
        # (the line's own change reaches the drawing)
        images = []
        for cap in ("round", None):
            fig, ax = self.subplots(figsize=(2, 2), dpi=50)
            ax.set(xlim=(0, 1), ylim=(0, 1))
            kw = {"dash_capstyle": cap} if cap else {}
            ax.grid(True, linestyle="--", linewidth=6, **kw)
            if cap:
                for ln in [*ax.xaxis.get_gridlines(), *ax.yaxis.get_gridlines()]:
                    ln.set_dash_capstyle("butt")
            images.append(rgba(fig))
        self.assertTrue(np.array_equal(*images))

    def test_labels_and_titles(self):
        fig, ax = self.subplots()
        effects = [pe.Normal()]
        ax.set_title("title", path_effects=effects)
        ax.set_xlabel("x", path_effects=effects)
        ax.xaxis.get_major_ticks()[0].label1.set_path_effects(effects)
        fig.canvas.draw()
        self.assertIs(ax.title.get_path_effects(), effects)
        self.assertIs(ax.xaxis.label.get_path_effects(), effects)
        self.assertIs(ax.xaxis.get_major_ticks()[0].label1.get_path_effects(), effects)
        self.assertEqual(ax.xaxis.get_major_ticks()[1].label1.get_path_effects(), [])

    def test_ticks_made_in_an_rc_context(self):
        with plt.rc_context({"xtick.major.size": 10, "xtick.major.width": 2,
                             "xtick.major.pad": 7}):
            fig, ax = self.subplots()
        for when in ("before", "after the draw"):
            if when != "before":
                fig.canvas.draw()
            tick = ax.xaxis.get_major_ticks()[0]
            with self.subTest(when=when):
                self.assertEqual((tick._size, tick._width, tick._base_pad), (10, 2, 7))
                self.assertEqual(tick.tick1line.get_markersize(), 10)
                self.assertEqual(tick.tick1line.get_markeredgewidth(), 2)
                self.assertEqual(tick.get_pad(), 7)


if __name__ == "__main__":
    unittest.main()
