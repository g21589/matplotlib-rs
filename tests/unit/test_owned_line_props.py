"""Properties of the artists the Rust core owns (grid, tick and axis lines,
tick and axis labels, titles) read back as matplotlib 3.11 gives them: path
effects, the cap and join styles of the grid lines, the line styles of tick
and grid lines and their dashes, and the size, width and pad of ticks made
in an rc_context.
"""
from pathlib import Path
import io
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import numpy as np
import matplotlib_rs.lines as mlines
import matplotlib_rs.pyplot as plt
import matplotlib_rs.patheffects as pe
from matplotlib_rs.ticker import MultipleLocator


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

    def test_tick_and_grid_line_styles(self):
        # (the style as set, by its name, and its dashes as matplotlib's line
        # holds them: those of the style, scaled by the width)
        styles = [(":", ":"), ("dotted", ":"), ("-.", "-."), ("dashdot", "-."), ("--", "--"),
                  ((0, (5, 2, 1, 2)), "--"), ((3, [4, 2]), "--"), ("-", "-"), ("", "None")]
        self.assertEqual(mlines._get_dash_pattern(":"), (0.0, (1.0, 1.65)))
        for style, name in styles:
            fig, ax = self.subplots()
            dashes = mlines._get_dash_pattern(style)

            def lines():
                xt, yt = ax.xaxis.get_major_ticks(), ax.yaxis.get_major_ticks()
                return {"tick1line": xt[1].tick1line, "tick2line": xt[1].tick2line,
                        "x gridline": xt[2].gridline, "y gridline": yt[1].gridline}

            for ln in lines().values():
                ln.set_linestyle(style)
            for when in ("set", "after the draw", "read again", "with a new width"):
                if when == "after the draw":
                    fig.canvas.draw()
                elif when == "read again":
                    # (the Rust lines change: the views read them again)
                    ax.tick_params(length=5, grid_alpha=0.5)
                elif when == "with a new width":
                    for ln in lines().values():
                        ln.set_linewidth(2.5)
                    fig.canvas.draw()
                for part, ln in lines().items():
                    with self.subTest(style=style, when=when, line=part):
                        self.assertEqual(ln.get_linestyle(), name)
                        self.assertEqual(ln._unscaled_dash_pattern, dashes)
                        self.assertEqual(ln._dash_pattern,
                                         mlines._scale_dashes(*dashes, ln.get_linewidth()))

    def test_dashes_follow_widths_set_after_the_style(self):
        # (as grid lines given the style and width at once draw them; the
        # dashes are those of the rcParams of when the style was set)
        cases = {":": ":", "-.": "-.", (0, (5, 2, 1, 2)): (0, (5, 2, 1, 2)),
                 "rc dotted": (0, (1, 3))}
        for style, given in cases.items():
            images = []
            for at_once in (True, False):
                fig, ax = self.subplots(figsize=(2, 2), dpi=50)
                ax.set(xlim=(0, 1), ylim=(0, 1))
                if at_once:
                    ax.grid(True, linestyle=given, linewidth=2.5)
                else:
                    ax.grid(True)
                    fig.canvas.draw()
                    rc = {"lines.dotted_pattern": [1, 3]} if style == "rc dotted" else {}
                    with plt.rc_context(rc):
                        for ln in [*ax.xaxis.get_gridlines(), *ax.yaxis.get_gridlines()]:
                            ln.set_linestyle(":" if style == "rc dotted" else style)
                    fig.canvas.draw()
                    for ln in [*ax.xaxis.get_gridlines(), *ax.yaxis.get_gridlines()]:
                        ln.set_linewidth(2.5)
                images.append(rgba(fig))
            with self.subTest(style=style):
                self.assertTrue(np.array_equal(*images))
                if style == "rc dotted":
                    self.assertEqual({ln.get_linestyle() for ln in ax.xaxis.get_gridlines()},
                                     {":"})

    def test_new_ticks_copy_the_line_styles(self):
        # (from the first tick, as matplotlib's `Axis._copy_tick_props` does)
        fig, ax = self.subplots()
        first = ax.xaxis.get_major_ticks()[0]
        with plt.rc_context({"lines.dotted_pattern": [1, 3]}):
            first.gridline.set_linestyle(":")
        first.tick1line.set_linestyle((0, (5, 2)))
        n = len(ax.xaxis.get_major_ticks())
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        fig.canvas.draw()
        ticks = ax.xaxis.get_major_ticks()
        self.assertGreater(len(ticks), n)
        for i, tick in enumerate(ticks[n:]):
            for ln, name, dashes in ((tick.gridline, ":", (0.0, (1.0, 3.0))),
                                     (tick.tick1line, "--", (0, (5, 2)))):
                with self.subTest(tick=n + i, name=name):
                    self.assertEqual(ln.get_linestyle(), name)
                    self.assertEqual(ln._unscaled_dash_pattern, dashes)
                    self.assertEqual(ln._dash_pattern,
                                     mlines._scale_dashes(*dashes, ln.get_linewidth()))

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
