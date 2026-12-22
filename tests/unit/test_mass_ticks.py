"""Axes with very many ticks, box plots with very many boxes, and canvases
drawn again: the pixels and the layout are matplotlib 3.11's.

Axes with hundreds of ticks draw their grid lines, tick marks and labels
from parts rendered once and repeated, and many boxes are blended column by
column, instead of one artist after the other.  Whatever the parts cannot
draw (see ``src/mpl/mass_ticks.rs``) is drawn as before, tick by tick, so
each case below is a way in which ticks, or some of them, can differ.
"""
from pathlib import Path
import io
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects
import matplotlib.pyplot
import matplotlib.scale
import matplotlib.ticker
import matplotlib.transforms
import matplotlib_rs
import matplotlib_rs.patheffects
import matplotlib_rs.pyplot
import matplotlib_rs.scale
import matplotlib_rs.ticker
import matplotlib_rs.transforms

N = 600  # (ticks of an axis; the parts are used from 256 on)
CASES = {}


def case(f):
    CASES[f.__name__] = f
    return f


def ticked(mpl, n=N, grid=True, figsize=(6, 4), y=False, **kw):
    """A figure whose x axis (y axis) has *n* labelled ticks."""
    fig, ax = mpl.pyplot.subplots(figsize=figsize, **kw)
    ax.plot([0, 1000], [0, 1000])
    axis = ax.yaxis if y else ax.xaxis
    axis.set_ticks(np.linspace(-5, 1003, n))
    if grid:
        ax.grid(True)
    return fig, ax


@case
def plain(mpl):
    yield ticked(mpl)[0]


@case
def few_and_many(mpl):
    # (around the number from which the parts are used)
    for n in (255, 256, 257):
        yield ticked(mpl, n)[0]


@case
def many(mpl):
    yield ticked(mpl, 5000)[0]


@case
def y_axis(mpl):
    yield ticked(mpl, y=True)[0]


@case
def both_axes(mpl):
    fig, ax = ticked(mpl)
    ax.set_yticks(np.linspace(0, 1000, 333))
    ax.set_axisbelow(False)
    yield fig


@case
def both_sides(mpl):
    fig, ax = ticked(mpl)
    ax.tick_params(top=True, labeltop=True, right=True, labelright=True, direction="inout", length=9)
    ax.set(title="title", xlabel="x", ylabel="y")
    yield fig


@case
def grid_styles(mpl):
    for kw in (dict(linestyle="--"), dict(alpha=0.3), dict(linewidth=3.3), dict(linewidth=0.2),
               dict(color=(1, 0, 0, 0.4)), dict(linestyle=(3, (1, 2, 5, 2)), linewidth=2),
               dict(linewidth=0), dict(snap=False), dict(antialiased=False),
               dict(clip_on=False), dict(dash_capstyle="round", linestyle=":")):
        fig, ax = ticked(mpl, grid=False)
        ax.grid(True, **kw)
        yield fig


@case
def tick_styles(mpl):
    for kw in (dict(color="r", labelcolor="b"), dict(width=2.5, length=12), dict(length=0),
               dict(pad=-20), dict(labelrotation=45), dict(labelrotation=90), dict(direction="in"),
               dict(labelsize=4), dict(labelfontfamily="monospace"), dict(zorder=5), dict(bottom=False)):
        fig, ax = ticked(mpl)
        ax.tick_params(axis="x", **kw)
        yield fig


@case
def minor_ticks(mpl):
    fig, ax = ticked(mpl)
    ax.set_xticks(np.linspace(0, 1000, 777), minor=True)
    ax.grid(True, which="minor", color="r", linewidth=0.4)
    yield fig
    ax.set_xticks(np.linspace(0, 1000, 300), labels=["m"] * 300, minor=True)
    yield fig


@case
def scales(mpl):
    for name, lim in (("log", (1e-3, 1e5)), ("symlog", (-1e3, 1e3)), ("logit", (1e-3, 0.999)), ("asinh", (-50, 50))):
        fig, ax = mpl.pyplot.subplots()
        ax.set_xscale(name)
        ax.set_xlim(*lim)
        ax.set_xticks(np.linspace(lim[0], lim[1], 400))
        ax.set_yscale("function", functions=(lambda v: v * 2, lambda v: v / 2))
        ax.set_yticks(np.linspace(0, 1, 300))
        ax.grid(True)
        yield fig


@case
def inverted_and_partly_out_of_view(mpl):
    fig, ax = ticked(mpl)
    ax.invert_xaxis()
    yield fig
    ax.set_xlim(100, 333.3)
    yield fig
    ax.set_xlim(2000, 3000)
    yield fig


@case
def formatters(mpl):
    fig, ax = ticked(mpl)
    for f in (lambda v, p: f"{v:.1f}", lambda v, p: "" if p % 2 else "Ag\u00e9", lambda v, p: f"$x_{{{p}}}$",
              lambda v, p: "two\nlines", lambda v, p: "  sp  ", lambda v, p: "\u2212AVAT fi"):
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(f))
        yield fig


@case
def changed_ticks(mpl):
    # (ticks that no longer are like the others)
    fig, ax = ticked(mpl)
    fig.canvas.draw()
    ticks = ax.xaxis.get_major_ticks()
    ticks[100].gridline.set_color("r")
    ticks[101].gridline.set_visible(False)
    ticks[102].tick1line.set_markersize(20)
    ticks[103].label1.set_color("g")
    ticks[104].label1.set_rotation(30)
    ticks[105].label1.set_bbox(dict(facecolor="y"))
    ticks[106].set_visible(False)
    ticks[107].label1.set_fontsize(20)
    ticks[108].gridline.set_alpha(0.1)
    ticks[109].label1.set_alpha(0.5)
    yield fig


@case
def path_effects(mpl):
    fig, ax = ticked(mpl)
    fig.canvas.draw()
    ax.xaxis.get_major_ticks()[50].label1.set_path_effects(
        [mpl.patheffects.withStroke(linewidth=3, foreground="r")])
    ax.xaxis.get_major_ticks()[60].gridline.set_path_effects(
        [mpl.patheffects.withStroke(linewidth=3, foreground="b")])
    yield fig


@case
def spines(mpl):
    fig, ax = ticked(mpl)
    ax.spines.bottom.set_position("center")
    ax.spines.left.set_position(("outward", 13.3))
    yield fig
    ax.spines.bottom.set_position(("data", 217))
    ax.spines[["top", "right"]].set_visible(False)
    yield fig


@case
def off_the_canvas(mpl):
    for rect in ((-0.2, 0.3, 0.7, 0.5), (0.5, -0.2, 0.8, 0.7), (0, 0, 1, 1), (0.3, 0.98, 0.5, 0.5),
                 (0.1003, 0.1007, 0.7771, 0.7773)):
        fig = mpl.pyplot.figure(figsize=(5.03, 3.97))
        ax = fig.add_axes(rect)
        ax.set_xticks(np.linspace(0, 1, 500))
        ax.set_yticks(np.linspace(0, 1, 400))
        ax.grid(True)
        ax.tick_params(top=True, labeltop=True)
        yield fig


@case
def drawn_again(mpl):
    fig, ax = ticked(mpl)
    yield fig
    ax.set_xlim(10, 700)
    yield fig
    ax.set_xticks(np.linspace(0, 1000, 900))
    yield fig
    ax.set_xticks(np.linspace(0, 1000, 300), labels=[f"t{i % 7}" for i in range(300)])
    yield fig
    fig.set_dpi(143)
    yield fig
    ax.set_xticks([1, 500])
    yield fig
    ax.set_facecolor((0.2, 0.4, 0.6, 0.5))
    fig.set_facecolor((1, 0, 0, 0.3))
    yield fig
    fig.patch.set_visible(False)
    yield fig


@case
def twins(mpl):
    fig, ax = ticked(mpl)
    ax2 = ax.twinx()
    ax2.set_yticks(np.linspace(0, 3, 500))
    ax2.grid(True, color="g")
    ax3 = ax.secondary_xaxis("top")
    ax3.set_xticks(np.linspace(0, 1000, 400))
    yield fig


@case
def many_axes(mpl):
    fig, axs = mpl.pyplot.subplots(2, 2, figsize=(8, 6), sharex=True, layout="constrained")
    for i, ax in enumerate(axs.flat):
        ax.set_yticks(np.linspace(0, 1 + i, 300))
        ax.grid(True)
        ax.set_ylabel("y")
    fig.align_ylabels()
    axs[0, 0].set_xticks(np.linspace(0, 1, 300))
    yield fig


@case
def polar(mpl):
    fig, ax = mpl.pyplot.subplots(subplot_kw=dict(projection="polar"))
    ax.set_xticks(np.linspace(0, 6.2, 300))
    ax.set_yticks(np.linspace(0, 1, 270))
    yield fig


@case
def box_plots(mpl):
    data = np.random.default_rng(3).normal(size=(30, 900)).cumsum(axis=1)
    for kw in (dict(), dict(notch=True, patch_artist=True, showmeans=True), dict(orientation="horizontal"),
               dict(patch_artist=True, boxprops=dict(facecolor=(1, 0, 0, 0.3)), widths=5),
               dict(showmeans=True, meanline=True, sym="r+", flierprops=dict(alpha=0.4))):
        fig, ax = mpl.pyplot.subplots(figsize=(6, 4))
        ax.boxplot(data, **kw)
        yield fig


@case
def coloured_boxes(mpl):
    data = np.random.default_rng(4).normal(size=(20, 700))
    fig, ax = mpl.pyplot.subplots()
    out = ax.boxplot(data, patch_artist=True, manage_ticks=False)
    for i, box in enumerate(out["boxes"]):
        box.set_facecolor(f"C{i % 10}")
        box.set_alpha(0.2 + i % 4 / 5)
    yield fig


def state(fig):
    """The pixels of *fig*, drawn, and where its axes put their labels."""
    fig.canvas.draw()
    out = [np.array(fig.canvas.buffer_rgba())]
    for ax in fig.axes:
        out.append(np.array(ax.get_tightbbox().extents))
        for axis in (ax.xaxis, ax.yaxis):
            ticks = axis.get_major_ticks()
            out.append([t.label1.get_text() for t in ticks] + [t.label2.get_text() for t in ticks])
            out.append(np.array(axis.label.get_position(), float))
            out.append(np.array([t.label1.get_window_extent().extents for t in ticks[::37] if t.label1.get_visible()]))
    return out


def results(mpl, name, rc={}):
    with warnings.catch_warnings(), mpl.rc_context(rc):
        warnings.simplefilter("ignore")
        out = [state(fig) for fig in CASES[name](mpl)]
    mpl.pyplot.close("all")
    return out


class MassTicksTest(unittest.TestCase):
    def assertSame(self, name, rc={}):
        ours, theirs = results(matplotlib_rs, name, rc), results(matplotlib, name, rc)
        self.assertEqual(len(ours), len(theirs))
        for i, (a, b) in enumerate(zip(ours, theirs)):
            for j, (x, y) in enumerate(zip(a, b, strict=True)):
                with self.subTest(case=name, figure=i, part=j):
                    self.assertTrue(np.array_equal(x, y), "differs from matplotlib")

    def test_text_settings(self):
        for rc in ({"text.hinting": "none"}, {"text.antialiased": False}, {"path.snap": False},
                   {"text.kerning_factor": 6}, {"lines.antialiased": False}, {"font.family": "serif"}):
            self.assertSame("plain", rc)

    def test_saved_files(self):
        def save(mpl, **kw):
            fig, _ = ticked(mpl)
            buf = io.BytesIO()
            fig.savefig(buf, format="rgba", **kw)
            fig.canvas.draw()  # (the canvas is not the file's)
            out = buf.getvalue(), bytes(fig.canvas.buffer_rgba())
            mpl.pyplot.close(fig)
            return out
        for kw in (dict(bbox_inches="tight"), dict(transparent=True), dict(dpi=211), dict(facecolor="none")):
            with self.subTest(**kw):
                self.assertEqual(save(matplotlib_rs, **kw), save(matplotlib, **kw))

    def test_blitting(self):
        def frames(mpl):
            fig, ax = ticked(mpl)
            line, = ax.plot([0, 500], [500, 0], animated=True)
            fig.canvas.draw()
            back = fig.canvas.copy_from_bbox(ax.bbox)
            for y in (100, 900):
                fig.canvas.restore_region(back)
                line.set_ydata([y, 0])
                ax.draw_artist(line)
                fig.canvas.blit(ax.bbox)
                yield bytes(fig.canvas.buffer_rgba())
            r = fig.canvas.get_renderer()
            r.clear()  # (no figure patch painted over it)
            yield bytes(r.buffer_rgba())
            fig.canvas.restore_region(back)
            yield bytes(fig.canvas.buffer_rgba())
            mpl.pyplot.close(fig)
        for i, (a, b) in enumerate(zip(frames(matplotlib_rs), frames(matplotlib), strict=True)):
            with self.subTest(frame=i):
                self.assertTrue(a == b, "differs from matplotlib")


for _name in CASES:
    setattr(MassTicksTest, f"test_{_name}", lambda self, name=_name: self.assertSame(name))


if __name__ == "__main__":
    unittest.main()
