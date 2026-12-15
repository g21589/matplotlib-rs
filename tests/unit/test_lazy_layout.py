"""Artists created when they are needed (the lines of plot, bars and
boxplots: see axes/_base_rs.py, `_Pending`) at figure sizes whose Axes clip
box is not exactly the Axes box: the clip box of the Axes' Rectangle patch
is computed otherwise, and rounding makes the two differ by an ulp for some
sizes and dpi.  Such artists are still created when they are needed, and
only then: by ``get_default_bbox_extra_artists``, which gives them as
Matplotlib does (they are not fully clipped to the Axes), and by the tight
boxes of layouts where they may change the union of the Axes' tight box
(their clip box goes beyond the Axes box and the box of the Axes patch,
which is the clip box, is not in the union).  The canvases, tight boxes,
files and lists are those of Matplotlib."""
import io
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib as mpl
import matplotlib.pyplot as mplt
import matplotlib.transforms as mtransforms
import matplotlib_rs as rs
import matplotlib_rs.pyplot as rplt
from matplotlib_rs.axes import _base_rs

RC = Path(__file__).resolve().parents[1] / "mplrc/matplotlibrc"

# (where the clip box is (see `kind`), figure size in inches at 100 dpi,
# setup (see `figure`), whether layouts create the artists)
CASES = [
    ("equal", (6.4, 4.8), None, False),
    ("inside", (6.31, 7.87), None, False),  # (an upper side an ulp below)
    ("inside", (4.98, 5.14), None, False),
    ("outside", (6.79, 3.6), None, False),  # (an ulp above: in the patch's box)
    ("outside", (4.14, 7.45), None, False),
    ("outside", (6.79, 3.6), "no patch", True),
    ("outside", (4.14, 7.45), "twinx", True),  # (the patch of a twin is hidden)
    ("inside", (6.31, 7.87), "no patch", False),
    ("inside", (4.98, 5.14), "twinx", False),
    ("equal", (6.4, 4.8), "no patch", False),
    ("inside", (6.93, 4.44), "edge", True),  # (a zero side: a -0.0 could count)
]


def plots(ax):
    rng = np.random.default_rng(5)
    ax.plot(rng.normal(size=(30, 40)).cumsum(axis=0), lw=3)
    ax.bar(np.arange(200) / 7, rng.uniform(1, 9, 200))
    ax.boxplot(rng.normal(size=(100, 20)), positions=np.arange(20) * 1.4)
    ax.set_ylim(-5, 12)  # (lines and bars go beyond the Axes)


def figure(module, pyplot, size, setup, plot=plots):
    module.rc_file(RC)
    fig, ax = pyplot.subplots(figsize=size, dpi=100)
    if setup == "twinx":
        ax = ax.twinx()
    elif setup == "no patch":
        ax.patch.set_visible(False)
    elif setup == "edge":
        ax.set_position([0, 0.1, 0.9, 0.8])
    plot(ax)
    return fig, ax


def created(ax):
    """The number of slots of the artists not created yet whose artists
    are created, and the number of slots (see `_Pending.made`)."""
    pending = _base_rs._pending_children(ax)
    return (sum(m is not None for p in pending for m in p.made),
            sum(len(p.made) for p in pending))


def kind(size, setup):
    """Where the Axes clip box of Matplotlib is."""
    fig, ax = figure(mpl, mplt, size, setup, plot=lambda ax: None)
    line, = ax.plot([0, 1])
    clip, box = line.get_clip_box().extents, ax.bbox.extents
    mplt.close(fig)
    if (clip == box).all():
        return "equal"
    return "inside" if (clip[:2] >= box[:2]).all() and (clip[2:] <= box[2:]).all() else "outside"


def saved(fig, **kwargs):
    buf = io.BytesIO()
    fig.savefig(buf, format="rgba", **kwargs)
    return buf.getvalue()


def both():
    return ((rs, rplt), (mpl, mplt))


class LazyLayoutTests(unittest.TestCase):
    def test_cases(self):
        for name, size, setup, _ in CASES:
            self.assertEqual(kind(size, setup), name, (size, setup))

    def test_layouts(self):
        # created by the layouts that need them only
        for name, size, setup, creates in CASES:
            layouts = ("tight", "constrained", "bbox_inches", None) if setup is None else (
                "tight", "bbox_inches")
            for layout in layouts:
                with self.subTest(size=size, setup=setup, layout=layout):
                    out = []
                    for module, pyplot in both():
                        fig, ax = figure(module, pyplot, size, setup)
                        if module is rs:
                            made, slots = created(ax)
                            self.assertEqual(made, 0)
                            self.assertGreater(slots, 10)
                        if layout == "tight":
                            fig.tight_layout()
                        elif layout == "constrained":
                            fig.set_layout_engine("constrained")
                        kwargs = {"bbox_inches": "tight"} if layout == "bbox_inches" else {}
                        out.append(saved(fig, **kwargs))
                        if layout == "bbox_inches":
                            out.append(saved(fig, dpi=72, bbox_inches="tight"))
                        if module is rs:
                            made = created(ax)[0]
                        pyplot.close(fig)
                    self.assertEqual(out[:len(out) // 2], out[len(out) // 2:])
                    self.assertEqual(made, slots if creates and layout else 0)

    def test_tight_boxes(self):
        # Without the axes, the Axes box is the side of the union where the
        # clip box goes beyond it (by an ulp: the box of the patch, or the
        # lines that go beyond)
        for name, size, setup, _ in CASES:
            with self.subTest(size=size, setup=setup):
                boxes = []
                for module, pyplot in both():
                    fig, ax = figure(module, pyplot, size, setup)
                    for a in fig.axes:
                        a.set_axis_off()
                    boxes.append((ax.get_tightbbox().extents.tolist(),
                                  fig.get_tightbbox().extents.tolist(),
                                  ax.bbox.extents.tolist()))
                    pyplot.close(fig)
                self.assertEqual(boxes[0], boxes[1])
                tight, _, box = boxes[1]
                self.assertEqual(tight != box, name == "outside")

    def test_default_bbox_extra_artists(self):
        # those of Matplotlib, created
        for name, size, setup, _ in CASES:
            with self.subTest(size=size, setup=setup):
                lists = []
                for module, pyplot in both():
                    fig, ax = figure(module, pyplot, size, setup)
                    lists.append([[type(a).__name__ for a in artists] for artists in (
                        ax.get_default_bbox_extra_artists(),
                        fig.get_default_bbox_extra_artists())])
                    if module is rs:
                        made, slots = created(ax)
                        self.assertTrue(all(a in ax.get_children() for a in
                                            ax.get_default_bbox_extra_artists()))
                    pyplot.close(fig)
                self.assertEqual(lists[0], lists[1])
                self.assertEqual(made, 0 if name == "equal" else slots)
                self.assertGreater(len(lists[0][0]), 300 if name != "equal" else 0)

    def test_moved_axes(self):
        # the boxes are compared when a layout needs them, not when the
        # artists are added
        moves = {
            "outside size": lambda fig, ax: fig.set_size_inches(6.79, 3.6),
            "inside size": lambda fig, ax: fig.set_size_inches(6.31, 7.87),
            "position": lambda fig, ax: ax.set_position([0.1, 0.1, 0.8, 0.83]),
            "save dpi": None,
        }
        for setup in (None, "no patch"):
            for name, move in moves.items():
                with self.subTest(name, setup=setup):
                    out = []
                    for module, pyplot in both():
                        fig, ax = figure(module, pyplot, (6.4, 4.8), setup)
                        if move is not None:
                            move(fig, ax)
                        out.append(saved(fig, bbox_inches="tight"))
                        for dpi in (60, 150, 160):
                            out.append(saved(fig, dpi=dpi, bbox_inches="tight"))
                        ax.set_axis_off()
                        out.append(ax.get_tightbbox().extents.tolist())
                        fig.tight_layout()
                        out.append(saved(fig))
                        pyplot.close(fig)
                    self.assertEqual(out[:len(out) // 2], out[len(out) // 2:])

    def test_union_rule(self):
        def box(x0, y0, x1, y1):
            return mtransforms.Bbox([[x0, y0], [x1, y1]])

        outer = box(10.0, 20.0, 300.0, 400.0)
        up = math.nextafter(300.0, math.inf)
        down = math.nextafter(300.0, 0)
        for inner, inside in [
                (box(10.0, 20.0, 300.0, 400.0), True),
                (box(10.0, 20.0, down, 400.0), True),
                (box(10.0, 20.0, up, 400.0), False),
                (box(math.nextafter(10.0, 0), 20.0, 300.0, 400.0), False),
                (box(300.0, 400.0, 10.0, 20.0), True),  # (inverted)
                (box(10.0, 20.0, 300.0, float("nan")), False)]:
            self.assertIs(_base_rs._inside_for_union(inner, outer), inside, inner)
        # (a zero on both sides: the union of -0.0 and 0.0 may give either)
        self.assertIs(_base_rs._inside_for_union(box(0.0, 0.0, 300.0, 400.0),
                                                 box(0.0, 0.0, 300.0, 400.0)), False)
        self.assertIs(_base_rs._inside_for_union(box(1e-300, 0.5, 300.0, 400.0),
                                                 box(0.0, 0.0, 300.0, 400.0)), True)
        # (a box with neither width nor height is not in the union)
        self.assertIs(_base_rs._inside_for_union(box(5.0, 5.0, 5.0, 5.0),
                                                 box(5.0, 5.0, 5.0, 5.0)), False)
        self.assertIs(_base_rs._inside_for_union(
            box(10.0, 20.0, 300.0, 400.0), box(10.0, 20.0, 300.0, float("inf"))), False)

    def test_known_union(self):
        # the Axes box, and the box of its patch when the union has it
        fig, ax = rplt.subplots(figsize=(6.79, 3.6), dpi=100)
        line, = ax.plot([0, 1])
        known = _base_rs._known_union(ax, None).extents.tolist()
        self.assertEqual(known, line.get_clip_box().extents.tolist())
        self.assertNotEqual(known, ax.bbox.extents.tolist())
        for hide in (lambda: ax.patch.set_visible(False), lambda: ax.patch.set_in_layout(False)):
            hide()
            self.assertEqual(_base_rs._known_union(ax, None).extents.tolist(),
                             ax.bbox.extents.tolist())
        ax.set_position([0.5, 0.5, 0, 0])
        self.assertIsNone(_base_rs._known_union(ax, None))
        rplt.close(fig)


if __name__ == "__main__":
    unittest.main()
