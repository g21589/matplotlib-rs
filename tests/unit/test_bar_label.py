"""The labels of ``Axes.bar_label`` copied from the first one (axes/_bar_label.py):
each label has the state of the label ``Axes.annotate`` creates (attribute
by attribute), the labels are independent, the figures are those of
Matplotlib, and errors leave the same labels as the loop of annotate calls."""
from numbers import Number
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib as mpl
import matplotlib.pyplot as mplt
import matplotlib_rs as rs
import matplotlib_rs.pyplot as rplt
import matplotlib.patheffects  # noqa: F401 (see cases)
from matplotlib_rs import _mplrs, artist as rartist, text as rtext, transforms as rtransforms
import matplotlib_rs.patheffects  # noqa: F401
from matplotlib_rs.axes import _axes as raxes, _bar_label

RC = Path(__file__).resolve().parents[1] / "mplrc/matplotlibrc"
N = 24


def heights():
    rng = np.random.default_rng(11)
    h = rng.normal(2, 3, N)
    h[5] = np.nan
    h[7] = 0.0
    h[8] = -0.0
    return h


def cases():
    h = heights()
    x = np.arange(N)
    err = np.abs(h) / 4
    err[5] = 0.5
    fp = dict(family="DejaVu Sans", size=6, weight="bold")

    def path_effects(ax):
        # (of the library of *ax*)
        pe = sys.modules[type(ax).__module__.split(".")[0] + ".patheffects"]
        return [pe.withStroke(linewidth=2, foreground="w")]

    return {
        "edge": lambda ax: ax.bar_label(ax.bar(x, h), fmt="%.1f", fontsize=5),
        "center": lambda ax: ax.bar_label(ax.bar(x, h), label_type="center", fontsize=4,
                                          color="w"),
        "barh": lambda ax: ax.bar_label(ax.barh(x, h), fmt="{:.2f}", padding=2),
        "barh center": lambda ax: ax.bar_label(ax.barh(x, h, left=1), label_type="center",
                                               rotation=90),
        "inverted": lambda ax: (ax.invert_yaxis(), ax.bar_label(ax.bar(x, h), padding=3)),
        "inverted barh": lambda ax: (ax.invert_xaxis(),
                                     ax.bar_label(ax.barh(x, h), padding=-1.5)),
        "padding array": lambda ax: ax.bar_label(ax.bar(x, h), padding=np.linspace(0, 6, N)),
        "padding list": lambda ax: ax.bar_label(ax.barh(x, h), padding=list(range(N))),
        "yerr": lambda ax: ax.bar_label(ax.bar(x, h, yerr=err, capsize=1), fmt="%.0f"),
        "xerr": lambda ax: ax.bar_label(ax.barh(x, h, xerr=err), padding=1),
        "xerr center": lambda ax: ax.bar_label(ax.barh(x, h, xerr=err), label_type="center"),
        "labels": lambda ax: ax.bar_label(
            ax.bar(x, h), labels=[f"#{i}" for i in range(N)], fontweight="bold"),
        "labels mixed": lambda ax: ax.bar_label(
            ax.bar(x, h), labels=[None, 3, "", 2.5, np.float64(1.25)] * 4 + ["a"] * 4),
        "labels short": lambda ax: ax.bar_label(ax.bar(x, h), labels=["one", "two"]),
        "fmt callable": lambda ax: ax.bar_label(ax.bar(x, h), fmt=lambda v: f"{v:+.1f}%"),
        "fmt none": lambda ax: ax.bar_label(ax.bar(x, h), fmt=lambda v: None),
        "styled": lambda ax: ax.bar_label(
            ax.bar(x, h), fmt="%g", size=7, fontfamily="DejaVu Serif", fontstyle="italic",
            alpha=0.6, zorder=0.5, rotation=45, rotation_mode="anchor", label="lbl",
            gid="g", url="u", linespacing=2, snap=False),
        "fontproperties": lambda ax: ax.bar_label(ax.bar(x, h), fontproperties=fp,
                                                  fontsize=5),
        "path effects": lambda ax: ax.bar_label(ax.bar(x, h), path_effects=path_effects(ax)),
        "annotation clip": lambda ax: (ax.set_xlim(3, 12), ax.set_ylim(-1, 3),
                                       ax.bar_label(ax.bar(x, h), annotation_clip=True)),
        "clipped default": lambda ax: (ax.set_xlim(3, 12), ax.set_ylim(-1, 3),
                                       ax.bar_label(ax.bar(x, h))),
        "xycoords": lambda ax: ax.bar_label(ax.bar(x, h), xycoords="axes fraction"),
        "invisible": lambda ax: ax.bar_label(ax.bar(x, h), visible=False),
        "multiline": lambda ax: ax.bar_label(
            ax.bar(x, h), labels=[f"{i}\nbar" for i in range(N)], wrap=True, fontsize=4),
        "two calls": lambda ax: (ax.bar_label(ax.bar(x, h), fontsize=4),
                                 ax.bar_label(ax.bar(x + 0.3, h / 2, width=0.3), padding=4)),
        "log": lambda ax: (ax.set_yscale("log"), ax.bar_label(ax.bar(x, np.abs(h) + 1))),
        "dates": lambda ax: ax.bar_label(
            ax.bar(np.arange("2024-01", "2026-01", dtype="datetime64[M]")[:N], h, width=20)),
        "categories": lambda ax: ax.bar_label(ax.bar([f"c{i}" for i in range(N)], h)),
        # these use annotate for each label (see _bar_label._PROPS)
        "bbox": lambda ax: ax.bar_label(ax.bar(x, h), bbox=dict(fc="y", pad=1)),
        "clip_on": lambda ax: ax.bar_label(ax.bar(x, h), clip_on=True),
        "arrowprops": lambda ax: ax.bar_label(ax.bar(x, h), arrowprops=dict(arrowstyle="-")),
        "few bars": lambda ax: ax.bar_label(ax.bar(x[:5], h[:5])),
    }


COPIED = {"bbox": False, "clip_on": False, "arrowprops": False, "few bars": False}


def render(module, pyplot, plot):
    module.rc_file(RC)
    fig, ax = pyplot.subplots(figsize=(6, 4), dpi=80)
    plot(ax)
    return fig, ax


def canvas(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def annotations(ax):
    return [a for a in ax._children if isinstance(a, rtext.Annotation)]


class CountAnnotate:
    """Count the calls of Axes.annotate."""

    def __enter__(self):
        self.calls = 0
        orig = raxes.Axes.annotate

        def annotate(ax, *args, **kwargs):
            self.calls += 1
            return orig(ax, *args, **kwargs)

        self.patch = mock.patch.object(raxes.Axes, "annotate", annotate)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()


def same_value(test, k, va, vb, i):
    test.assertIs(type(va), type(vb), (k, i))
    if isinstance(va, (rartist.Artist, rtransforms.TransformNode)):
        # (made for each label by annotate: see COPIED)
        test.assertIsNot(va, vb, (k, i))
    elif isinstance(va, np.ndarray):
        np.testing.assert_array_equal(va, vb)
    elif isinstance(va, list):
        # (of objects made by each figure: path effects)
        test.assertEqual(len(va), len(vb), (k, i))
        for ea, eb in zip(va, vb):
            test.assertIs(type(ea), type(eb), (k, i))
            test.assertEqual(vars(ea), vars(eb), (k, i))
    elif k == "xy" or isinstance(va, tuple):
        test.assertEqual(len(va), len(vb), (k, i))
        for ea, eb in zip(va, vb):
            test.assertIs(type(ea), type(eb), (k, i))
            test.assertTrue(ea == eb or (ea != ea and eb != eb), (k, i, ea, eb))
    else:
        test.assertEqual(va, vb, (k, i))


class BarLabelCopyTests(unittest.TestCase):
    def compare_labels(self, copies, made, ax_copies, ax_made):
        """The labels *copies* have the state of the labels *made* by annotate."""
        self.assertEqual(len(copies), len(made))
        fonts = set()
        transforms = set()
        for i, (a, b) in enumerate(zip(copies, made)):
            self.assertIs(type(a), rtext.Annotation)
            da, db = dict(a.__dict__), dict(b.__dict__)
            # each copy creates its callback registry when first used
            for d in (da, db):
                registry = d.pop("_callbacks", None)
                if registry is not None:
                    self.assertEqual(registry.callbacks, {})
            self.assertEqual(sorted(da), sorted(db))
            for k in da:
                va, vb = da[k], db[k]
                if k == "_h":
                    self.assertIsInstance(va, _mplrs.Text)
                    self.assertIsNot(va, vb)
                elif k == "_fontproperties":
                    self.assertEqual(va, vb)
                    self.assertEqual(va.__dict__, vb.__dict__)
                    fonts.add(id(va))
                elif k == "_transform":
                    self.assertIs(type(va), rtransforms.IdentityTransform)
                    self.assertIs(type(vb), rtransforms.IdentityTransform)
                    transforms.add(id(va))
                elif k == "_xycoords" and callable(va):
                    # (the function of the bar at the same place)
                    self.assertEqual(va.__code__, vb.__code__)
                    ia = ax_copies.patches.index(va.__defaults__[0])
                    ib = ax_made.patches.index(vb.__defaults__[0])
                    self.assertEqual(ia, ib)
                elif k in ("_axes", "_parent_figure", "stale_callback", "_remove_method",
                           "_rs_switch"):
                    continue  # (of the axes of each, checked below)
                else:
                    same_value(self, k, va, vb, (i, k))
            self.assertIs(a.axes, ax_copies)
            self.assertIs(a.get_figure(), ax_copies.get_figure())
            self.assertEqual(a._remove_method, ax_copies._children.remove)
            self.assertIs(a._rs_switch.args[0](), ax_copies)
            self.assertIs(a.stale_callback, b.stale_callback)
        self.assertEqual(len(fonts), len(copies))
        self.assertEqual(len(transforms), len(copies))
        # the labels share the same objects (each label has its own objects
        # where annotate makes them for each label; the identity of numbers
        # and strings does not matter)
        for k in (copies[0].__dict__.keys() if copies else set()) - {"_callbacks", "_rs_switch"}:
            if isinstance(made[0].__dict__[k], (Number, str, np.generic)):
                continue
            self.assertEqual([a.__dict__[k] is copies[0].__dict__[k] for a in copies],
                             [b.__dict__[k] is made[0].__dict__[k] for b in made], k)

    def test_same_as_annotate(self):
        for name, plot in cases().items():
            with self.subTest(name):
                with CountAnnotate() as count:
                    fig, ax = render(rs, rplt, plot)
                labels = annotations(ax)
                calls = count.calls
                with mock.patch.object(_bar_label, "MIN_LABELS", 10 ** 9):
                    fig2, ax2 = render(rs, rplt, plot)
                made = annotations(ax2)
                if COPIED.get(name, True):
                    self.assertLess(calls, len(labels))
                else:
                    self.assertEqual(calls, len(labels))
                self.compare_labels(labels, made, ax, ax2)
                self.assertEqual([type(a) for a in ax._children],
                                 [type(a) for a in ax2._children])
                self.assertEqual(ax.texts[:], labels)
                image, image2 = canvas(fig), canvas(fig2)
                rplt.close(fig)
                rplt.close(fig2)
                fig3, ax3 = render(mpl, mplt, plot)
                reference = canvas(fig3)
                mplt.close(fig3)
                np.testing.assert_array_equal(image, image2)
                np.testing.assert_array_equal(image, reference)

    def test_independent(self):
        def plot(ax):
            labels = ax.bar_label(ax.bar(np.arange(N), heights()), fontsize=5,
                                  label_type="center")
            labels[1].set_text("changed")
            labels[2].set_fontsize(9)
            labels[3].xy = (10, 1)
            labels[4].set_color("r")
            labels[5].set_position((4, -4))
            labels[6].set_rotation(30)
            labels[7].set_visible(False)
            labels[8].remove()
            labels[9].set_horizontalalignment("left")
            return labels

        fig, ax = render(rs, rplt, plot)
        labels = annotations(ax)
        self.assertEqual(len(labels), N - 1)
        h = heights()
        self.assertEqual([a.get_text() for a in labels[:3]], [f"{h[0]:g}", "changed", f"{h[2]:g}"])
        self.assertEqual({a.get_fontsize() for i, a in enumerate(labels) if i != 2}, {5.0})
        self.assertEqual(labels[2].get_fontsize(), 9.0)
        image = canvas(fig)
        rplt.close(fig)
        fig, ax = render(mpl, mplt, plot)
        reference = canvas(fig)
        mplt.close(fig)
        np.testing.assert_array_equal(image, reference)

    def test_errors(self):
        def fmt(v):
            if fmt.calls == 12:
                raise RuntimeError("bad value")
            fmt.calls += 1
            return f"{v:.2f}"

        class Bad:
            def __str__(self):
                raise RuntimeError("no text")

        h = heights()
        for name, call in {
            "fmt": lambda ax, bars: ax.bar_label(bars, fmt=fmt),
            "label": lambda ax, bars: ax.bar_label(bars, labels=["a"] * 10 + [Bad()] + ["b"] * 20),
            "too many labels": lambda ax, bars: ax.bar_label(bars, labels=["x"] * (N + 1)),
            "padding": lambda ax, bars: ax.bar_label(bars, padding=[1, 2]),
            "ha": lambda ax, bars: ax.bar_label(bars, ha="left"),
            "unknown": lambda ax, bars: ax.bar_label(bars, fontsiz=3),
        }.items():
            with self.subTest(name):
                results = []
                for limit in (None, 10 ** 9):
                    fmt.calls = 0
                    with mock.patch.object(_bar_label, "MIN_LABELS",
                                           limit or _bar_label.MIN_LABELS):
                        fig, ax = render(rs, rplt, lambda ax: None)
                        bars = ax.bar(np.arange(N), h)
                        with self.assertRaises(Exception) as cm:
                            call(ax, bars)
                        made = annotations(ax)
                        results.append((type(cm.exception), str(cm.exception),
                                        [(a.get_text(), a.xy) for a in made], fig, ax, made))
                (ea, ma, la, figa, axa, madea), (eb, mb, lb, figb, axb, madeb) = results
                self.assertEqual((ea, ma), (eb, mb))
                self.assertEqual(la, lb)
                self.compare_labels(madea, madeb, axa, axb)
                np.testing.assert_array_equal(canvas(figa), canvas(figb))
                rplt.close(figa)
                rplt.close(figb)


if __name__ == "__main__":
    unittest.main()
