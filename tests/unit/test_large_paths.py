"""Large shapes must give the same pixels as ordinary Matplotlib paths."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib as mpl
import matplotlib.pyplot as mplt
import matplotlib_rs as rs
import matplotlib_rs.pyplot as rplt
from matplotlib_rs.collections import LineCollection

RC = Path(__file__).resolve().parents[1] / "mplrc/matplotlibrc"


class LargePathsTest(unittest.TestCase):
    def compare(self, plot):
        images = []
        for module, plt in [(mpl, mplt), (rs, rplt)]:
            with module.rc_context(fname=RC):
                fig, ax = plt.subplots(figsize=(4, 3), dpi=80)
                try:
                    plot(ax)
                    fig.canvas.draw()
                    images.append(np.asarray(fig.canvas.buffer_rgba()).copy())
                finally:
                    plt.close(fig)
        np.testing.assert_array_equal(*images)

    def test_lines_and_fills(self):
        x = np.linspace(0, 10, 5000)
        y = np.sin(x * 8)
        for mode in ("full", "clipped", "nonfinite", "snapped"):
            with self.subTest(mode=mode):
                def plot(ax):
                    v = y.copy()
                    if mode == "nonfinite":
                        v[2090:2110] = np.nan
                    if mode == "clipped":
                        ax.set(xlim=(2, 5), ylim=(-.8, .8))
                    snap = mode == "snapped"
                    ax.fill_between(x, v, v + .3, alpha=.4, snap=snap)
                    ax.step(x, v, where="mid", snap=snap, lw=.6)
                    ax.plot(x, v - .3, "--", snap=snap)
                self.compare(plot)

    @staticmethod
    def contourf(ax, mode):
        t = np.linspace(-3, 3, 160)
        x, y = np.meshgrid(t, t)
        z = np.sin(3 * x) * np.cos(2 * y)
        z += .1 * np.random.default_rng(1).normal(size=z.shape)
        kwargs = {
            "default": {}, "antialiased": {"antialiased": True},
            "alpha": {"alpha": .5}, "hatched": {"hatches": ["/", None, "x"]},
            "edges": {}, "zoomed": {}, "clip path": {}, "masked": {},
        }[mode]
        if mode == "masked":
            z = np.ma.masked_greater(z, .8)
        cs = ax.contourf(x, y, z, levels=9, **kwargs)
        if mode == "edges":
            cs.set(edgecolor="k", linewidth=.4)
        if mode == "zoomed":
            ax.set(xlim=(-.7, 1.1), ylim=(-1.2, .3))
        if mode == "clip path":
            # (a patch of the implementation the Axes belongs to)
            patch = type(ax.patch)((-2, -2), 4, 3, angle=20, transform=ax.transData)
            cs.set_clip_path(patch)

    CONTOURF = ("default", "antialiased", "alpha", "hatched", "edges",
                "zoomed", "clip path", "masked")

    def test_filled_contours(self):
        # A few long paths: rasterized on several threads.
        for mode in self.CONTOURF:
            with self.subTest(mode=mode):
                self.compare(lambda ax: self.contourf(ax, mode))

    def test_filled_contours_on_any_number_of_threads(self):
        code = (
            "import sys, hashlib; sys.path.insert(0, sys.argv[1]);"
            "from test_large_paths import LargePathsTest as T, rplt;\n"
            "for mode in T.CONTOURF:\n"
            "    fig, ax = rplt.subplots(figsize=(4, 3), dpi=80)\n"
            "    T.contourf(ax, mode)\n"
            "    fig.canvas.draw()\n"
            "    print(mode, hashlib.sha256(fig.canvas.buffer_rgba()).hexdigest())\n")
        outputs = {
            subprocess.run([sys.executable, "-c", code, str(Path(__file__).parent)],
                           capture_output=True, text=True, check=True,
                           env={**os.environ, "MPLRS_THREADS": t}).stdout
            for t in ("1", "2", "3", "8")}
        self.assertEqual(len(outputs), 1, outputs)

    def test_packed_and_fallback(self):
        x = np.linspace(1, 10, 800)
        y = np.ma.masked_where(np.arange(len(x)) % 11 == 1, np.sin(x))
        for mode in ("packed", "log", "gap", "horizontal", "edited"):
            with self.subTest(mode=mode):
                def plot(ax):
                    if mode == "log":
                        ax.set_xscale("log")
                    func = ax.hlines if mode == "horizontal" else ax.vlines
                    lines = func(x, 0, y, colors=["red", "blue"], alpha=.5,
                                 linestyles=["dotted", "dashed"])
                    if mode == "gap":
                        lines.set_gapcolor("green")
                    if mode == "edited":
                        lines.get_paths()[0].vertices[1] = [4, .8]
                self.compare(plot)

    def test_subpixel_bars(self):
        x = np.arange(640)
        y = np.cos(x * .01)
        for style in ({}, {"snap": False}, {"edgecolor": "red", "linewidth": .2}):
            with self.subTest(style=style):
                def plot(ax):
                    ax.bar(x, y, alpha=.65, **style)
                    ax.invert_xaxis()
                    ax.invert_yaxis()
                self.compare(plot)

    def test_repeated_marker_coverage(self):
        def plot(ax):
            xy = np.arange(2000) % 25
            ax.scatter(xy, xy, s=3, color="#128732")
            ax.scatter(xy, xy + .1, s=3, color="#128732", alpha=.5)
            ax.scatter(xy, xy - .1, s=2, color="#ff6132", alpha=.5)
        self.compare(plot)

    def test_path_access_and_replacement(self):
        data = np.arange(1200., dtype=float).reshape(300, 2, 2)
        lines = LineCollection(data)
        self.assertIsInstance(lines._paths, np.ndarray)
        paths = lines.get_paths()
        self.assertIsInstance(paths, list)
        self.assertIs(paths, lines.get_paths())
        self.assertFalse(paths[0].should_simplify)
        paths[0].vertices[0, 1] = -10
        self.assertEqual(lines.get_segments()[0][0, 1], -10)
        lines.set_segments(data[:2])
        self.assertEqual(len(lines.get_paths()), 2)
        lines.set_segments(data)
        np.testing.assert_array_equal(lines.get_segments(), data)


if __name__ == "__main__":
    unittest.main()
