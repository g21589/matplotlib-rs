"""Two-PNG reports, native batches and the corresponding editable artists."""

import io
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests/bench")]

import matplotlib_rs as mpl
import matplotlib_rs.pyplot as plt
from bxp_report import KEYS, example, via_axes
from matplotlib_rs import _bxp_report, _mplrs
from matplotlib_rs.bxp_report import Unsupported, render


def pixels(png):
    return plt.imread(io.BytesIO(png), format="png")


class BoxReportTests(unittest.TestCase):
    def test_against_editable_figure(self):
        for n in (1, 16, 31, 1024, 1025, 4097):
            with self.subTest(n=n):
                boxes, points = example(n, 800 + n)
                expected = via_axes(boxes, points)
                self.assertEqual(set(expected), {"chart_with_spec", "chart_without_spec"})
                self.assertEqual(render(boxes, points), expected)
                fast = render(boxes, points, png="fast")
                for name, png in expected.items():
                    rgba = pixels(png)
                    self.assertEqual(rgba.shape, (400, 1600, 4))
                    np.testing.assert_array_equal(pixels(fast[name]), rgba)

    def test_median_snapping(self):
        # The dense algorithm examines at most one candidate per pixel.
        for n in (1, 2, 3, 1379, 1382, 1383, 9157, 100000, 1000003):
            width = _bxp_report.X1 - _bxp_report.X0
            sx, tx = width * (1 / n), _bxp_report.X0 + width * (-0.5 / n)
            index, left, lengths = _bxp_report.visible_medians(n, sx, tx)
            x = np.arange(1, n + 1)
            half = np.clip(0.15 * (n - 1), 0.15, 0.5) / 2
            a = np.floor((x - half) * sx + tx + 0.5)
            b = np.floor((x + half) * sx + tx + 0.5)
            np.testing.assert_array_equal(index, np.flatnonzero(a != b))
            np.testing.assert_array_equal(left, a[index])
            np.testing.assert_array_equal(lengths, b[index] - a[index])

    def test_optional_lines_and_grouping(self):
        n = 480
        boxes, points = example(n, 32)
        base = {k: boxes[k] for k in KEYS}
        plain = render(base, points)
        self.assertEqual(plain["chart_without_spec"], plain["chart_with_spec"])
        groups = np.arange(n) // 20
        labels = [f"B{i}\nS{i // 10}" for i in range(n)]
        base.update(
            section=np.where(groups < 12, "West", "East"),
            block=groups,
            segment=np.arange(n) // 4,
            highlight=(groups == 2),
            series=(groups, groups % 2),
            label=labels,
            upper_spec=4.5,
            upper_band=np.where(groups % 2, 2.5, 2.7),
        )
        first = render(base, points)
        self.assertNotEqual(first["chart_with_spec"], first["chart_without_spec"])
        self.assertEqual(first, render(dict(base, label=labels.__getitem__), points))
        # The input arrays can be modified between calls. Broken paths and
        # repeated groups must not be collapsed into one horizontal line.
        base["upper_band"][::4] = np.nan
        base["series"] = groups % 3
        second = render(base, points)
        self.assertNotEqual(first["chart_without_spec"], second["chart_without_spec"])
        self.assertEqual(second, render(base, points))

    def test_validation(self):
        boxes, points = example(4, 34)
        for changed in [
            dict(q1=[0.0]),
            dict(whishi=[np.nan] * 4),
            dict(med=[-999.0] * 4),
            dict(q3=np.ones((4, 1))),
            dict(color=256),
            dict(color=-1),
            dict(color=0.1),
            dict(label=["A"]),
            dict(upper_spec=np.inf),
        ]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                render(dict(boxes, **changed), points)
        with self.assertRaises(ValueError):
            render(boxes, points, png="bad")
        with self.assertRaises(ValueError):
            render({}, points)
        with self.assertRaises(Unsupported):
            render(boxes, {"value": []})
        with self.assertRaises(Unsupported):
            render(dict(boxes, section="two\nlines"), points)

    def test_reentrant(self):
        scenes = [example(n, 25) for n in (3, 55, 497, 2056)]
        expected = [render(*scene) for scene in scenes]
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(render, *scene) for scene in scenes * 3]
            for i, job in enumerate(jobs):
                self.assertEqual(job.result(), expected[i % len(scenes)])


class NativeBoxTests(unittest.TestCase):
    def test_rejection_never_changes_buffer(self):
        r = _mplrs.RendererAgg(40, 40, 80.0)
        args = [np.array([v, v + 2.0]) for v in (10.0, 15.0, 18.0, 23.0)]
        args.extend(
            [
                np.array([0, 1], np.uint8),
                [(1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)],
                (0.0, 0.0, 0.0, 1.0),
                0.5,
                1.0,
                (2.0, 2.0, 38.0, 38.0),
                np.diag([12.0, 1.0, 1.0]),
            ]
        )
        blank = r.buffer_rgba().copy()
        self.assertFalse(r.draw_vertical_bxp(*args))  # transparent background
        np.testing.assert_array_equal(blank, r.buffer_rgba())
        image = np.random.default_rng(44).integers(0, 256, (40, 40, 4), np.uint8)
        image[..., 3] = 255
        r.draw_image({}, 0.0, 0.0, image)
        original = r.buffer_rgba().copy()
        invalid = [
            (0, np.array([10.0, np.nan])),
            (1, np.array([15.0])),
            (2, np.array([18.0, 16.0])),
            (3, np.array([23.0, 39.0])),
            (4, np.array([0, 4], np.uint8)),
            (5, [(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 1.0, 0.5)]),
            (6, (0.0, 0.0, 0.0, 0.25)),
            (7, -1.0),
            (8, 2.0),
            (9, (1.0, 1.0, 24.0, 38.0)),
            (9, (2.0, 4.0, 38.0, 20.0)),
            (10, np.array([[12.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        ]
        for k, value in invalid:
            altered = args.copy()
            altered[k] = value
            self.assertFalse(r.draw_vertical_bxp(*altered))
            np.testing.assert_array_equal(original, r.buffer_rgba())
        self.assertTrue(r.draw_vertical_bxp(*args))
        self.assertFalse(np.array_equal(original, r.buffer_rgba()))

    def test_lazy_against_eager(self):
        n = 303
        boxes, _ = example(n, 551)
        stats = [dict(zip(KEYS, row)) for row in zip(*(boxes[k] for k in KEYS))]

        def draw(lazy, dpi, opts):
            with patch.dict(os.environ, MPLRS_LAZY=lazy):
                fig, ax = plt.subplots(figsize=(8, 3), dpi=dpi)
                try:
                    ax.set(xlim=(0.5, n + 0.5), ylim=(-4, 4))
                    ax.axhline(1.0, color="red", zorder=2)
                    artists = ax.bxp(
                        stats,
                        patch_artist=True,
                        showfliers=False,
                        showcaps=False,
                        manage_ticks=False,
                        **opts,
                    )
                    ax.axhline(-1.0, color="green", zorder=2)
                    fig.canvas.draw()
                    before = np.asarray(fig.canvas.buffer_rgba()).copy()
                    artists["boxes"][n // 2].set_color("purple")
                    artists["medians"][0].set_linewidth(4.0)
                    fig.canvas.draw()
                    return before, np.asarray(fig.canvas.buffer_rgba()).copy()
                finally:
                    plt.close(fig)

        for dpi, opts in [
            (80, {}),
            (96, {"boxprops": {"facecolor": "C1", "edgecolor": "C2"}}),
            (100, {"widths": 0.75}),
            (90, {"boxprops": {"alpha": 0.6}}),
            (80, {"whiskerprops": {"linestyle": "--"}}),
            (128, {}),
            (80, {"widths": np.linspace(0.15, 0.9, n)}),
        ]:
            with self.subTest(dpi=dpi, options=opts):
                expected = draw("0", dpi, opts)
                actual = draw("1", dpi, opts)
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    mpl.use("Agg")
    unittest.main()
