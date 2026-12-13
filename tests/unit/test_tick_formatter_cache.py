"""Mass-tick (>=256) formatted-label cache invalidation.

The Rust core caches formatted tick labels across draws for axes with at
least 256 ticks.  Mutating the formatter (or the rcParams formatting
reads live) between draws must update the labels, as in Matplotlib.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib_rs as mpl
import matplotlib_rs.pyplot as plt
import matplotlib_rs.ticker as mticker

N = 300  # above the 256-tick cache threshold


class TickFormatterCacheTest(unittest.TestCase):
    def setUp(self):
        self._rc = {key: mpl.rcParams[key] for key in (
            "axes.unicode_minus", "axes.formatter.min_exponent",
            "axes.formatter.offset_threshold")}
        self.addCleanup(mpl.rcParams.update, self._rc)

    def make(self):
        fig, ax = plt.subplots(figsize=(8, 3), dpi=80)
        self.addCleanup(plt.close, fig)
        ax.plot(np.arange(N), np.arange(N) * 1.0)
        ax.set_xticks(np.arange(-150, 150))
        ax.set_xlim(-150, 149)
        return fig, ax

    def labels(self, fig, ax):
        fig.canvas.draw()
        return [t.get_text() for t in ax.get_xticklabels()]

    def test_unicode_minus_rc(self):
        mpl.rcParams["axes.unicode_minus"] = True
        fig, ax = self.make()
        self.assertEqual(self.labels(fig, ax)[0], "−150")
        mpl.rcParams["axes.unicode_minus"] = False
        self.assertEqual(self.labels(fig, ax)[0], "-150")
        mpl.rcParams["axes.unicode_minus"] = True
        self.assertEqual(self.labels(fig, ax)[0], "−150")

    def test_unicode_minus_rc_external_formatter(self):
        mpl.rcParams["axes.unicode_minus"] = True
        fig, ax = self.make()
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
        self.assertEqual(self.labels(fig, ax)[0], "−150%")
        mpl.rcParams["axes.unicode_minus"] = False
        self.assertEqual(self.labels(fig, ax)[0], "-150%")

    def test_min_exponent_rc_log_formatter(self):
        fig, ax = plt.subplots(figsize=(8, 3), dpi=80)
        self.addCleanup(plt.close, fig)
        ax.set_xscale("log")
        locs = 10 ** np.linspace(-2, 2, N)
        ax.set_xticks(locs)
        ax.set_xlim(locs[0], locs[-1])
        ax.xaxis.set_major_formatter(mticker.LogFormatterMathtext())
        before = self.labels(fig, ax)
        mpl.rcParams["axes.formatter.min_exponent"] = 3
        after = self.labels(fig, ax)
        self.assertNotEqual(before, after)
        self.assertIn("0.01", after[0])

    def test_scalar_formatter_same_object(self):
        fig, ax = self.make()
        before = self.labels(fig, ax)
        ax.xaxis.get_major_formatter().set_useMathText(True)
        after = self.labels(fig, ax)
        self.assertNotEqual(before, after)
        self.assertIn("$", after[0])

    def test_scalar_formatter_offset_threshold(self):
        fig, ax = self.make()
        ax.set_xticks(np.arange(1000000, 1000000 + N))
        ax.set_xlim(1000000, 1000000 + N - 1)
        self.assertEqual(self.labels(fig, ax)[0], "0")
        mpl.rcParams["axes.formatter.offset_threshold"] = 10
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        self.assertEqual(self.labels(fig, ax)[0], "1.000000")

    def test_new_formatter_object(self):
        fig, ax = self.make()
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, p: f"A{x:.0f}"))
        self.assertEqual(self.labels(fig, ax)[0], "A-150")
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, p: f"B{x:.0f}"))
        self.assertEqual(self.labels(fig, ax)[0], "B-150")

    def test_external_formatter_internal_state(self):
        fig, ax = self.make()
        fmt = mticker.PercentFormatter(xmax=100)
        ax.xaxis.set_major_formatter(fmt)
        self.assertTrue(self.labels(fig, ax)[0].endswith("150%"))
        fmt.xmax = 10.0
        self.assertTrue(self.labels(fig, ax)[0].endswith("1500%"))

        fig, ax = self.make()
        fmt = mticker.StrMethodFormatter("{x:.0f}kg")
        ax.xaxis.set_major_formatter(fmt)
        self.assertTrue(self.labels(fig, ax)[0].endswith("150kg"))
        fmt.fmt = "{x:.1f}g"
        self.assertTrue(self.labels(fig, ax)[0].endswith("150.0g"))

    def test_func_formatter_reassigned_and_closure(self):
        fig, ax = self.make()
        fmt = mticker.FuncFormatter(lambda x, p: f"A{x:.0f}")
        ax.xaxis.set_major_formatter(fmt)
        self.assertEqual(self.labels(fig, ax)[0], "A-150")
        fmt.func = lambda x, p: f"B{x:.0f}"
        self.assertEqual(self.labels(fig, ax)[0], "B-150")

        fig, ax = self.make()
        state = {"prefix": "A"}
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, p: f"{state['prefix']}{x:.0f}"))
        self.assertEqual(self.labels(fig, ax)[0], "A-150")
        state["prefix"] = "B"
        self.assertEqual(self.labels(fig, ax)[0], "B-150")

    def test_fixed_formatter_seq_mutation(self):
        fig, ax = self.make()
        fmt = mticker.FixedFormatter([f"a{i}" for i in range(N)])
        ax.xaxis.set_major_formatter(fmt)
        self.assertEqual(self.labels(fig, ax)[0], "a0")
        fmt.seq[0] = "CHANGED"
        self.assertEqual(self.labels(fig, ax)[0], "CHANGED")

    def test_unchanged_labels_stay_cached_and_identical(self):
        # Repeated draws with no change keep producing the same labels
        # and do not re-run an external formatter: the cache is what
        # makes mass-tick warm redraws cheap.  (Count via the class, so
        # the formatter's own state does not change between draws.)
        fig, ax = self.make()
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
        first = self.labels(fig, ax)
        calls = []
        original = mticker.PercentFormatter.format_ticks

        def counting(self, values):
            calls.append(len(values))
            return original(self, values)

        mticker.PercentFormatter.format_ticks = counting
        try:
            second = self.labels(fig, ax)
        finally:
            mticker.PercentFormatter.format_ticks = original
        self.assertEqual(first, second)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
