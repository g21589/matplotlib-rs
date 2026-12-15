"""`Axes.hist`'s Rust counting (axes/_hist.py) gives numpy.histogram's results,
and `Axes.hexbin`'s Rust binning gives the hexagons of its NumPy code."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from matplotlib_rs.axes import _hist


def datasets(rng):
    n = 200_000
    edges = np.linspace(-3, 3, 101)
    yield "normal", rng.normal(size=n)
    yield "on edges", rng.choice(edges, n)
    yield "on edges and neighbours", np.concatenate(
        [edges, np.nextafter(edges, np.inf), np.nextafter(edges, -np.inf)] * 700)
    yield "ties", np.round(rng.normal(size=n), 1)
    yield "integers", rng.integers(-50, 50, n).astype(float)
    yield "constant", np.full(n, 3.25)
    yield "nan and inf", np.where(rng.random(n) < 0.05, np.nan, rng.normal(size=n))
    yield "tiny range", 1 + rng.random(n) * 1e-12
    yield "huge range", rng.normal(size=n) * 1e300
    yield "subnormal", rng.random(n) * 5e-324 * 1000
    yield "non-contiguous", rng.normal(size=(n, 2))[:, 1]
    yield "2d", rng.normal(size=(500, 400))


class HistogramTests(unittest.TestCase):
    def assert_same(self, a, **kwargs):
        try:
            expected = np.histogram(a, **kwargs)
        except Exception as e:
            with self.assertRaises(type(e)):
                _hist.histogram(a, **kwargs)
            return
        actual = _hist.histogram(a, **kwargs)
        np.testing.assert_array_equal(actual[0], expected[0])
        self.assertEqual(actual[0].dtype, expected[0].dtype)
        np.testing.assert_array_equal(actual[1], expected[1])

    def test_same_counts(self):
        rng = np.random.default_rng(7)
        finite = None
        for name, a in datasets(rng):
            finite = a[np.isfinite(a)]
            lo, hi = (finite.min(), finite.max()) if finite.size else (0, 1)
            options = [{"bins": 10}, {"bins": 1}, {"bins": 200}, {"bins": 10_000},
                       {"bins": 7, "range": (lo, hi)}, {"bins": 33, "range": (-1.0, 0.5)},
                       {"bins": 50, "range": (np.float64(lo) - 1, np.float64(hi) / 3)},
                       {"bins": np.sort(rng.normal(size=40))},
                       {"bins": np.array([-np.inf, -1, 0, 0, 0.5, 1, np.inf])},
                       {"bins": np.linspace(lo, hi, 64)},
                       {"bins": "auto"}]
            for opts in options:
                with self.subTest(name, **{k: str(v)[:40] for k, v in opts.items()}):
                    self.assert_same(a, **opts)

    def test_fallbacks(self):
        rng = np.random.default_rng(8)
        a = rng.normal(size=100_000)
        self.assert_same(a, bins=20, weights=rng.random(a.size))
        self.assert_same(a, bins=20, density=True)
        self.assert_same(a.astype(np.float32), bins=20)
        self.assert_same(a, bins=20, range=(0, 1))
        self.assert_same(a, bins=[3, 2, 1])
        self.assert_same(a, bins=0)


class Histogram2dTests(unittest.TestCase):
    def assert_same(self, x, y, **kwargs):
        try:
            expected = np.histogram2d(x, y, **kwargs)
        except Exception as e:
            with self.assertRaises(type(e)):
                _hist.histogram2d(x, y, **kwargs)
            return
        actual = _hist.histogram2d(x, y, **kwargs)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.dtype, b.dtype)
            self.assertEqual(a.shape, b.shape)

    def test_same_counts(self):
        rng = np.random.default_rng(9)
        n = 150_000
        grid = np.linspace(-2, 2, 21)
        data = {
            "normal": rng.normal(size=(2, n)),
            "on edges": rng.choice(grid, (2, n)),
            "edge neighbours": np.stack([np.concatenate([grid, np.nextafter(grid, 9), np.nextafter(grid, -9)] * 2400)] * 2),
            "nan and inf": np.where(rng.random((2, n)) < 0.03, np.nan, rng.normal(size=(2, n))),
            "integers": rng.integers(-20, 20, (2, n)).astype(float),
            "constant": np.full((2, n), 1.5),
        }
        used = 0
        original = _hist._mplrs.histogram2d_counts

        def spy(*args):
            nonlocal used
            used += 1
            return original(*args)

        _hist._mplrs = type("M", (), {"histogram2d_counts": staticmethod(spy)})
        try:
            for name, (x, y) in data.items():
                for opts in [{}, {"bins": 1}, {"bins": 500}, {"bins": (30, 7)},
                             {"bins": 20, "range": [(-1, 1), (-0.5, 2.0)]},
                             {"bins": 20, "range": [None, (0, 1)]},
                             {"bins": [np.sort(rng.normal(size=30)), 12]},
                             {"bins": grid},
                             {"bins": np.array([-np.inf, -1, 0, 0, 1, np.inf])},
                             {"bins": 0}, {"bins": 2.5}, {"bins": [3, 2, 1]},
                             {"bins": 10, "range": [(1, 0), None]}]:
                    with self.subTest(name, **{k: str(v)[:30] for k, v in opts.items()}):
                        self.assert_same(x, y, **opts)
        finally:
            _hist._mplrs = __import__("matplotlib_rs")._mplrs
        self.assertGreater(used, 40)

    def test_fallbacks(self):
        rng = np.random.default_rng(10)
        x, y = rng.normal(size=(2, 100_000))
        self.assert_same(x, y, weights=rng.random(x.size))
        self.assert_same(x, y, density=True)
        self.assert_same(x.astype(np.float32), y)
        self.assert_same(x, y[:-1])
        self.assert_same(list(x[:10]), list(y[:10]))


def hexbin_reference(tx, ty, xmin, ymin, sx, sy, nx1, ny1, nx2, ny2):
    """(bdist, i1, i2) as Matplotlib 3.11's ``Axes.hexbin`` computes them."""
    ix = (tx - xmin) / sx
    iy = (ty - ymin) / sy
    ix1 = np.round(ix).astype(int)
    iy1 = np.round(iy).astype(int)
    ix2 = np.floor(ix).astype(int)
    iy2 = np.floor(iy).astype(int)
    i1 = np.where((0 <= ix1) & (ix1 < nx1) & (0 <= iy1) & (iy1 < ny1),
                  ix1 * ny1 + iy1 + 1, 0)
    i2 = np.where((0 <= ix2) & (ix2 < nx2) & (0 <= iy2) & (iy2 < ny2),
                  ix2 * ny2 + iy2 + 1, 0)
    d1 = (ix - ix1) ** 2 + 3.0 * (iy - iy1) ** 2
    d2 = (ix - ix2 - 0.5) ** 2 + 3.0 * (iy - iy2 - 0.5) ** 2
    return d1 < d2, i1, i2


class HexbinTests(unittest.TestCase):
    @np.errstate(invalid="ignore")
    def test_same_bins(self):
        from matplotlib_rs import _mplrs
        rng = np.random.default_rng(11)
        n = 300_000  # (counted in parallel)
        lattice = np.arange(-4, 13) * 0.5
        data = {
            "normal": rng.normal(size=(2, n)),
            "on the lattices": rng.choice(lattice, (2, n)),
            "lattice neighbours": np.stack([np.concatenate(
                [lattice, np.nextafter(lattice, 99), np.nextafter(lattice, -99)] * 2000)] * 2),
            "nan and inf": np.where(rng.random((2, n)) < 0.03,
                                    rng.choice([np.nan, np.inf, -np.inf], (2, n)),
                                    rng.normal(size=(2, n))),
            "huge": rng.normal(size=(2, n)) * 1e30,
            "few": rng.normal(size=(2, 7)),
            "none": np.zeros((2, 0)),
        }
        grids = [(-3.0, -3.0, 0.2, 0.35, 31, 18, 30, 17), (0.0, 0.0, 0.5, 0.5, 11, 11, 10, 10),
                 (-1.0, 0.5, 1e-3, 2.0, 3, 1, 2, 0), (-2.5, -2.0, 5.0, 4.0, 2, 2, 1, 1)]
        for name, (x, y) in data.items():
            for grid in grids:
                with self.subTest(name, grid=grid):
                    nx1, ny1, nx2, ny2 = grid[4:]
                    bdist, i1, i2 = hexbin_reference(x, y, *grid)
                    # (Points outside go to bin 0 of either lattice, both
                    # dropped; which one is platform-dependent in NumPy for
                    # positions out of the range of int64.)
                    outside = 1 + nx1 * ny1
                    flat = _mplrs.hexbin_bins(x, y, *grid, False)
                    expected = np.where(bdist, i1, outside + i2)
                    np.testing.assert_array_equal(np.where(flat == outside, 0, flat),
                                                  np.where(expected == outside, 0, expected))
                    counts1 = np.bincount(i1[bdist], minlength=1 + nx1 * ny1)[1:]
                    counts2 = np.bincount(i2[~bdist], minlength=1 + nx2 * ny2)[1:]
                    accum = _mplrs.hexbin_bins(x, y, *grid, True)
                    self.assertEqual(accum.dtype, np.float64)
                    np.testing.assert_array_equal(
                        accum, np.concatenate([counts1, counts2]).astype(float))


if __name__ == "__main__":
    unittest.main()
