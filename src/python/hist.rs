//! The counting loops of `numpy.histogram` for unweighted float64 data.
//!
//! The counts are integers, so the data can be split among threads.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// numpy's equal-bins algorithm (the same for NumPy 1.25 to 2.3): the
/// estimated index `((x - first) / (last - first)) * n` truncated, then
/// corrected by one against the edges.
fn count_uniform(a: &[f64], edges: &[f64], first: f64, last: f64, n: usize, counts: &mut [i64]) {
    let denom = last - first;
    let nf = n as f64;
    let last_bin = n as i64 - 1;
    for &x in a {
        // keep = (a >= first_edge) & (a <= last_edge) (drops NaN)
        if !(x >= first && x <= last) {
            continue;
        }
        let mut i = (((x - first) / denom) * nf) as i64;
        if i == n as i64 {
            i -= 1;
        }
        if x < edges[i as usize] {
            i -= 1;
        }
        if x >= edges[i as usize + 1] && i != last_bin {
            i += 1;
        }
        counts[i as usize] += 1;
    }
}

/// numpy's algorithm for arbitrary edges: per bin, the values below its
/// right edge minus those below its left edge (`searchsorted` of the sorted
/// data, 'right' for the last edge), i.e. edges[i] <= x < edges[i + 1] and
/// edges[-2] <= x <= edges[-1] for the last bin.
fn count_sorted_edges(a: &[f64], edges: &[f64], counts: &mut [i64]) {
    let n = edges.len() - 1;
    let (lo, hi) = (edges[0], edges[n]);
    let inner = &edges[..n];
    for &x in a {
        if !(x >= lo && x <= hi) {
            continue;
        }
        let k = inner.partition_point(|&e| e <= x);
        counts[k - 1] += 1;
    }
}

/// `histogram_counts(a, edges, uniform)`: the counts `numpy.histogram`
/// gives the 1D float64 array *a* for the float64 bin *edges* (which come
/// from numpy), using its equal-bins algorithm when *uniform* is
/// ``(first_edge, last_edge, n_bins)``.
#[pyfunction]
fn histogram_counts<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    edges: PyReadonlyArray1<'py, f64>,
    uniform: Option<(f64, f64, usize)>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let a = a.as_slice()?;
    let edges = edges.as_slice()?.to_vec();
    let n = edges.len().saturating_sub(1);
    if n == 0 || edges.iter().any(|e| e.is_nan()) || uniform.is_some_and(|u| u.2 != n) {
        return Err(PyValueError::new_err("histogram_counts: invalid edges"));
    }
    let count = |chunk: &[f64]| {
        let mut c = vec![0i64; n];
        match uniform {
            Some((first, last, _)) => count_uniform(chunk, &edges, first, last, n, &mut c),
            None => count_sorted_edges(chunk, &edges, &mut c),
        }
        c
    };
    let counts = py.detach(|| {
        let threads = crate::pool::threads();
        if threads < 2 || a.len() < 1 << 18 {
            return count(a);
        }
        sum_counts(threads, a.chunks(a.len().div_ceil(threads)).collect(), n, count)
    });
    Ok(PyArray1::from_vec(py, counts))
}

/// The sum of the counts (*n* bins) `count` gives for each of *pieces*, on
/// *threads* threads.
fn sum_counts<P: Send>(threads: usize, pieces: Vec<P>, n: usize, count: impl Fn(P) -> Vec<i64> + Sync) -> Vec<i64> {
    let total = std::sync::Mutex::new(vec![0i64; n]);
    crate::pool::for_each(threads, pieces, |piece| {
        let c = count(piece);
        for (t, c) in total.lock().unwrap().iter_mut().zip(c) {
            *t += c;
        }
    });
    total.into_inner().unwrap()
}

/// The bin numbers of `numpy.histogramdd` along one axis:
/// `searchsorted(edges, v, side='right')` (values equal to the last edge
/// moved one bin left), where 0 and `edges.len()` are the outliers.
#[inline]
fn histdd_index(edges: &[f64], v: f64) -> usize {
    // (NaN sorts after every edge)
    let mut i = if v.is_nan() { edges.len() } else { edges.partition_point(|&e| e <= v) };
    if v == edges[edges.len() - 1] {
        i -= 1;
    }
    i
}

fn count_2d(x: &[f64], y: &[f64], ex: &[f64], ey: &[f64], counts: &mut [i64]) {
    let (nx, ny) = (ex.len() - 1, ey.len() - 1);
    for (&a, &b) in x.iter().zip(y) {
        let i = histdd_index(ex, a);
        let j = histdd_index(ey, b);
        if (1..=nx).contains(&i) && (1..=ny).contains(&j) {
            counts[(i - 1) * ny + j - 1] += 1;
        }
    }
}

/// `histogram2d_counts(x, y, xedges, yedges)`: the histogram
/// `numpy.histogram2d` computes (with `numpy.histogramdd`) from the 1D float64
/// arrays *x*, *y* and the float64 bin edges (which come from numpy), as a
/// float64 (nx, ny) array.
#[pyfunction]
fn histogram2d_counts<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    xedges: PyReadonlyArray1<'py, f64>,
    yedges: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    let (ex, ey) = (xedges.as_slice()?.to_vec(), yedges.as_slice()?.to_vec());
    if x.len() != y.len() || ex.len() < 2 || ey.len() < 2 || ex.iter().chain(&ey).any(|e| e.is_nan()) {
        return Err(PyValueError::new_err("histogram2d_counts: invalid arguments"));
    }
    let (nx, ny) = (ex.len() - 1, ey.len() - 1);
    let counts = py.detach(|| {
        let count = |(xs, ys): (&[f64], &[f64])| {
            let mut c = vec![0i64; nx * ny];
            count_2d(xs, ys, &ex, &ey, &mut c);
            c
        };
        let threads = crate::pool::threads();
        if threads < 2 || x.len() < 1 << 18 {
            return count((x, y));
        }
        let size = x.len().div_ceil(threads);
        sum_counts(threads, x.chunks(size).zip(y.chunks(size)).collect(), nx * ny, count)
    });
    // (histogramdd: hist.astype(float, casting='safe'))
    let h: Vec<f64> = counts.into_iter().map(|c| c as f64).collect();
    PyArray1::from_vec(py, h).reshape([nx, ny])
}

/// The grid of hexagons of `Axes.hexbin`, which finds the hexagon a point
/// falls in from its position in hexagon index coordinates
/// (``ix = (tx - xmin) / sx``, same for y) as ``bdist``, ``i1`` and ``i2``
/// there: ``(true, i1)`` for a hexagon of the first lattice and
/// ``(false, i2)`` for the second, where index 0 stands for points outside
/// of the grid, which hexbin drops. (For positions out of the range of
/// int64, NumPy's lattice of such a point is platform-dependent; it is
/// outside either way.)
#[derive(Clone, Copy)]
struct HexGrid {
    xmin: f64,
    ymin: f64,
    sx: f64,
    sy: f64,
    nx1: i64,
    ny1: i64,
    nx2: i64,
    ny2: i64,
}

impl HexGrid {
    /// (bdist, i1 or i2) of `hexbin`.
    #[inline]
    fn bin(&self, x: f64, y: f64) -> (bool, usize) {
        let ix = (x - self.xmin) / self.sx;
        let iy = (y - self.ymin) / self.sy;
        // (np.round rounds half to even; the floats are whole numbers, and
        // out of range of the grid when they are out of range of int64)
        let (ix1, iy1) = (ix.round_ties_even(), iy.round_ties_even());
        let (ix2, iy2) = (ix.floor(), iy.floor());
        let inside = |i: f64, n: i64| i >= 0.0 && i < n as f64;
        let d1 = {
            let (a, b) = (ix - ix1, iy - iy1);
            a * a + 3.0 * (b * b)
        };
        let d2 = {
            let (a, b) = (ix - ix2 - 0.5, iy - iy2 - 0.5);
            a * a + 3.0 * (b * b)
        };
        if d1 < d2 {
            let i1 = if inside(ix1, self.nx1) && inside(iy1, self.ny1) {
                (ix1 as i64 * self.ny1 + iy1 as i64 + 1) as usize
            } else {
                0
            };
            (true, i1)
        } else {
            let i2 = if inside(ix2, self.nx2) && inside(iy2, self.ny2) {
                (ix2 as i64 * self.ny2 + iy2 as i64 + 1) as usize
            } else {
                0
            };
            (false, i2)
        }
    }

    /// The index of the bin of (bdist, i) among ``1 + nx1 * ny1`` bins of
    /// the first lattice followed by ``1 + nx2 * ny2`` of the second.
    #[inline]
    fn flat(&self, (first, i): (bool, usize)) -> usize {
        if first { i } else { (1 + self.nx1 * self.ny1) as usize + i }
    }
}

/// `hexbin_bins(tx, ty, xmin, ymin, sx, sy, nx1, ny1, nx2, ny2, counts)`:
/// the hexagons of the points (*tx*, *ty*) as `Axes.hexbin` computes them,
/// as a flat index (see `HexGrid::flat`) per point, or, with *counts*, the
/// number of points per hexagon of the grid as hexbin's float64 ``accum``
/// (``nx1 * ny1`` then ``nx2 * ny2`` values: points outside are dropped).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn hexbin_bins<'py>(
    py: Python<'py>,
    tx: PyReadonlyArray1<'py, f64>,
    ty: PyReadonlyArray1<'py, f64>,
    xmin: f64,
    ymin: f64,
    sx: f64,
    sy: f64,
    nx1: i64,
    ny1: i64,
    nx2: i64,
    ny2: i64,
    counts: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (x, y) = (tx.as_slice()?, ty.as_slice()?);
    if x.len() != y.len() || [nx1, ny1, nx2, ny2].iter().any(|&v| v < 0) {
        return Err(PyValueError::new_err("hexbin_bins: invalid arguments"));
    }
    let grid = HexGrid { xmin, ymin, sx, sy, nx1, ny1, nx2, ny2 };
    let (n1, n2) = ((nx1 * ny1) as usize, (nx2 * ny2) as usize);
    let threads = crate::pool::threads();
    let parallel = threads >= 2 && x.len() >= 1 << 17;
    let size = x.len().div_ceil(threads).max(1);
    if counts {
        let total = 2 + n1 + n2;
        let count = |(xs, ys): (&[f64], &[f64])| {
            let mut c = vec![0i64; total];
            for (&a, &b) in xs.iter().zip(ys) {
                c[grid.flat(grid.bin(a, b))] += 1;
            }
            c
        };
        let c = py.detach(|| {
            if parallel {
                sum_counts(threads, x.chunks(size).zip(y.chunks(size)).collect(), total, count)
            } else {
                count((x, y))
            }
        });
        // (counts1[1:], counts2[1:], as float)
        let accum: Vec<f64> = c[1..1 + n1].iter().chain(&c[2 + n1..]).map(|&v| v as f64).collect();
        return Ok(PyArray1::from_vec(py, accum).into_any());
    }
    let mut out = vec![0i64; x.len()];
    py.detach(|| {
        let fill = |(o, (xs, ys)): (&mut [i64], (&[f64], &[f64]))| {
            for ((o, &a), &b) in o.iter_mut().zip(xs).zip(ys) {
                *o = grid.flat(grid.bin(a, b)) as i64;
            }
        };
        if parallel {
            let pieces = out.chunks_mut(size).zip(x.chunks(size).zip(y.chunks(size))).collect();
            crate::pool::for_each(threads, pieces, fill);
        } else {
            fill((&mut out[..], (x, y)));
        }
    });
    Ok(PyArray1::from_vec(py, out).into_any())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(histogram_counts, m)?)?;
    m.add_function(wrap_pyfunction!(histogram2d_counts, m)?)?;
    m.add_function(wrap_pyfunction!(hexbin_bins, m)?)?;
    Ok(())
}
