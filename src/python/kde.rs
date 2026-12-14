//! The arithmetic before the exponential in `GaussianKDE.evaluate` for one
//! dimension.
//!
//! NumPy computes, for data `x` and a point `p`, `diff = x - p`,
//! `tdiff = inv_cov * diff` and `energy = (diff * tdiff) / 2.0`, one array
//! operation at a time.  Each is one correctly rounded IEEE operation per
//! element, and Rust does not fuse them into multiply-adds, so doing them
//! one after the other for each element in a single pass gives the same bits
//! without the temporary arrays.  The negation stays NumPy's (the compiler
//! may turn `-(a / 2.0)` into `a / -2.0`, which gives a NaN the other sign),
//! and so do the exponential and the sums.

use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn energy(data: &[f64], points: &[f64], inv_cov: f64, out: &mut [f64]) {
    for (row, &p) in out.chunks_exact_mut(data.len()).zip(points) {
        for (o, &x) in row.iter_mut().zip(data) {
            let diff = x - p;
            let tdiff = inv_cov * diff;
            *o = (diff * tdiff) / 2.0;
        }
    }
}

/// `kde_energy(data, points, inv_cov, out)`: fill the C-contiguous float64
/// array *out* of shape ``(len(points), len(data))`` with
/// ``((data - p) * (inv_cov * (data - p))) / 2.0`` for each point ``p`` of
/// *points*, as NumPy computes it.
#[pyfunction]
fn kde_energy<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    points: PyReadonlyArray1<'py, f64>,
    inv_cov: f64,
    out: &Bound<'py, PyArray2<f64>>,
) -> PyResult<()> {
    let data = data.as_slice()?;
    let points = points.as_slice()?;
    if out.shape() != [points.len(), data.len()] {
        return Err(PyValueError::new_err("kde_energy: out has the wrong shape"));
    }
    let mut out = out.try_readwrite()?;
    let out = out.as_slice_mut().map_err(|_| PyValueError::new_err("kde_energy: out is not contiguous"))?;
    if data.is_empty() {
        return Ok(());
    }
    py.detach(|| energy(data, points, inv_cov, out));
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kde_energy, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::energy;

    #[test]
    fn matches_separate_operations() {
        // the operations one array at a time, as NumPy does them
        let data = [0.0, -1.5, 3.25e-300, 7.0e150, 1.0 / 3.0, f64::NAN, -f64::NAN, -0.0];
        let points = [0.1, -2.0e-5, 4.0e10, f64::NAN, -f64::NAN];
        let inv_cov = 0.7;
        let mut out = vec![0.0; data.len() * points.len()];
        energy(&data, &points, inv_cov, &mut out);
        for (i, &p) in points.iter().enumerate() {
            let diff: Vec<f64> = data.iter().map(|&x| x - p).collect();
            let tdiff: Vec<f64> = diff.iter().map(|&d| inv_cov * d).collect();
            let prod: Vec<f64> = diff.iter().zip(&tdiff).map(|(a, b)| a * b).collect();
            let energy: Vec<f64> = prod.iter().map(|&e| e / 2.0).collect();
            for (j, e) in energy.iter().enumerate() {
                assert_eq!(e.to_bits(), out[i * data.len() + j].to_bits());
            }
        }
    }
}
