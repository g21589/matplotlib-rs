//! Binding of the streamline integration of `streamplot`.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::mpl::stream::{streamlines as integrate, Field, Options};

/// `streamlines(u, v, speed, mask, starts, (mask_nx, mask_ny), minlength,
/// maxlength, backward, forward, broken, step_scale, error_scale)`: the points
/// of the streamlines, (N, 2), and the end of each among these.
///
/// *mask* (of the field) and *starts* (points of the grid) may be None.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn streamlines<'py>(
    py: Python<'py>,
    u: PyReadonlyArray2<'py, f64>,
    v: PyReadonlyArray2<'py, f64>,
    speed: PyReadonlyArray2<'py, f64>,
    mask: Option<PyReadonlyArray2<'py, bool>>,
    starts: Option<PyReadonlyArray2<'py, f64>>,
    mask_size: (usize, usize),
    minlength: f64,
    maxlength: f64,
    backward: bool,
    forward: bool,
    broken: bool,
    step_scale: f64,
    error_scale: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<usize>)> {
    let shape = u.shape();
    let (ny, nx) = (shape[0], shape[1]);
    if v.shape() != shape || speed.shape() != shape || mask.as_ref().is_some_and(|m| m.shape() != shape) {
        return Err(PyValueError::new_err("the arrays of the field must have the same shape"));
    }
    if nx < 2 || ny < 2 || mask_size.0 < 2 || mask_size.1 < 2 {
        return Err(PyValueError::new_err("the grids must have at least two points in each direction"));
    }
    let starts: Option<Vec<[f64; 2]>> = match &starts {
        Some(s) if s.shape()[1] != 2 => return Err(PyValueError::new_err("starts must have shape (N, 2)")),
        Some(s) => {
            let starts: Vec<[f64; 2]> = s.as_array().rows().into_iter().map(|r| [r[0], r[1]]).collect();
            let inside = |p: &[f64; 2]| (0.0..=(nx - 1) as f64).contains(&p[0]) && (0.0..=(ny - 1) as f64).contains(&p[1]);
            if !starts.iter().all(inside) {
                return Err(PyValueError::new_err("starts must be in the grid"));
            }
            Some(starts)
        }
        None => None,
    };
    let field = Field {
        u: u.as_slice()?,
        v: v.as_slice()?,
        speed: speed.as_slice()?,
        mask: match &mask {
            Some(m) => m.as_slice()?,
            None => &[],
        },
        nx,
        ny,
    };
    let options = Options {
        mask_nx: mask_size.0,
        mask_ny: mask_size.1,
        minlength,
        maxlength,
        backward,
        forward,
        broken,
        step_scale,
        error_scale,
    };
    let (points, ends) = py.detach(|| integrate(&field, starts.as_deref(), &options));
    let n = points.len();
    Ok((PyArray1::from_vec(py, points.into_flattened()).reshape([n, 2])?, ends))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(streamlines, m)?)?;
    Ok(())
}
