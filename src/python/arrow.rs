//! Binding of the paths of `FancyArrowPatch`.

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;

use super::pathmod::trans_from_py;
use crate::agg::TransAffine;
use crate::mpl::arrow::{arrow_parts, Arrow};

/// `arrow_paths(from, to, rad, shrink, head, mutation_size, linewidth, aspect,
/// heads)`: the vertices and the codes of the line and of the heads, and
/// whether each is filled.  None if they have to be computed in Python.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn arrow_paths<'py>(
    py: Python<'py>,
    from: [f64; 2],
    to: [f64; 2],
    rad: f64,
    shrink: [f64; 2],
    head: [f64; 2],
    mutation_size: f64,
    linewidth: f64,
    aspect: f64,
    heads: [Option<bool>; 2],
) -> PyResult<Option<Vec<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<u8>>, bool)>>> {
    let Some(parts) = arrow_parts(&Arrow { from, to, rad, shrink, head, mutation_size, linewidth, aspect, heads }) else {
        return Ok(None);
    };
    parts
        .into_iter()
        .map(|p| {
            let n = p.vertices.len();
            let vertices = PyArray1::from_vec(py, p.vertices.into_flattened()).reshape([n, 2])?;
            Ok((vertices, PyArray1::from_vec(py, p.codes), p.filled))
        })
        .collect::<PyResult<_>>()
        .map(Some)
}

/// `arrow_data_paths(from, to, ..., to_display, to_data)`: for an arrow given
/// in data coordinates, all its parts as one path in data coordinates, the
/// same transformed to display coordinates again, and the codes.  None if
/// they have to be computed in Python.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn arrow_data_paths<'py>(
    py: Python<'py>,
    from: [f64; 2],
    to: [f64; 2],
    rad: f64,
    shrink: [f64; 2],
    head: [f64; 2],
    mutation_size: f64,
    linewidth: f64,
    aspect: f64,
    heads: [Option<bool>; 2],
    to_display: &Bound<'py, PyAny>,
    to_data: &Bound<'py, PyAny>,
) -> PyResult<Option<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<u8>>)>> {
    // (as `affine_transform`)
    let transform = |t: &TransAffine, [x, y]: [f64; 2]| [t.sx * x + t.shx * y + t.tx, t.shy * x + t.sy * y + t.ty];
    let (to_display, to_data) = (trans_from_py(to_display)?, trans_from_py(to_data)?);
    let (from, to) = (transform(&to_display, from), transform(&to_display, to));
    let Some(parts) = arrow_parts(&Arrow { from, to, rad, shrink, head, mutation_size, linewidth, aspect, heads }) else {
        return Ok(None);
    };
    let data: Vec<[f64; 2]> = parts.iter().flat_map(|p| &p.vertices).map(|&v| transform(&to_data, v)).collect();
    let display: Vec<[f64; 2]> = data.iter().map(|&v| transform(&to_display, v)).collect();
    let codes: Vec<u8> = parts.iter().flat_map(|p| p.codes.iter().copied()).collect();
    let array = |v: Vec<[f64; 2]>| PyArray1::from_vec(py, v.into_flattened()).reshape([codes.len(), 2]);
    Ok(Some((array(data)?, array(display)?, PyArray1::from_slice(py, &codes))))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(arrow_paths, m)?)?;
    m.add_function(wrap_pyfunction!(arrow_data_paths, m)?)?;
    Ok(())
}
