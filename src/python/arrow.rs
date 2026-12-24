//! Binding of the paths of `FancyArrowPatch`.

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::pathmod::trans_from_py;
use crate::agg::TransAffine;
use crate::mpl::arrow::{arrow_parts, Arrow, Part};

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

/// The parts of arrows of one style, each from the first to the second point
/// of a row of *points*, transformed by *transform*.  None if some have to be
/// computed in Python.
#[allow(clippy::too_many_arguments)]
pub(crate) fn arrows_parts(
    points: &PyReadonlyArray2<f64>,
    transform: &TransAffine,
    rad: f64,
    shrink: [f64; 2],
    head: [f64; 2],
    mutation_size: f64,
    linewidth: f64,
    aspect: f64,
    heads: [Option<bool>; 2],
) -> PyResult<Option<Vec<Vec<Part>>>> {
    let points = points.as_array();
    if points.ncols() != 4 {
        return Err(PyValueError::new_err("expected an (n, 4) array of points"));
    }
    Ok(points
        .rows()
        .into_iter()
        .map(|p| {
            let (from, to) = (transformed(transform, [p[0], p[1]]), transformed(transform, [p[2], p[3]]));
            arrow_parts(&Arrow { from, to, rad, shrink, head, mutation_size, linewidth, aspect, heads })
        })
        .collect())
}

/// (as `affine_transform`)
fn transformed(t: &TransAffine, [x, y]: [f64; 2]) -> [f64; 2] {
    [t.sx * x + t.shx * y + t.tx, t.shy * x + t.sy * y + t.ty]
}

/// `arrow_data_paths(points, ..., to_display, to_data)`: for arrows given by
/// the rows of an (n, 4) array in data coordinates, all parts of each as one
/// path in data coordinates, the same transformed to display coordinates
/// again, as (n, m, 2) arrays, and the codes, which are the same for all.
/// None if they aren't, or some have to be computed in Python.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn arrow_data_paths<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<f64>,
    rad: f64,
    shrink: [f64; 2],
    head: [f64; 2],
    mutation_size: f64,
    linewidth: f64,
    aspect: f64,
    heads: [Option<bool>; 2],
    to_display: &Bound<'py, PyAny>,
    to_data: &Bound<'py, PyAny>,
) -> PyResult<Option<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>, Bound<'py, PyArray1<u8>>)>> {
    let (to_display, to_data) = (trans_from_py(to_display)?, trans_from_py(to_data)?);
    let Some(arrows) =
        arrows_parts(&points, &to_display, rad, shrink, head, mutation_size, linewidth, aspect, heads)?
    else {
        return Ok(None);
    };
    let codes_of = |parts: &[Part]| -> Vec<u8> { parts.iter().flat_map(|p| p.codes.iter().copied()).collect() };
    let codes = arrows.first().map(|a| codes_of(a)).unwrap_or_default();
    if arrows.iter().any(|a| codes_of(a) != codes) {
        return Ok(None);
    }
    let vertices = arrows.iter().flatten().flat_map(|p| &p.vertices);
    let data: Vec<[f64; 2]> = vertices.map(|&v| transformed(&to_data, v)).collect();
    let display: Vec<[f64; 2]> = data.iter().map(|&v| transformed(&to_display, v)).collect();
    let array = |v: Vec<[f64; 2]>| PyArray1::from_vec(py, v.into_flattened()).reshape([arrows.len(), codes.len(), 2]);
    Ok(Some((array(data)?, array(display)?, PyArray1::from_slice(py, &codes))))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(arrow_paths, m)?)?;
    m.add_function(wrap_pyfunction!(arrow_data_paths, m)?)?;
    Ok(())
}
