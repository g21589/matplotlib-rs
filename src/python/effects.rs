//! Path effects (`matplotlib.patheffects`) of artists drawn by the Rust core:
//! their drawing calls go through matplotlib's `PathEffectRenderer` (see
//! `matplotlib_rs._foreign.draw_with_effects`), with the graphics context,
//! path and transform objects matplotlib's artists pass it.

use std::any::Any;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use super::api::fontprops_to;
use super::ext::{record_error, with_target};
use super::foreign::{face, gc, mat, path};
use crate::agg::pixfmt::Rgba;
use crate::mpl::artist::GcState;
use crate::mpl::fonts::FontProperties;
use crate::mpl::path::Path;
use crate::mpl::renderer::{PathEffects, Renderer};
use crate::mpl::transforms::Mat;

/// The path effects of an artist: a Python sequence of `AbstractPathEffect`.
pub struct PyPathEffects {
    pub obj: Py<PyAny>,
}

impl std::fmt::Debug for PyPathEffects {
    // (in the state fingerprint of an artist: the identity of the sequence)
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PathEffects({:#x})", self.obj.as_ptr() as usize)
    }
}

impl PyPathEffects {
    fn call<'py>(&self, py: Python<'py>, r: &mut Renderer, name: &str, args: PyResult<Bound<'py, PyTuple>>) {
        let res = args.and_then(|args| {
            let f = py.import("matplotlib_rs._foreign")?.getattr("draw_with_effects")?;
            with_target(py, r, |t| f.call1((self.obj.bind(py), t, name, args)).map(|_| ()))
        });
        if let Err(e) = res {
            record_error(e);
        }
    }
}

impl PathEffects for PyPathEffects {
    fn draw_path(&self, r: &mut Renderer, g: &GcState, p: &Path, trans: &Mat, f: Option<Rgba>) {
        Python::attach(|py| {
            let args = (|| PyTuple::new(py, [gc(py, g)?.into_any(), path(py, p)?.into_any(), mat(py, trans)?.into_any(), face(py, f)?]))();
            self.call(py, r, "draw_path", args);
        })
    }

    fn draw_markers(&self, r: &mut Renderer, g: &GcState, marker: &Path, marker_trans: &Mat, p: &Path, trans: &Mat, f: Option<Rgba>) {
        Python::attach(|py| {
            let args = (|| {
                PyTuple::new(
                    py,
                    [
                        gc(py, g)?.into_any(),
                        path(py, marker)?.into_any(),
                        mat(py, marker_trans)?.into_any(),
                        path(py, p)?.into_any(),
                        mat(py, trans)?.into_any(),
                        face(py, f)?,
                    ],
                )
            })();
            self.call(py, r, "draw_markers", args);
        })
    }

    fn draw_path_collection(
        &self,
        r: &mut Renderer,
        g: &GcState,
        master_transform: &Mat,
        paths: &[Path],
        transforms: &[Mat],
        offsets: &[[f64; 2]],
        offset_trans: &Mat,
        facecolors: &[Rgba],
        edgecolors: &[Rgba],
        linewidths: &[f64],
        linestyles: &[(f64, Option<Vec<f64>>)],
        antialiaseds: &[bool],
    ) {
        Python::attach(|py| {
            let args = (|| {
                let ps = PyList::new(py, paths.iter().map(|p| path(py, p)).collect::<PyResult<Vec<_>>>()?)?;
                let ts = PyList::new(py, transforms.iter().map(|m| mat(py, m)).collect::<PyResult<Vec<_>>>()?)?;
                let fc: Vec<(f64, f64, f64, f64)> = facecolors.iter().map(|c| (c.r, c.g, c.b, c.a)).collect();
                let ec: Vec<(f64, f64, f64, f64)> = edgecolors.iter().map(|c| (c.r, c.g, c.b, c.a)).collect();
                PyTuple::new(
                    py,
                    [
                        gc(py, g)?.into_any(),
                        mat(py, master_transform)?.into_any(),
                        ps.into_any(),
                        ts.into_any(),
                        offsets.to_vec().into_pyobject(py)?.into_any(),
                        mat(py, offset_trans)?.into_any(),
                        fc.into_pyobject(py)?.into_any(),
                        ec.into_pyobject(py)?.into_any(),
                        linewidths.to_vec().into_pyobject(py)?.into_any(),
                        linestyles.to_vec().into_pyobject(py)?.into_any(),
                        antialiaseds.to_vec().into_pyobject(py)?.into_any(),
                    ],
                )
            })();
            self.call(py, r, "draw_path_collection", args);
        })
    }

    fn draw_text(&self, r: &mut Renderer, g: &GcState, x: f64, y: f64, s: &str, prop: &FontProperties, angle: f64, ismath: bool) {
        Python::attach(|py| {
            let args = (|| {
                PyTuple::new(
                    py,
                    [
                        gc(py, g)?.into_any(),
                        x.into_pyobject(py)?.into_any(),
                        y.into_pyobject(py)?.into_any(),
                        s.into_pyobject(py)?.into_any(),
                        fontprops_to(py, prop)?.into_any(),
                        angle.into_pyobject(py)?.into_any(),
                        ismath.into_pyobject(py)?.to_owned().into_any(),
                    ],
                )
            })();
            self.call(py, r, "draw_text", args);
        })
    }

    fn ident(&self) -> usize {
        self.obj.as_ptr() as usize
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The path effects set by ``set_path_effects(v)``: None for an empty
/// sequence (or None).
pub fn effects_from(v: &Bound<'_, PyAny>) -> PyResult<Option<Arc<dyn PathEffects>>> {
    if v.is_none() || !v.is_truthy()? {
        return Ok(None);
    }
    Ok(Some(Arc::new(PyPathEffects { obj: v.clone().unbind() })))
}

/// ``get_path_effects()`` of an artist with *e*: its sequence, or a new
/// empty list.
pub fn effects_to<'py>(py: Python<'py>, e: &Option<Arc<dyn PathEffects>>) -> PyResult<Bound<'py, PyAny>> {
    match e.as_ref().and_then(|e| e.as_any().downcast_ref::<PyPathEffects>()) {
        Some(p) => Ok(p.obj.bind(py).clone()),
        None => Ok(PyList::empty(py).into_any()),
    }
}

/// `rcParams["path.effects"] = v`: the path effects artists made by the
/// Rust core take from now on.
#[pyfunction]
fn set_rc_path_effects(v: &Bound<'_, PyAny>) -> PyResult<()> {
    crate::mpl::artist::set_rc_path_effects(effects_from(v)?);
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_rc_path_effects, m)?)?;
    Ok(())
}
