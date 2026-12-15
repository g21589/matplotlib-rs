//! The arithmetic before the exponential in `GaussianKDE.evaluate` for one
//! dimension.
//!
//! NumPy computes, for data `x` and a point `p`, `diff = x - p`,
//! `tdiff = inv_cov * diff` and `energy = (diff * tdiff) / 2.0`, one array
//! operation at a time.  Each is one correctly rounded IEEE operation per
//! element, and Rust does not fuse them into multiply-adds, so doing them
//! one after the other for each element in a single pass gives the same bits
//! without the temporary arrays.  The sums stay NumPy's.
//!
//! `kde_kernel` also takes the negation and the exponential, one row after
//! the other while it is in the cache.  The negation flips the sign bit as
//! `np.negative` does, in a separate pass on the bits (in the same pass as
//! the division the compiler may turn `-(a / 2.0)` into `a / -2.0`, which
//! gives a NaN the other sign).  The exponential is NumPy's own: the float64
//! inner loop that `numpy.exp` has registered (a SIMD implementation chosen
//! for the processor when NumPy starts, whose bits differ from the C
//! library's `exp`), called on each row in place as `np.exp(block,
//! out=block)` calls it on contiguous rows.

use std::ffi::{c_char, c_void, CStr};
use std::sync::OnceLock;

use numpy::npyffi::{npy_intp, objects::PyUFuncObject, types::NPY_TYPES};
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

type InnerLoop = unsafe extern "C" fn(*mut *mut c_char, *mut npy_intp, *mut npy_intp, *mut c_void);

/// A float64 to float64 inner loop of a NumPy ufunc, with its data.
struct UnaryLoop {
    func: InnerLoop,
    data: *mut c_void,
}

// (NumPy calls its inner loops from any thread, without the GIL; the data
// of the loop is not written to.)
unsafe impl Send for UnaryLoop {}
unsafe impl Sync for UnaryLoop {}

impl UnaryLoop {
    /// Apply the loop to *v* in place, as NumPy does for a contiguous
    /// float64 array that is both the input and the output.
    fn apply_in_place(&self, v: &mut [f64]) {
        if v.is_empty() {
            return;
        }
        let p = v.as_mut_ptr().cast::<c_char>();
        let mut args = [p, p];
        let mut dimensions = [v.len() as npy_intp];
        let mut steps = [8 as npy_intp, 8];
        // SAFETY: the loop reads and writes `dimensions[0]` float64s at
        // `args[0]` and `args[1]` with the given steps, all in *v*.
        unsafe { (self.func)(args.as_mut_ptr(), dimensions.as_mut_ptr(), steps.as_mut_ptr(), self.data) }
    }
}

/// The float64 inner loop of `numpy.exp`, if it is a plain NumPy ufunc.
fn numpy_exp(py: Python<'_>) -> Option<&'static UnaryLoop> {
    static EXP: OnceLock<Option<UnaryLoop>> = OnceLock::new();
    EXP.get_or_init(|| {
        let np = py.import("numpy").ok()?;
        let exp = np.getattr("exp").ok()?;
        if !exp.get_type().is(&np.getattr("ufunc").ok()?) {
            return None;
        }
        // SAFETY: *exp* is an instance of numpy.ufunc, whose C struct starts
        // as `PyUFuncObject` (public API); its arrays have `ntypes` entries
        // (`nargs` type numbers each for `types`).
        unsafe {
            let u = &(*exp.as_ptr().cast::<PyUFuncObject>()).fields;
            if u.nin != 1 || u.nout != 1 || u.nargs != 2 || u.name.is_null()
                || CStr::from_ptr(u.name).to_bytes() != b"exp"
                || u.functions.is_null() || u.types.is_null() {
                return None;
            }
            let double = NPY_TYPES::NPY_DOUBLE as c_char;
            let i = (0..u.ntypes.max(0) as usize)
                .find(|&i| *u.types.add(2 * i) == double && *u.types.add(2 * i + 1) == double)?;
            let func = (*u.functions.add(i))?;
            let data = if u.data.is_null() { std::ptr::null_mut() } else { *u.data.add(i) };
            Some(UnaryLoop { func, data })
        }
    })
    .as_ref()
}

/// The values `GaussianKDE.evaluate` sums for each point, as NumPy computes
/// them: ``np.exp(-energy)`` row by row (see the module documentation).
fn kernel(data: &[f64], points: &[f64], inv_cov: f64, exp: &UnaryLoop, out: &mut [f64]) {
    for (row, p) in out.chunks_exact_mut(data.len()).zip(points) {
        energy(data, std::slice::from_ref(p), inv_cov, row);
        // SAFETY: f64 and u64 have the same size and alignment.
        let bits = unsafe { std::slice::from_raw_parts_mut(row.as_mut_ptr().cast::<u64>(), row.len()) };
        for b in bits {
            *b ^= 1 << 63;
        }
        exp.apply_in_place(row);
    }
}

/// `kde_kernel(data, points, inv_cov, out) -> bool`: fill the C-contiguous
/// float64 array *out* of shape ``(len(points), len(data))`` with
/// ``np.exp(-(((data - p) * (inv_cov * (data - p))) / 2.0))`` for each point
/// ``p`` of *points*, as NumPy computes it; False (*out* left as it is) if
/// NumPy's exponential cannot be called here.  (On one thread: the blocks
/// `GaussianKDE.evaluate` passes are small, and dispatching them to the
/// worker threads made violin plots slower.)
/// NumPy reports no floating-point errors for these values but underflow
/// (its default ignores it), and overflow for a negative *inv_cov*: the
/// caller uses NumPy for those.
#[pyfunction]
fn kde_kernel<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    points: PyReadonlyArray1<'py, f64>,
    inv_cov: f64,
    out: &Bound<'py, PyArray2<f64>>,
) -> PyResult<bool> {
    let Some(exp) = numpy_exp(py) else {
        return Ok(false);
    };
    let data = data.as_slice()?;
    let points = points.as_slice()?;
    if out.shape() != [points.len(), data.len()] {
        return Err(PyValueError::new_err("kde_kernel: out has the wrong shape"));
    }
    let mut out = out.try_readwrite()?;
    let out = out.as_slice_mut().map_err(|_| PyValueError::new_err("kde_kernel: out is not contiguous"))?;
    if data.is_empty() || points.is_empty() {
        return Ok(true);
    }
    py.detach(|| kernel(data, points, inv_cov, exp, out));
    Ok(true)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kde_energy, m)?)?;
    m.add_function(wrap_pyfunction!(kde_kernel, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{energy, kernel, npy_intp, UnaryLoop};
    use std::ffi::{c_char, c_void};

    /// A stand-in for NumPy's loop: doubles each value, through the steps.
    unsafe extern "C" fn double(args: *mut *mut c_char, dims: *mut npy_intp, steps: *mut npy_intp, _: *mut c_void) {
        let (i, o) = (*args, *args.add(1));
        for k in 0..*dims as isize {
            let x = *i.offset(k * *steps).cast::<f64>();
            *o.offset(k * *steps.add(1)).cast::<f64>() = 2.0 * x;
        }
    }

    #[test]
    fn kernel_negates_the_bits_then_applies_the_loop() {
        let data = [0.0, -1.5, 3.25e-300, 7.0e150, f64::NAN, -f64::NAN, -0.0];
        let points = [0.1, f64::NAN, -f64::NAN, 2.0];
        let lp = UnaryLoop { func: double, data: std::ptr::null_mut() };
        let mut out = vec![0.0; data.len() * points.len()];
        kernel(&data, &points, 0.7, &lp, &mut out);
        let mut e = vec![0.0; data.len() * points.len()];
        energy(&data, &points, 0.7, &mut e);
        for (o, e) in out.iter().zip(&e) {
            // (np.negative flips the sign bit, also of NaNs)
            assert_eq!(o.to_bits(), (2.0 * f64::from_bits(e.to_bits() ^ (1 << 63))).to_bits());
        }
    }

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
