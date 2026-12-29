//! Only the CPU reference uses BLAS. The inference engine and the comparison
//! commands can run without OpenBLAS installed.
use anyhow::{Context, Result, ensure};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int};

type Dgemm = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    f64,
    *const f64,
    c_int,
    *const f64,
    c_int,
    f64,
    *mut f64,
    c_int,
);

pub(super) struct Blas {
    multiply: Dgemm,
    _library: Library,
}

impl Blas {
    pub fn load() -> Result<Self> {
        // SAFETY: Load the system's LP64 OpenBLAS ABI. Both metadata
        // functions have no arguments. The version string belongs to the
        // library. Keep the handle alive for all calls, including workers.
        unsafe {
            let library = Library::new("libopenblas.so.0")
                .context("the reference requires the system OpenBLAS shared library")?;
            let config =
                library.get::<unsafe extern "C" fn() -> *const c_char>(b"openblas_get_config")?;
            let threads =
                library.get::<unsafe extern "C" fn() -> c_int>(b"openblas_get_num_threads")?;
            let version = config();
            ensure!(!version.is_null(), "missing OpenBLAS configuration");
            let info = CStr::from_ptr(version).to_string_lossy();
            ensure!(
                !info.contains("USE64BITINT"),
                "use LP64 OpenBLAS with 32-bit indices"
            );
            ensure!(
                threads() == 1,
                "set OPENBLAS_NUM_THREADS=1 before launching the reference"
            );
            eprintln!("{info}");
            Ok(Self {
                multiply: *library.get::<Dgemm>(b"cblas_dgemm")?,
                _library: library,
            })
        }
    }

    /// Row-major A x B or A x B^T with contraction length k.
    pub fn gemm(&self, a: &[f64], b: &[f64], c: &mut [f64], k: usize, transpose_b: bool) {
        assert!(k > 0 && !a.is_empty() && !b.is_empty());
        assert!(a.len().is_multiple_of(k) && b.len().is_multiple_of(k));
        let m = a.len() / k;
        let n = b.len() / k;
        assert_eq!(m.checked_mul(n), Some(c.len()));
        let [m, n, k] = [m, n, k].map(|size| c_int::try_from(size).unwrap());
        const ROW_MAJOR: c_int = 101;
        const NORMAL: c_int = 111;
        const TRANSPOSE: c_int = 112;
        // SAFETY: The checks above cover the contiguous, non-overlapping
        // destination and the full source matrices. Each worker supplies
        // its own output. No array is retained past this synchronous call.
        unsafe {
            (self.multiply)(
                ROW_MAJOR,
                NORMAL,
                if transpose_b { TRANSPOSE } else { NORMAL },
                m,
                n,
                k,
                1.,
                a.as_ptr(),
                k,
                b.as_ptr(),
                if transpose_b { k } else { n },
                0.,
                c.as_mut_ptr(),
                n,
            );
        }
    }
}
