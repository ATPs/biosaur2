use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

mod generic_assoc;
mod generic_local;
mod hills;
mod isotopes;
mod local_refine;
mod mzml;
mod mzml_spectrum;
mod mzml_xml;
mod numpress;
mod quant;
mod residual;
mod selection;

/// Run `op` inside a dedicated, bounded Rayon thread pool whose worker OS threads
/// are explicitly joined before returning to Python.
///
/// Joining every worker thread before exiting prevents stray background threads
/// from leaking into subsequent `os.fork()` calls (e.g. Python multiprocessing
/// in project mode or test harnesses) and guarantees exact `--workers` adherence.
pub(crate) fn run_in_pool<T, F>(workers: usize, op: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> T + Send,
{
    let n = workers.max(1);
    if n == 1 {
        return Ok(op());
    }

    let handles: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::with_capacity(n)));
    let handles_spawn = Arc::clone(&handles);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|idx| format!("biosaur2-rs-{idx}"))
        .spawn_handler(move |thread_builder| {
            let mut os_builder = thread::Builder::new();
            if let Some(name) = thread_builder.name() {
                os_builder = os_builder.name(name.to_owned());
            }
            if let Some(stack_size) = thread_builder.stack_size() {
                os_builder = os_builder.stack_size(stack_size);
            }
            let handle = os_builder.spawn(move || thread_builder.run())?;
            if let Ok(mut guard) = handles_spawn.lock() {
                guard.push(handle);
            }
            Ok(())
        })
        .build()
        .map_err(|err| PyRuntimeError::new_err(format!("Failed to build Rayon pool: {err}")))?;

    let result = pool.install(op);
    // Drop pool first so Rayon signals all worker threads to terminate.
    drop(pool);

    // Join all spawned worker threads before returning control to Python.
    let joined = {
        let mut guard = handles
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Rayon thread handle mutex poisoned"))?;
        std::mem::take(&mut *guard)
    };
    for handle in joined {
        let _ = handle.join();
    }

    Ok(result)
}

#[pyfunction]
fn native_info() -> PyResult<(&'static str, &'static str)> {
    Ok((env!("CARGO_PKG_VERSION"), "rust-rayon-static"))
}

#[pyfunction]
#[pyo3(signature = (n, workers=1))]
fn _selftest_parallel_sum(py: Python<'_>, n: u64, workers: usize) -> PyResult<u64> {
    py.detach(move || {
        run_in_pool(workers, || {
            use rayon::prelude::*;
            (0..n).into_par_iter().sum::<u64>()
        })
    })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(native_info, m)?)?;
    m.add_function(wrap_pyfunction!(_selftest_parallel_sum, m)?)?;
    m.add_function(wrap_pyfunction!(mzml::ingest_mzml_native, m)?)?;
    m.add_function(wrap_pyfunction!(numpress::decode_numpress_linear_py, m)?)?;
    m.add_function(wrap_pyfunction!(numpress::decode_numpress_pic_py, m)?)?;
    m.add_function(wrap_pyfunction!(numpress::decode_numpress_slof_py, m)?)?;
    m.add_function(wrap_pyfunction!(mzml::extract_traces_values_native, m)?)?;
    m.add_function(wrap_pyfunction!(hills::detect_hills_native, m)?)?;
    m.add_function(wrap_pyfunction!(hills::detect_and_process_hills_native, m)?)?;
    m.add_function(wrap_pyfunction!(isotopes::get_initial_isotopes_native, m)?)?;
    m.add_function(wrap_pyfunction!(selection::select_nonconflicting_native, m)?)?;
    m.add_function(wrap_pyfunction!(selection::filter_isotope_candidates_native, m)?)?;
    m.add_function(wrap_pyfunction!(residual::allocate_strict_population_native, m)?)?;
    m.add_function(wrap_pyfunction!(quant::quantify_strict_features_native, m)?)?;
    m.add_function(wrap_pyfunction!(quant::calc_feature_quant_metrics_native, m)?)?;
    m.add_function(wrap_pyfunction!(generic_assoc::generic_standard_link_pair_native, m)?)?;
    m.add_function(wrap_pyfunction!(generic_local::evaluate_generic_local_pairs_native, m)?)?;
    Ok(())
}
