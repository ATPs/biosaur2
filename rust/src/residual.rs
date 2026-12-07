use std::collections::HashMap;

use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rayon::prelude::*;

use crate::run_in_pool;

#[derive(Clone, Copy)]
enum RawIntensityRef<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
}

impl<'a> RawIntensityRef<'a> {
    #[inline]
    fn get(&self, idx: usize) -> f64 {
        match *self {
            RawIntensityRef::F64(s) => s[idx],
            RawIntensityRef::F32(s) => s[idx] as f64,
        }
    }
}

struct ContextHillsData<'a> {
    offsets: &'a [i64],
    scans: &'a [i32],
    mz: &'a [f64],
    intensity: &'a [f64],
    local_to_source_scan: &'a [i32],
}

struct FeatureSpec {
    feature_id: i64,
    context_idx: usize,
    hill_indices: Vec<usize>,
}

enum FootprintStatus {
    Accepted(f64, Vec<(usize, f64)>),
    NoCandidateIntensity,
    SourceScanNotFound,
    ObservedPointNotFound,
    InvalidProvenance,
}

#[inline]
fn find_local_scan(source_scans: &[i32], target: i32) -> Option<usize> {
    let pos = source_scans.partition_point(|&s| s < target);
    if pos < source_scans.len() && source_scans[pos] == target {
        Some(pos)
    } else {
        None
    }
}

fn map_feature_footprint(
    spec: &FeatureSpec,
    ctx: &ContextHillsData<'_>,
    store_offsets: &[i64],
    store_mz: &[f64],
    store_int: RawIntensityRef<'_>,
    store_source_scans: &[i32],
    tolerance: f64,
    mz_tol_ppm: f64,
) -> FootprintStatus {
    let mut requested_total = 0.0f64;
    let mut contributions: Vec<(i32, f64, f64)> = Vec::new();

    for &h_idx in &spec.hill_indices {
        if h_idx + 1 >= ctx.offsets.len() {
            return FootprintStatus::InvalidProvenance;
        }
        let s = ctx.offsets[h_idx] as usize;
        let e = ctx.offsets[h_idx + 1] as usize;
        for p in s..e {
            let local_scan = ctx.scans[p] as usize;
            if local_scan >= ctx.local_to_source_scan.len() {
                return FootprintStatus::InvalidProvenance;
            }
            let source_scan = ctx.local_to_source_scan[local_scan];
            if source_scan < 0 {
                return FootprintStatus::InvalidProvenance;
            }
            let obs_mz = ctx.mz[p];
            let req = ctx.intensity[p];
            if !obs_mz.is_finite() || obs_mz <= 0.0 || !req.is_finite() || req < 0.0 {
                return FootprintStatus::InvalidProvenance;
            }
            requested_total += req;
            contributions.push((source_scan, obs_mz, req));
        }
    }

    if requested_total <= tolerance {
        return FootprintStatus::NoCandidateIntensity;
    }

    let mut by_point: HashMap<usize, f64> = HashMap::with_capacity(contributions.len());
    for (source_scan, observed_mz, requested) in contributions {
        if requested <= tolerance {
            continue;
        }
        let Some(local_scan) = find_local_scan(store_source_scans, source_scan) else {
            return FootprintStatus::SourceScanNotFound;
        };
        let scan_start = store_offsets[local_scan] as usize;
        let scan_end = store_offsets[local_scan + 1] as usize;
        let mz_slice = &store_mz[scan_start..scan_end];
        let mz_tol = (f64::EPSILON * observed_mz.abs().max(1.0) * 8.0)
            .max(observed_mz * mz_tol_ppm * 1e-6);
        let lo = mz_slice.partition_point(|&x| x < observed_mz - mz_tol);
        let hi = lo + mz_slice[lo..].partition_point(|&x| x <= observed_mz + mz_tol);

        let mut best: Option<(f64, f64, usize)> = None;
        for rel in lo..hi {
            let pt = scan_start + rel;
            let raw = store_int.get(pt);
            let proposed = *by_point.get(&pt).unwrap_or(&0.0);
            if requested + proposed <= raw + tolerance.max(tolerance * raw) {
                let key = (
                    (store_mz[pt] - observed_mz).abs(),
                    (raw - proposed - requested).abs(),
                    pt,
                );
                let replace = match best {
                    None => true,
                    Some(b) => key.0 < b.0 || (key.0 == b.0 && (key.1 < b.1 || (key.1 == b.1 && key.2 < b.2))),
                };
                if replace {
                    best = Some(key);
                }
            }
        }
        let Some((_, _, chosen_pt)) = best else {
            return FootprintStatus::ObservedPointNotFound;
        };
        *by_point.entry(chosen_pt).or_insert(0.0) += requested;
    }

    let mut allocs: Vec<(usize, f64)> = by_point
        .into_iter()
        .filter(|&(_, v)| v > tolerance)
        .collect();
    allocs.sort_unstable_by_key(|&(pt, _)| pt);
    FootprintStatus::Accepted(requested_total, allocs)
}

fn allocate_feature_live(
    spec: &FeatureSpec,
    ctx: &ContextHillsData<'_>,
    store_offsets: &[i64],
    store_mz: &[f64],
    store_int: RawIntensityRef<'_>,
    store_source_scans: &[i32],
    claimed: &mut [f64],
    claimed_point_count: &mut usize,
    tolerance: f64,
    mz_tol_ppm: f64,
) -> &'static str {
    let mut requested_total = 0.0f64;
    let mut contributions: Vec<(i32, f64, f64)> = Vec::new();

    for &h_idx in &spec.hill_indices {
        if h_idx + 1 >= ctx.offsets.len() {
            return "invalid_strict_provenance";
        }
        let s = ctx.offsets[h_idx] as usize;
        let e = ctx.offsets[h_idx + 1] as usize;
        for p in s..e {
            let local_scan = ctx.scans[p] as usize;
            if local_scan >= ctx.local_to_source_scan.len() {
                return "invalid_strict_provenance";
            }
            let source_scan = ctx.local_to_source_scan[local_scan];
            if source_scan < 0 {
                return "invalid_strict_provenance";
            }
            let obs_mz = ctx.mz[p];
            let req = ctx.intensity[p];
            if !obs_mz.is_finite() || obs_mz <= 0.0 || !req.is_finite() || req < 0.0 {
                return "invalid_strict_provenance";
            }
            requested_total += req;
            contributions.push((source_scan, obs_mz, req));
        }
    }

    let mut by_point: HashMap<usize, f64> = HashMap::with_capacity(contributions.len());
    for (source_scan, observed_mz, requested) in contributions {
        if requested <= tolerance {
            continue;
        }
        let Some(local_scan) = find_local_scan(store_source_scans, source_scan) else {
            return "source_scan_not_found";
        };
        let scan_start = store_offsets[local_scan] as usize;
        let scan_end = store_offsets[local_scan + 1] as usize;
        let mz_slice = &store_mz[scan_start..scan_end];
        let mz_tol = (f64::EPSILON * observed_mz.abs().max(1.0) * 8.0)
            .max(observed_mz * mz_tol_ppm * 1e-6);
        let lo = mz_slice.partition_point(|&x| x < observed_mz - mz_tol);
        let hi = lo + mz_slice[lo..].partition_point(|&x| x <= observed_mz + mz_tol);

        let mut best: Option<(f64, f64, usize)> = None;
        for rel in lo..hi {
            let pt = scan_start + rel;
            let proposed = *by_point.get(&pt).unwrap_or(&0.0);
            let available = (store_int.get(pt) - claimed[pt] - proposed).max(0.0);
            if requested <= available + tolerance.max(tolerance * available) {
                let key = (
                    (store_mz[pt] - observed_mz).abs(),
                    (available - requested).abs(),
                    pt,
                );
                let replace = match best {
                    None => true,
                    Some(b) => key.0 < b.0 || (key.0 == b.0 && (key.1 < b.1 || (key.1 == b.1 && key.2 < b.2))),
                };
                if replace {
                    best = Some(key);
                }
            }
        }
        let Some((_, _, chosen_pt)) = best else {
            return "observed_point_not_available";
        };
        *by_point.entry(chosen_pt).or_insert(0.0) += requested;
    }

    let mut allocs: Vec<(usize, f64)> = by_point
        .into_iter()
        .filter(|&(_, v)| v > tolerance)
        .collect();
    allocs.sort_unstable_by_key(|&(pt, _)| pt);
    commit_allocs(
        requested_total,
        &allocs,
        store_int,
        claimed,
        claimed_point_count,
        tolerance,
    )
}

#[inline]
fn commit_allocs(
    requested_total: f64,
    allocs: &[(usize, f64)],
    store_int: RawIntensityRef<'_>,
    claimed: &mut [f64],
    claimed_point_count: &mut usize,
    tolerance: f64,
) -> &'static str {
    let allocated_total: f64 = allocs.iter().map(|&(_, v)| v).sum();
    let conservation_error = (requested_total - allocated_total).abs();
    let allowed_error = tolerance.max(tolerance * requested_total.max(1.0));
    if conservation_error > allowed_error {
        return "conservation_failed";
    }
    for &(pt, amount) in allocs {
        let available = (store_int.get(pt) - claimed[pt]).max(0.0);
        if amount > available + tolerance.max(tolerance * available) {
            return "raw_point_overallocation";
        }
    }
    for &(pt, amount) in allocs {
        let prev = claimed[pt];
        if prev <= tolerance {
            *claimed_point_count += 1;
        }
        claimed[pt] = prev + amount;
    }
    "accepted"
}

#[pyfunction]
#[pyo3(signature = (
    store_offsets,
    store_mz,
    store_intensity,
    store_source_scans,
    claimed,
    claimed_point_count,
    ledger_empty,
    tolerance,
    mz_tolerance_ppm,
    contexts_csr,
    features,
    workers=1
))]
#[allow(clippy::too_many_arguments)]
pub fn allocate_strict_population_native<'py>(
    py: Python<'py>,
    store_offsets: PyReadonlyArray1<'py, i64>,
    store_mz: PyReadonlyArray1<'py, f64>,
    store_intensity: &Bound<'py, PyAny>,
    store_source_scans: PyReadonlyArray1<'py, i32>,
    mut claimed: PyReadwriteArray1<'py, f64>,
    claimed_point_count: usize,
    ledger_empty: bool,
    tolerance: f64,
    mz_tolerance_ppm: f64,
    contexts_csr: &Bound<'py, PyList>,
    features: &Bound<'py, PyList>,
    workers: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let st_offsets = store_offsets.as_slice()?;
    let st_mz = store_mz.as_slice()?;
    let st_scans = store_source_scans.as_slice()?;
    let claimed_slice = claimed.as_slice_mut()?;

    // Hold Python readonly array guards across the detached call
    let int64_guard = store_intensity.extract::<PyReadonlyArray1<'py, f64>>().ok();
    let int32_guard = if int64_guard.is_none() {
        store_intensity.extract::<PyReadonlyArray1<'py, f32>>().ok()
    } else {
        None
    };
    let st_int = if let Some(ref g) = int64_guard {
        RawIntensityRef::F64(g.as_slice()?)
    } else if let Some(ref g) = int32_guard {
        RawIntensityRef::F32(g.as_slice()?)
    } else {
        return Err(PyValueError::new_err(
            "store_intensity must be float64 or float32",
        ));
    };

    // Extract context CSR guards
    struct CtxGuard<'py> {
        offsets: PyReadonlyArray1<'py, i64>,
        scans: PyReadonlyArray1<'py, i32>,
        mz: PyReadonlyArray1<'py, f64>,
        intensity: PyReadonlyArray1<'py, f64>,
        local_to_source: PyReadonlyArray1<'py, i32>,
    }
    let mut ctx_guards = Vec::with_capacity(contexts_csr.len());
    for item in contexts_csr.iter() {
        let t = item.cast::<PyTuple>()?;
        ctx_guards.push(CtxGuard {
            offsets: t.get_item(0)?.extract()?,
            scans: t.get_item(1)?.extract()?,
            mz: t.get_item(2)?.extract()?,
            intensity: t.get_item(3)?.extract()?,
            local_to_source: t.get_item(4)?.extract()?,
        });
    }
    let ctx_views: Vec<ContextHillsData<'_>> = ctx_guards
        .iter()
        .map(|g| -> PyResult<ContextHillsData<'_>> {
            Ok(ContextHillsData {
                offsets: g.offsets.as_slice()?,
                scans: g.scans.as_slice()?,
                mz: g.mz.as_slice()?,
                intensity: g.intensity.as_slice()?,
                local_to_source_scan: g.local_to_source.as_slice()?,
            })
        })
        .collect::<PyResult<_>>()?;

    let mut specs = Vec::with_capacity(features.len());
    for item in features.iter() {
        let t = item.cast::<PyTuple>()?;
        specs.push(FeatureSpec {
            feature_id: t.get_item(0)?.extract()?,
            context_idx: t.get_item(1)?.extract()?,
            hill_indices: t.get_item(2)?.extract()?,
        });
    }

    let (status_counts, accepted_ids, failed_ids, new_claimed_count) = py.detach(|| {
        let mut counts: HashMap<&'static str, usize> = HashMap::new();
        let mut accepted_ids: Vec<i64> = Vec::with_capacity(specs.len());
        let mut failed_ids: Vec<i64> = Vec::new();
        let mut c_count = claimed_point_count;

        if ledger_empty && specs.len() > 1 && workers > 1 {
            // Parallel footprint mapping against immutable store!
            let footprints: Vec<FootprintStatus> = run_in_pool(workers, || {
                specs
                    .par_iter()
                    .map(|spec| {
                        map_feature_footprint(
                            spec,
                            &ctx_views[spec.context_idx],
                            st_offsets,
                            st_mz,
                            st_int,
                            st_scans,
                            tolerance,
                            mz_tolerance_ppm,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();

            // Ordered sequential commit directly into `claimed_slice`
            for (spec, fp) in specs.iter().zip(footprints.into_iter()) {
                let status: &'static str = match fp {
                    FootprintStatus::Accepted(req_total, allocs) => {
                        let st = commit_allocs(
                            req_total,
                            &allocs,
                            st_int,
                            claimed_slice,
                            &mut c_count,
                            tolerance,
                        );
                        if st == "raw_point_overallocation" {
                            allocate_feature_live(
                                spec,
                                &ctx_views[spec.context_idx],
                                st_offsets,
                                st_mz,
                                st_int,
                                st_scans,
                                claimed_slice,
                                &mut c_count,
                                tolerance,
                                mz_tolerance_ppm,
                            )
                        } else {
                            st
                        }
                    }
                    FootprintStatus::NoCandidateIntensity => "no_candidate_intensity",
                    FootprintStatus::SourceScanNotFound => "source_scan_not_found",
                    FootprintStatus::ObservedPointNotFound => "observed_point_not_found",
                    FootprintStatus::InvalidProvenance => "invalid_strict_provenance",
                };
                *counts.entry(status).or_insert(0) += 1;
                if status == "accepted" {
                    accepted_ids.push(spec.feature_id);
                } else {
                    failed_ids.push(spec.feature_id);
                }
            }
        } else {
            for spec in &specs {
                let status = allocate_feature_live(
                    spec,
                    &ctx_views[spec.context_idx],
                    st_offsets,
                    st_mz,
                    st_int,
                    st_scans,
                    claimed_slice,
                    &mut c_count,
                    tolerance,
                    mz_tolerance_ppm,
                );
                *counts.entry(status).or_insert(0) += 1;
                if status == "accepted" {
                    accepted_ids.push(spec.feature_id);
                } else {
                    failed_ids.push(spec.feature_id);
                }
            }
        }

        (counts, accepted_ids, failed_ids, c_count)
    });

    let py_counts = PyDict::new(py);
    let mut sorted_keys: Vec<&str> = status_counts.keys().copied().collect();
    sorted_keys.sort_unstable();
    for k in sorted_keys {
        py_counts.set_item(k, status_counts[k])?;
    }
    let py_acc = PyList::new(py, accepted_ids)?;
    let py_fail = PyList::new(py, failed_ids)?;
    PyTuple::new(
        py,
        [
            py_counts.into_any(),
            py_acc.into_any(),
            py_fail.into_any(),
            new_claimed_count.into_pyobject(py)?.into_any(),
        ],
    )
}
