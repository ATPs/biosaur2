use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use crate::run_in_pool;

// ---------------------------------------------------------------------------
// Input extraction helper: extract flat CSR arrays from Python list[dict]
// ---------------------------------------------------------------------------

struct SpectraCsr {
    offsets: Vec<usize>,
    mz: Vec<f64>,
    intensity: Vec<f64>,
    im: Option<Vec<f64>>,
}

fn extract_spectra_csr(spectra: &Bound<'_, PyList>, use_im: bool) -> PyResult<SpectraCsr> {
    let n_scans = spectra.len();
    let mut offsets = Vec::with_capacity(n_scans + 1);
    offsets.push(0usize);

    // First pass: collect slices/arrays and compute total points
    let mut mz_arrays: Vec<Vec<f64>> = Vec::with_capacity(n_scans);
    let mut int_arrays: Vec<Vec<f64>> = Vec::with_capacity(n_scans);
    let mut im_arrays: Option<Vec<Vec<f64>>> = if use_im {
        Some(Vec::with_capacity(n_scans))
    } else {
        None
    };

    let mut total_pts = 0usize;
    for item in spectra.iter() {
        let d = item.cast::<PyDict>()?;
        let mz_obj = d
            .get_item("m/z array")?
            .ok_or_else(|| PyValueError::new_err("spectrum missing 'm/z array'"))?;
        let int_obj = d
            .get_item("intensity array")?
            .ok_or_else(|| PyValueError::new_err("spectrum missing 'intensity array'"))?;

        let mz_v = extract_f64_vec(&mz_obj)?;
        let int_v = extract_f64_vec(&int_obj)?;
        if mz_v.len() != int_v.len() {
            return Err(PyValueError::new_err(
                "m/z array and intensity array length mismatch",
            ));
        }
        total_pts += mz_v.len();
        offsets.push(total_pts);
        mz_arrays.push(mz_v);
        int_arrays.push(int_v);

        if let Some(ref mut ims) = im_arrays {
            let im_obj = d
                .get_item("mean inverse reduced ion mobility array")?
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "spectrum missing 'mean inverse reduced ion mobility array'",
                    )
                })?;
            ims.push(extract_f64_vec(&im_obj)?);
        }
    }

    let mut mz = Vec::with_capacity(total_pts);
    let mut intensity = Vec::with_capacity(total_pts);
    for (m, v) in mz_arrays.into_iter().zip(int_arrays.into_iter()) {
        mz.extend_from_slice(&m);
        intensity.extend_from_slice(&v);
    }
    let im = im_arrays.map(|arrs| {
        let mut out = Vec::with_capacity(total_pts);
        for a in arrs {
            out.extend_from_slice(&a);
        }
        out
    });

    Ok(SpectraCsr {
        offsets,
        mz,
        intensity,
        im,
    })
}

fn extract_f64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        if let Ok(slice) = arr.as_slice() {
            return Ok(slice.to_vec());
        }
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        if let Ok(slice) = arr.as_slice() {
            return Ok(slice.iter().map(|&v| v as f64).collect());
        }
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    obj.extract::<Vec<f64>>()
}

// ---------------------------------------------------------------------------
// Phase 1 + 2: Exact parallel detect_hills matching cutils.pyx
// ---------------------------------------------------------------------------

struct ScanPrep {
    /// Peak indices sorted by descending intensity (matching np.argsort(int)[::-1])
    sorted_order: Vec<u32>,
    /// m/z bin for each entry in sorted_order
    mz_bins_sorted: Vec<i32>,
    /// IM bin for each entry in sorted_order (empty if paseftol == 0)
    im_bins_sorted: Vec<i32>,
    /// (mz_bin, peak_idx) stably sorted by mz_bin (preserving descending intensity order within each bin)
    mz_bin_index: Vec<(i32, u32)>,
    /// (im_bin, peak_idx) stably sorted by im_bin (empty if paseftol == 0)
    im_bin_index: Vec<(i32, u32)>,
}

#[inline]
fn lookup_bin_range(bin_index: &[(i32, u32)], bin: i32) -> &[(i32, u32)] {
    let lo = bin_index.partition_point(|&(b, _)| b < bin);
    let hi = lo + bin_index[lo..].partition_point(|&(b, _)| b == bin);
    &bin_index[lo..hi]
}

#[inline]
fn bin_contains(bin_index: &[(i32, u32)], bin: i32, peak_idx: u32) -> bool {
    let slice = lookup_bin_range(bin_index, bin);
    slice.iter().any(|&(_, idx)| idx == peak_idx)
}

fn prepare_scan(
    mz: &[f64],
    intensity: &[f64],
    im: Option<&[f64]>,
    mz_step_f32: f32,
    paseftol_f32: f32,
) -> ScanPrep {
    let n = mz.len();
    let mut order: Vec<u32> = (0..n as u32).collect();
    // Sort by descending intensity, with descending point index as a deterministic
    // tie-break. NumPy's default argsort does not guarantee the same tie order.
    order.sort_by(|&a, &b| {
        intensity[b as usize]
            .total_cmp(&intensity[a as usize])
            .then_with(|| b.cmp(&a))
    });

    let mz_step_f64 = mz_step_f32 as f64;
    let mut mz_bins_sorted = Vec::with_capacity(n);
    let mut mz_bin_index = Vec::with_capacity(n);
    for &idx in &order {
        let bin = (mz[idx as usize] / mz_step_f64) as i32;
        mz_bins_sorted.push(bin);
        mz_bin_index.push((bin, idx));
    }
    // Stable sort by bin keeps insertion order (descending intensity) inside each bin!
    mz_bin_index.sort_by_key(|&(b, _)| b);

    let (im_bins_sorted, im_bin_index) = if let Some(im_s) = im {
        let pt_f64 = paseftol_f32 as f64;
        let mut im_bins = Vec::with_capacity(n);
        let mut im_idx = Vec::with_capacity(n);
        for &idx in &order {
            let bin = (im_s[idx as usize] / pt_f64) as i32;
            im_bins.push(bin);
            im_idx.push((bin, idx));
        }
        im_idx.sort_by_key(|&(b, _)| b);
        (im_bins, im_idx)
    } else {
        (Vec::new(), Vec::new())
    };

    ScanPrep {
        sorted_order: order,
        mz_bins_sorted,
        im_bins_sorted,
        mz_bin_index,
        im_bin_index,
    }
}

struct DetectHillsResult {
    hill_ids: Vec<i64>,
    mass_diffs: Vec<f32>,
    /// Per-point flag: true if point matched a peak in prev scan (for hill calib length filter)
    /// Actually `total_mass_diff` in cutils only appends when best_idx_prev != -1!
    /// Wait: check main.py:1050! In main.py:1050, `len(total_mass_diff)` is compared against
    /// `idx_minl` which has length `len(hills_idx_array)` — wait no, check main.py:1052!
    /// `total_mass_diff` has 1 entry per matched link, while `hills_idx_array` has 1 entry per point!
    /// We preserve the exact `total_mass_diff` vector (exact same elements and order as cutils)!
    unique_hill_count: usize,
}

fn detect_hills_core(
    offsets: &[usize],
    mz: &[f64],
    intensity: &[f64],
    im: Option<&[f64]>,
    htol: f64,
    mz_step: f64,
    paseftol: f64,
    md_correction_int: i32,
    collect_mass_diff: bool,
    workers: usize,
) -> PyResult<DetectHillsResult> {
    let n_scans = offsets.len().saturating_sub(1);
    let total_pts = mz.len();
    if n_scans == 0 || total_pts == 0 {
        return Ok(DetectHillsResult {
            hill_ids: Vec::new(),
            mass_diffs: Vec::new(),
            unique_hill_count: 0,
        });
    }

    let mz_step_f32 = mz_step as f32;
    let paseftol_f32 = paseftol as f32;
    let hill_mass_accuracy = htol as f32;
    let use_im = paseftol_f32 > 0.0 && im.is_some();

    run_in_pool(workers, || {
        // Step A: Prepare per-scan sorted indices and bin lookups in parallel
        let preps: Vec<ScanPrep> = (0..n_scans)
            .into_par_iter()
            .map(|s| {
                let start = offsets[s];
                let end = offsets[s + 1];
                let im_slice = if use_im {
                    im.map(|a| &a[start..end])
                } else {
                    None
                };
                prepare_scan(
                    &mz[start..end],
                    &intensity[start..end],
                    im_slice,
                    mz_step_f32,
                    paseftol_f32,
                )
            })
            .collect();

        // Step B: Match each scan `s` (1..n_scans) against scan `s-1` in parallel!
        // Because `banned_prev_idx_set` resets every scan, every pair (s-1, s) is 100% independent!
        let scan_matches: Vec<(Vec<i32>, Vec<f32>)> = (1..n_scans)
            .into_par_iter()
            .map(|s| {
                let cur_start = offsets[s];
                let cur_end = offsets[s + 1];
                let prev_start = offsets[s - 1];
                let prev_end = offsets[s];

                let cur_mz = &mz[cur_start..cur_end];
                let prev_mz = &mz[prev_start..prev_end];
                let prev_int = &intensity[prev_start..prev_end];

                let cur_prep = &preps[s];
                let prev_prep = &preps[s - 1];

                let mut matched_prev = vec![-1i32; cur_mz.len()];
                let mut local_diffs = if collect_mass_diff {
                    Vec::with_capacity(cur_mz.len())
                } else {
                    Vec::new()
                };
                let mut banned_prev = vec![false; prev_mz.len()];

                for k in 0..cur_prep.sorted_order.len() {
                    let idx = cur_prep.sorted_order[k] as usize;
                    let fm = cur_prep.mz_bins_sorted[k];

                    let s_mid = lookup_bin_range(&prev_prep.mz_bin_index, fm);
                    let s_lo = lookup_bin_range(&prev_prep.mz_bin_index, fm - 1);
                    let s_hi = lookup_bin_range(&prev_prep.mz_bin_index, fm + 1);
                    if s_mid.is_empty() && s_lo.is_empty() && s_hi.is_empty() {
                        continue;
                    }

                    let fi = if use_im {
                        cur_prep.im_bins_sorted[k]
                    } else {
                        0
                    };

                    let mz_cur = cur_mz[idx] as f32;
                    let mz_cur_f64 = mz_cur as f64;
                    let koeff: f64 = match md_correction_int {
                        1 => (600.0 / mz_cur_f64).sqrt(),
                        2 => 1.0,
                        3 => 600.0 / mz_cur_f64,
                        _ => (600.0 / mz_cur_f64).sqrt(),
                    };

                    let mut best_intensity: f32 = 0.0;
                    let mut best_idx_prev: i32 = -1;
                    let mut best_mass_diff_with_sign: f32 = 0.0;

                    // Iterate fm, then fm - 1, then fm + 1 (exact cutils.pyx order!)
                    for bin_slice in [s_mid, s_lo, s_hi] {
                        for &(_, idx_prev_u32) in bin_slice {
                            let idx_prev = idx_prev_u32 as usize;
                            if banned_prev[idx_prev] {
                                continue;
                            }
                            if use_im {
                                let in_im = bin_contains(&prev_prep.im_bin_index, fi - 1, idx_prev_u32)
                                    || bin_contains(&prev_prep.im_bin_index, fi, idx_prev_u32)
                                    || bin_contains(&prev_prep.im_bin_index, fi + 1, idx_prev_u32);
                                if !in_im {
                                    continue;
                                }
                            }
                            let cur_intensity = prev_int[idx_prev] as f32;
                            let diff_raw = ((mz_cur_f64 - prev_mz[idx_prev]) / mz_cur_f64 * 1e6) as f32;
                            let cur_mass_diff_with_sign = ((diff_raw as f64) * koeff) as f32;
                            let cur_mass_diff = cur_mass_diff_with_sign.abs();
                            if cur_mass_diff <= hill_mass_accuracy
                                && cur_intensity >= best_intensity
                            {
                                best_mass_diff_with_sign = cur_mass_diff_with_sign;
                                best_intensity = cur_intensity;
                                best_idx_prev = idx_prev as i32;
                            }
                        }
                    }

                    if best_idx_prev != -1 {
                        banned_prev[best_idx_prev as usize] = true;
                        matched_prev[idx] = best_idx_prev;
                        if collect_mass_diff {
                            local_diffs.push(best_mass_diff_with_sign);
                        }
                    }
                }

                (matched_prev, local_diffs)
            })
            .collect();

        // Step C: Linear label propagation (100% identical to cutils.pyx!)
        let mut hill_ids: Vec<i64> = Vec::with_capacity(total_pts);
        let n0 = offsets[1] - offsets[0];
        for i in 0..n0 {
            hill_ids.push(i as i64);
        }
        let mut unique_hill_count = n0;
        let mut mass_diffs: Vec<f32> = Vec::new();

        for (s_minus_1, (matched_prev, local_diffs)) in scan_matches.into_iter().enumerate() {
            let s = s_minus_1 + 1;
            let prev_off = offsets[s - 1];
            let cur_off = offsets[s];
            for (idx, &mp) in matched_prev.iter().enumerate() {
                if mp >= 0 {
                    let parent_id = hill_ids[prev_off + mp as usize];
                    hill_ids.push(parent_id);
                } else {
                    hill_ids.push((cur_off + idx) as i64);
                    unique_hill_count += 1;
                }
            }
            if collect_mass_diff {
                mass_diffs.extend_from_slice(&local_diffs);
            }
        }

        DetectHillsResult {
            hill_ids,
            mass_diffs,
            unique_hill_count,
        }
    })
}

// ---------------------------------------------------------------------------
// Fused O(N) grouping + Rayon peak splitting + Rayon hill processing + CSR index
// ---------------------------------------------------------------------------

#[inline]
fn hill_range_max(values: &[f64], start: usize, stop: usize) -> f64 {
    let mut largest = values[start];
    for &v in &values[start + 1..stop] {
        if v > largest {
            largest = v;
        }
    }
    largest
}

#[inline]
fn hill_valley_ratio(peak: f64, valley: f64) -> f64 {
    peak / valley
}

/// Exact port of `cutils.pyx:_hill_valley_splits` + `meanfilt(..., 3)`.
fn compute_hill_valley_splits(
    intensities: &[f64],
    minimum_length: usize,
    valley_factor: f32,
) -> Vec<usize> {
    let hill_length = intensities.len();
    if hill_length < 2 * minimum_length {
        return Vec::new();
    }

    // Exact `meanfilt(intensities, 3)`: 7-tap boxcar kernel (1/7), mode='same', clip >= 0
    let inv7 = 1.0_f64 / 7.0_f64;
    let mut smoothed = vec![0.0f64; hill_length];
    let mut finite = true;
    for i in 0..hill_length {
        let lo = i.saturating_sub(3);
        let hi = (i + 4).min(hill_length);
        let mut acc = 0.0f64;
        for &v in &intensities[lo..hi] {
            acc += v * inv7;
        }
        if acc < 0.0 {
            acc = 0.0;
        }
        if !acc.is_finite() {
            finite = false;
        }
        smoothed[i] = acc;
    }

    let n = hill_length;
    let scan_start = minimum_length - 1;
    let scan_end = hill_length - minimum_length;
    let vf = valley_factor as f64;

    let mut right_peaks = Vec::new();
    let mut left_peak = 0.0f64;
    if finite {
        right_peaks.resize(n, 0.0f64);
        right_peaks[n - 1] = smoothed[n - 1];
        for idx in (scan_start + 1..n - 1).rev() {
            let cur = smoothed[idx];
            let nxt = right_peaks[idx + 1];
            right_peaks[idx] = if cur > nxt { cur } else { nxt };
        }
        left_peak = hill_range_max(&smoothed, 0, scan_start);
    }

    let mut start = 0usize;
    let mut valleys: Vec<usize> = Vec::new();
    let mut recheck: Vec<usize> = Vec::new();
    let mut best_score: f32 = 0.0;

    for idx in scan_start..=scan_end {
        if let Some(&last_valley) = valleys.last() {
            let last_recheck = *recheck.last().unwrap();
            if idx >= minimum_length + last_recheck {
                if finite && start != last_valley {
                    left_peak = hill_range_max(&smoothed, last_valley, idx);
                }
                start = last_valley;
            }
        }
        if !finite {
            left_peak = hill_range_max(&smoothed, start, idx);
        }
        let valley = smoothed[idx];
        let left_ratio = hill_valley_ratio(left_peak, valley);
        if left_ratio >= vf {
            let r_peak = if finite {
                right_peaks[idx + 1]
            } else {
                hill_range_max(&smoothed, idx + 1, n)
            };
            let right_ratio = hill_valley_ratio(r_peak, valley);
            if right_ratio >= vf {
                let score = (left_ratio * right_ratio) as f32;
                let candidate = idx + usize::from(left_ratio > right_ratio);
                if candidate >= minimum_length && candidate <= scan_end {
                    if valleys.is_empty() || candidate >= *valleys.last().unwrap() + minimum_length {
                        valleys.push(candidate);
                        recheck.push(idx);
                        best_score = score;
                    } else if score > best_score {
                        let last_i = valleys.len() - 1;
                        valleys[last_i] = candidate;
                        recheck[last_i] = idx;
                        best_score = score;
                    }
                }
            }
        }

        if finite && valley > left_peak {
            left_peak = valley;
        }
    }

    let mut splits = Vec::new();
    for i in 0..valleys.len() {
        let candidate = valleys[i];
        let following_valley = if i + 1 < valleys.len() {
            valleys[i + 1]
        } else {
            hill_length
        };
        let idx = recheck[i];
        let end = (following_valley + 1).min(n);
        let right_ratio = hill_valley_ratio(hill_range_max(&smoothed, idx + 1, end), smoothed[idx]);
        if right_ratio >= vf {
            splits.push(candidate);
        }
    }
    splits
}

struct ProcessedHillsOut {
    // Hill-level arrays (length H)
    hill_ids_unique: Vec<i64>,
    mz_median: Vec<f32>,
    im_median: Option<Vec<f32>>,
    lengths: Vec<i32>,
    apex_intensity: Vec<f64>,
    apex_scan: Vec<i32>,
    sqrt_of_i: Vec<f64>,
    scan_first: Vec<i32>,
    scan_last: Vec<i32>,
    // Point-level CSR arrays (length H+1 and P)
    csr_offsets: Vec<i64>,
    csr_scans: Vec<i32>,
    csr_mz: Vec<f64>,
    csr_intensity: Vec<f64>,
    csr_im: Option<Vec<f64>>,
    // Flat m/z bin CSR index
    mz_bin_min: i32,
    mz_bin_offsets: Vec<i64>,
    mz_bin_hills: Vec<i32>,
    // Optional IM bin CSR index
    im_bin_min: i32,
    im_bin_offsets: Vec<i64>,
    im_bin_hills: Vec<i32>,
    // Diagnostics
    pre_split_hill_count: usize,
    next_hill_id: i64,
}

fn build_bin_csr(bins: &[i32]) -> (i32, Vec<i64>, Vec<i32>) {
    if bins.is_empty() {
        return (0, vec![0i64], Vec::new());
    }
    let min_b = *bins.iter().min().unwrap() - 1;
    let max_b = *bins.iter().max().unwrap() + 1;
    let span = (max_b as i64 - min_b as i64 + 1) as usize;
    let mut counts = vec![0i64; span];
    for &b in bins {
        let base = (b - min_b) as usize;
        counts[base - 1] += 1;
        counts[base] += 1;
        counts[base + 1] += 1;
    }
    let mut offsets = Vec::with_capacity(span + 1);
    offsets.push(0i64);
    let mut running = 0i64;
    for &c in &counts {
        running += c;
        offsets.push(running);
    }
    let mut cursor = offsets[..span].to_vec();
    let mut hills = vec![0i32; running as usize];
    for (idx, &b) in bins.iter().enumerate() {
        let h = idx as i32;
        let base = (b - min_b) as usize;
        for slot in [base - 1, base, base + 1] {
            let pos = cursor[slot] as usize;
            hills[pos] = h;
            cursor[slot] += 1;
        }
    }
    (min_b, offsets, hills)
}

fn detect_split_process_core(
    offsets: &[usize],
    mz: &[f64],
    intensity: &[f64],
    im: Option<&[f64]>,
    htol: f64,
    mz_step: f64,
    paseftol: f64,
    md_correction_int: i32,
    minlh: usize,
    hvf: f32,
    first_hill_id: i64,
    workers: usize,
) -> PyResult<ProcessedHillsOut> {
    let n_scans = offsets.len().saturating_sub(1);
    let total_pts = mz.len();
    let use_im = (paseftol as f32) > 0.0 && im.is_some();

    let det = detect_hills_core(
        offsets,
        mz,
        intensity,
        im,
        htol,
        mz_step,
        paseftol,
        md_correction_int,
        false,
        workers,
    )?;
    let pre_split_hill_count = det.unique_hill_count;
    if total_pts == 0 || pre_split_hill_count == 0 {
        return Ok(ProcessedHillsOut {
            hill_ids_unique: Vec::new(),
            mz_median: Vec::new(),
            im_median: if use_im { Some(Vec::new()) } else { None },
            lengths: Vec::new(),
            apex_intensity: Vec::new(),
            apex_scan: Vec::new(),
            sqrt_of_i: Vec::new(),
            scan_first: Vec::new(),
            scan_last: Vec::new(),
            csr_offsets: vec![0],
            csr_scans: Vec::new(),
            csr_mz: Vec::new(),
            csr_intensity: Vec::new(),
            csr_im: if use_im { Some(Vec::new()) } else { None },
            mz_bin_min: 0,
            mz_bin_offsets: vec![0],
            mz_bin_hills: Vec::new(),
            im_bin_min: 0,
            im_bin_offsets: vec![0],
            im_bin_hills: Vec::new(),
            pre_split_hill_count,
            next_hill_id: first_hill_id,
        });
    }

    let min_len = minlh.max(1);
    let min_split_len = minlh.max(2);
    let mz_step_f32 = mz_step as f32;
    let paseftol_f32 = paseftol as f32;

    run_in_pool(workers, || {
        // Step 1: O(N) counting sort of raw hill IDs (every hill_id is in 0..total_pts).
        let mut raw_counts = vec![0u32; total_pts];
        for &hid in &det.hill_ids {
            raw_counts[hid as usize] += 1;
        }

        // Collect retained raw hills (count >= minlh) in ascending hill_id order!
        let mut hid_to_compact = vec![u32::MAX; total_pts];
        let mut raw_offsets: Vec<usize> = Vec::new();
        raw_offsets.push(0);
        let mut retained_pts = 0usize;
        let mut raw_hill_count = 0u32;
        for (hid, &cnt) in raw_counts.iter().enumerate() {
            if (cnt as usize) >= min_len {
                hid_to_compact[hid] = raw_hill_count;
                raw_hill_count += 1;
                retained_pts += cnt as usize;
                raw_offsets.push(retained_pts);
            }
        }
        drop(raw_counts);

        if raw_hill_count == 0 {
            return ProcessedHillsOut {
                hill_ids_unique: Vec::new(),
                mz_median: Vec::new(),
                im_median: if use_im { Some(Vec::new()) } else { None },
                lengths: Vec::new(),
                apex_intensity: Vec::new(),
                apex_scan: Vec::new(),
                sqrt_of_i: Vec::new(),
                scan_first: Vec::new(),
                scan_last: Vec::new(),
                csr_offsets: vec![0],
                csr_scans: Vec::new(),
                csr_mz: Vec::new(),
                csr_intensity: Vec::new(),
                csr_im: if use_im { Some(Vec::new()) } else { None },
                mz_bin_min: 0,
                mz_bin_offsets: vec![0],
                mz_bin_hills: Vec::new(),
                im_bin_min: 0,
                im_bin_offsets: vec![0],
                im_bin_hills: Vec::new(),
                pre_split_hill_count,
                next_hill_id: first_hill_id,
            };
        }

        // Scatter points in scan order -> every hill's points are strictly sorted by scan!
        let mut raw_scans = vec![0i32; retained_pts];
        let mut raw_mz = vec![0.0f64; retained_pts];
        let mut raw_int = vec![0.0f64; retained_pts];
        let mut raw_im = if use_im {
            vec![0.0f64; retained_pts]
        } else {
            Vec::new()
        };
        let mut cursor = raw_offsets[..raw_hill_count as usize].to_vec();
        let im_ref = im.unwrap_or(&[]);

        for s in 0..n_scans {
            let s_i32 = s as i32;
            let start = offsets[s];
            let end = offsets[s + 1];
            for pos in start..end {
                let hid = det.hill_ids[pos] as usize;
                let compact = hid_to_compact[hid];
                if compact == u32::MAX {
                    continue;
                }
                let dst = cursor[compact as usize];
                cursor[compact as usize] = dst + 1;
                raw_scans[dst] = s_i32;
                raw_mz[dst] = mz[pos];
                raw_int[dst] = intensity[pos];
                if use_im {
                    raw_im[dst] = im_ref[pos];
                }
            }
        }
        drop(hid_to_compact);
        drop(cursor);

        // Step 2: Parallel peak splitting on all retained raw hills!
        // Avoid heap-allocating 2M single-element Vecs for unsplit hills.
        enum SplitOut {
            Empty,
            Single(usize, usize),
            Multi(Vec<(usize, usize)>),
        }

        let sub_ranges_per_hill: Vec<SplitOut> = (0..raw_hill_count as usize)
            .into_par_iter()
            .map(|h| {
                let s = raw_offsets[h];
                let e = raw_offsets[h + 1];
                let hlen = e - s;
                if hlen < 2 * min_split_len {
                    return SplitOut::Single(s, e);
                }
                let splits = compute_hill_valley_splits(&raw_int[s..e], min_split_len, hvf);
                if splits.is_empty() {
                    return SplitOut::Single(s, e);
                }
                let mut parts = Vec::with_capacity(splits.len() + 1);
                let mut prev = 0usize;
                for sp in splits {
                    if sp > prev && (sp - prev) >= min_len {
                        parts.push((s + prev, s + sp));
                    }
                    prev = sp;
                }
                if hlen > prev && (hlen - prev) >= min_len {
                    parts.push((s + prev, e));
                }
                match parts.len() {
                    0 => SplitOut::Empty,
                    1 => SplitOut::Single(parts[0].0, parts[0].1),
                    _ => SplitOut::Multi(parts),
                }
            })
            .collect();

        // Flatten retained sub-hill ranges (preserving exact original split order!)
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(raw_hill_count as usize + 65536);
        let mut final_total_pts = 0usize;
        let mut any_dropped = false;
        for out in sub_ranges_per_hill {
            match out {
                SplitOut::Empty => {}
                SplitOut::Single(s, e) => {
                    final_total_pts += e - s;
                    ranges.push((s, e));
                }
                SplitOut::Multi(parts) => {
                    for (s, e) in parts {
                        final_total_pts += e - s;
                        ranges.push((s, e));
                    }
                }
            }
        }
        if final_total_pts != retained_pts {
            any_dropped = true;
        }

        let h_count = ranges.len();
        if h_count == 0 {
            return ProcessedHillsOut {
                hill_ids_unique: Vec::new(),
                mz_median: Vec::new(),
                im_median: if use_im { Some(Vec::new()) } else { None },
                lengths: Vec::new(),
                apex_intensity: Vec::new(),
                apex_scan: Vec::new(),
                sqrt_of_i: Vec::new(),
                scan_first: Vec::new(),
                scan_last: Vec::new(),
                csr_offsets: vec![0],
                csr_scans: Vec::new(),
                csr_mz: Vec::new(),
                csr_intensity: Vec::new(),
                csr_im: if use_im { Some(Vec::new()) } else { None },
                mz_bin_min: 0,
                mz_bin_offsets: vec![0],
                mz_bin_hills: Vec::new(),
                im_bin_min: 0,
                im_bin_offsets: vec![0],
                im_bin_hills: Vec::new(),
                pre_split_hill_count,
                next_hill_id: first_hill_id,
            };
        }

        // Step 3: Build final CSR point arrays (zero-copy reuse raw_* if no sub-hill points dropped!)
        let (csr_offsets, csr_scans, csr_mz, csr_intensity, csr_im) = if !any_dropped {
            let mut offs = Vec::with_capacity(h_count + 1);
            offs.push(0i64);
            for &(s, e) in &ranges {
                let prev = *offs.last().unwrap();
                offs.push(prev + (e - s) as i64);
            }
            (
                offs,
                raw_scans,
                raw_mz,
                raw_int,
                if use_im { Some(raw_im) } else { None },
            )
        } else {
            let mut offs = Vec::with_capacity(h_count + 1);
            offs.push(0i64);
            let mut f_scans = Vec::with_capacity(final_total_pts);
            let mut f_mz = Vec::with_capacity(final_total_pts);
            let mut f_int = Vec::with_capacity(final_total_pts);
            let mut f_im = if use_im {
                Vec::with_capacity(final_total_pts)
            } else {
                Vec::new()
            };
            for &(s, e) in &ranges {
                f_scans.extend_from_slice(&raw_scans[s..e]);
                f_mz.extend_from_slice(&raw_mz[s..e]);
                f_int.extend_from_slice(&raw_int[s..e]);
                if use_im {
                    f_im.extend_from_slice(&raw_im[s..e]);
                }
                offs.push(f_scans.len() as i64);
            }
            (
                offs,
                f_scans,
                f_mz,
                f_int,
                if use_im { Some(f_im) } else { None },
            )
        };
        drop(ranges);

        // Step 4: Parallel per-hill summary statistics (exact f32 mz_median matching cutils.pyx!)
        struct HillStats {
            mz_med: f32,
            im_med: f32,
            len: i32,
            apex_int: f64,
            apex_scan: i32,
            sqrt_i: f64,
            scan_first: i32,
            scan_last: i32,
            mz_bin: i32,
            im_bin: i32,
        }

        let csr_im_slice = csr_im.as_deref().unwrap_or(&[]);
        let stats: Vec<HillStats> = (0..h_count)
            .into_par_iter()
            .map(|h| {
                let s = csr_offsets[h] as usize;
                let e = csr_offsets[h + 1] as usize;
                let len = (e - s) as i32;
                let mut mz_med_acc: f32 = 0.0;
                let mut i_sum_f32: f32 = 0.0;
                let mut sq_sum: f64 = 0.0;
                let mut apex_int: f64 = csr_intensity[s];
                let mut apex_scan: i32 = csr_scans[s];
                let mut im_num_f64: f64 = 0.0;
                let mut im_den_f64: f64 = 0.0;

                for p in s..e {
                    let mv = csr_mz[p];
                    let iv = csr_intensity[p];
                    let mv32 = mv as f32;
                    let iv32 = iv as f32;
                    mz_med_acc += mv32 * iv32;
                    i_sum_f32 += iv32;
                    sq_sum += iv * iv;
                    if iv > apex_int {
                        apex_int = iv;
                        apex_scan = csr_scans[p];
                    }
                    if use_im {
                        im_num_f64 += csr_im_slice[p] * iv;
                        im_den_f64 += iv;
                    }
                }
                let mz_med = mz_med_acc / i_sum_f32;
                let im_med = if use_im {
                    (im_num_f64 / im_den_f64) as f32
                } else {
                    0.0f32
                };
                // Match cutils.pyx:1411 `int(mz_median / mz_step)` (f32 / f32 under cdivision(True))
                let mz_bin = (mz_med / mz_step_f32) as i32;
                let im_bin = if use_im {
                    (im_med / paseftol_f32) as i32
                } else {
                    0
                };
                HillStats {
                    mz_med,
                    im_med,
                    len,
                    apex_int,
                    apex_scan,
                    sqrt_i: sq_sum.sqrt(),
                    scan_first: csr_scans[s],
                    scan_last: csr_scans[e - 1],
                    mz_bin,
                    im_bin,
                }
            })
            .collect();

        let mut mz_median = Vec::with_capacity(h_count);
        let mut im_median = if use_im {
            Some(Vec::with_capacity(h_count))
        } else {
            None
        };
        let mut lengths = Vec::with_capacity(h_count);
        let mut apex_intensity = Vec::with_capacity(h_count);
        let mut apex_scan = Vec::with_capacity(h_count);
        let mut sqrt_of_i = Vec::with_capacity(h_count);
        let mut scan_first = Vec::with_capacity(h_count);
        let mut scan_last = Vec::with_capacity(h_count);
        let mut mz_bins = Vec::with_capacity(h_count);
        let mut im_bins = if use_im {
            Vec::with_capacity(h_count)
        } else {
            Vec::new()
        };

        for st in stats {
            mz_median.push(st.mz_med);
            if let Some(ref mut im_m) = im_median {
                im_m.push(st.im_med);
            }
            lengths.push(st.len);
            apex_intensity.push(st.apex_int);
            apex_scan.push(st.apex_scan);
            sqrt_of_i.push(st.sqrt_i);
            scan_first.push(st.scan_first);
            scan_last.push(st.scan_last);
            mz_bins.push(st.mz_bin);
            if use_im {
                im_bins.push(st.im_bin);
            }
        }

        // Step 5: Deterministic hill IDs matching `hills.py:assign_deterministic_hill_ids`
        // `np.lexsort((lengths, ends, starts, mz))` -> primary=mz, then start, then end, then length
        let mut order: Vec<usize> = (0..h_count).collect();
        order.par_sort_by(|&a, &b| {
            (mz_median[a] as f64)
                .total_cmp(&(mz_median[b] as f64))
                .then_with(|| scan_first[a].cmp(&scan_first[b]))
                .then_with(|| scan_last[a].cmp(&scan_last[b]))
                .then_with(|| lengths[a].cmp(&lengths[b]))
                .then_with(|| a.cmp(&b))
        });
        let mut hill_ids_unique = vec![0i64; h_count];
        for (rank, &idx) in order.iter().enumerate() {
            hill_ids_unique[idx] = first_hill_id + rank as i64;
        }
        let next_hill_id = first_hill_id + h_count as i64;

        // Step 6: Build compact CSR bin indices
        let (mz_bin_min, mz_bin_offsets, mz_bin_hills) = build_bin_csr(&mz_bins);
        let (im_bin_min, im_bin_offsets, im_bin_hills) = if use_im {
            build_bin_csr(&im_bins)
        } else {
            (0, vec![0i64], Vec::new())
        };

        ProcessedHillsOut {
            hill_ids_unique,
            mz_median,
            im_median,
            lengths,
            apex_intensity,
            apex_scan,
            sqrt_of_i,
            scan_first,
            scan_last,
            csr_offsets,
            csr_scans,
            csr_mz,
            csr_intensity,
            csr_im,
            mz_bin_min,
            mz_bin_offsets,
            mz_bin_hills,
            im_bin_min,
            im_bin_offsets,
            im_bin_hills,
            pre_split_hill_count,
            next_hill_id,
        }
    })
}

// ---------------------------------------------------------------------------
// PyO3 entry points
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (spectra, htol, mz_step, paseftol=0.0, md_correction_int=1, collect_mass_diff=true, workers=1))]
pub fn detect_hills_native<'py>(
    py: Python<'py>,
    spectra: &Bound<'py, PyList>,
    htol: f64,
    mz_step: f64,
    paseftol: f64,
    md_correction_int: i32,
    collect_mass_diff: bool,
    workers: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let use_im = (paseftol as f32) > 0.0;
    let csr = extract_spectra_csr(spectra, use_im)?;
    let det = py.detach(move || {
        detect_hills_core(
            &csr.offsets,
            &csr.mz,
            &csr.intensity,
            csr.im.as_deref(),
            htol,
            mz_step,
            paseftol,
            md_correction_int,
            collect_mass_diff,
            workers,
        )
    })?;

    let out = PyDict::new(py);
    out.set_item("hills_idx_array", PyArray1::from_vec(py, det.hill_ids))?;
    out.set_item("mass_diffs", PyArray1::from_vec(py, det.mass_diffs))?;
    out.set_item("unique_hill_count", det.unique_hill_count)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (spectra, htol, mz_step, paseftol, md_correction_int, minlh, hvf, first_hill_id=1, workers=1))]
#[allow(clippy::too_many_arguments)]
pub fn detect_and_process_hills_native<'py>(
    py: Python<'py>,
    spectra: &Bound<'py, PyList>,
    htol: f64,
    mz_step: f64,
    paseftol: f64,
    md_correction_int: i32,
    minlh: usize,
    hvf: f32,
    first_hill_id: i64,
    workers: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let use_im = (paseftol as f32) > 0.0;
    let csr = extract_spectra_csr(spectra, use_im)?;
    let res = py.detach(move || {
        detect_split_process_core(
            &csr.offsets,
            &csr.mz,
            &csr.intensity,
            csr.im.as_deref(),
            htol,
            mz_step,
            paseftol,
            md_correction_int,
            minlh,
            hvf,
            first_hill_id,
            workers,
        )
    })?;

    let out = PyDict::new(py);
    out.set_item(
        "hills_idx_array_unique",
        PyArray1::from_vec(py, res.hill_ids_unique),
    )?;
    out.set_item("hills_mz_median", PyArray1::from_vec(py, res.mz_median))?;
    if let Some(im_med) = res.im_median {
        out.set_item("hills_im_median", PyArray1::from_vec(py, im_med))?;
    }
    out.set_item("hills_lengths", PyArray1::from_vec(py, res.lengths))?;
    out.set_item(
        "hills_intensity_apex",
        PyArray1::from_vec(py, res.apex_intensity),
    )?;
    out.set_item("hills_scan_apex", PyArray1::from_vec(py, res.apex_scan))?;
    out.set_item("hill_sqrt_of_i", PyArray1::from_vec(py, res.sqrt_of_i))?;
    out.set_item("_csr_scan_first", PyArray1::from_vec(py, res.scan_first))?;
    out.set_item("_csr_scan_last", PyArray1::from_vec(py, res.scan_last))?;
    out.set_item("_csr_offsets", PyArray1::from_vec(py, res.csr_offsets))?;
    out.set_item("_csr_scans", PyArray1::from_vec(py, res.csr_scans))?;
    out.set_item("_csr_mz", PyArray1::from_vec(py, res.csr_mz))?;
    out.set_item("_csr_intensity", PyArray1::from_vec(py, res.csr_intensity))?;
    if let Some(im_pts) = res.csr_im {
        out.set_item("_csr_im", PyArray1::from_vec(py, im_pts))?;
    }
    out.set_item("_mz_bin_min", res.mz_bin_min)?;
    out.set_item(
        "_mz_bin_offsets",
        PyArray1::from_vec(py, res.mz_bin_offsets),
    )?;
    out.set_item("_mz_bin_hills", PyArray1::from_vec(py, res.mz_bin_hills))?;
    if use_im {
        out.set_item("_im_bin_min", res.im_bin_min)?;
        out.set_item(
            "_im_bin_offsets",
            PyArray1::from_vec(py, res.im_bin_offsets),
        )?;
        out.set_item("_im_bin_hills", PyArray1::from_vec(py, res.im_bin_hills))?;
    }
    out.set_item("_pre_split_hill_count", res.pre_split_hill_count)?;
    out.set_item("_next_hill_id", res.next_hill_id)?;
    Ok(out)
}
