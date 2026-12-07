use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rayon::prelude::*;

use crate::run_in_pool;

// ---------------------------------------------------------------------------
// Exact port of hybrid_strict.py:_strict_trace_grid + _quant_row
// ---------------------------------------------------------------------------

const QUALITY_FLAG_TWO_POINT_QUANT: i64 = 0x0004;
const QUALITY_FLAG_RAW_BASELINE_FALLBACK: i64 = 0x0008;

#[inline]
fn median_small(slice: &[f64]) -> f64 {
    match slice.len() {
        0 => 0.0,
        1 => slice[0],
        2 => 0.5 * (slice[0] + slice[1]),
        3 => {
            let (mut a, mut b, mut c) = (slice[0], slice[1], slice[2]);
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            if b > c {
                std::mem::swap(&mut b, &mut c);
            }
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            b
        }
        _ => {
            let mut v = slice.to_vec();
            v.sort_by(|x, y| x.total_cmp(y));
            let m = v.len() / 2;
            if v.len() % 2 == 1 {
                v[m]
            } else {
                0.5 * (v[m - 1] + v[m])
            }
        }
    }
}

#[inline]
fn trapz_slice(y: &[f64], x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..x.len() - 1 {
        sum += (x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2.0;
    }
    sum
}

struct StrictQuantCtx<'a> {
    offsets: &'a [i64],
    scans: &'a [i32],
    intensity: &'a [f64],
    rt_by_local: &'a [f64],
}

struct StrictQuantSpec {
    feature_id: i64,
    context_idx: usize,
    mono_idx: usize,
    iso_indices: Vec<usize>,
    quality_score: f64,
    isotope_cosine: f64,
    mass_error: f64,
    supporting_psm_count: i64,
    supporting_ms2_count: i64,
}

struct StrictQuantOut {
    feature_id: i64,
    supporting_psm_count: i64,
    supporting_ms2_count: i64,
    quant_value: Option<f64>,
    quant_status: &'static str,
    area_envelope_raw: Option<f64>,
    area_envelope_corrected: Option<f64>,
    area_mono_raw: Option<f64>,
    area_mono_corrected: Option<f64>,
    envelope_apex: Option<f64>,
    quant_envelope_area: Option<f64>,
    quant_mono_area: Option<f64>,
    quant_envelope_apex: Option<f64>,
    quality_score: f64,
    quality_flags: i64,
    points_across_peak: i64,
    rt_start_sec: Option<f64>,
    rt_apex_sec: Option<f64>,
    rt_end_sec: Option<f64>,
    isotope_cosine: f64,
    mass_error: f64,
}

#[pyfunction]
#[pyo3(signature = (
    run_id,
    origin,
    method,
    baseline,
    contexts_csr,
    specs,
    workers=1
))]
#[allow(clippy::too_many_arguments)]
pub fn quantify_strict_features_native<'py>(
    py: Python<'py>,
    run_id: &str,
    origin: &str,
    method: &str,
    baseline: &str,
    contexts_csr: &Bound<'py, PyList>,
    specs: &Bound<'py, PyList>,
    workers: usize,
) -> PyResult<Bound<'py, PyList>> {
    struct CtxGuard<'py> {
        offsets: PyReadonlyArray1<'py, i64>,
        scans: PyReadonlyArray1<'py, i32>,
        intensity: PyReadonlyArray1<'py, f64>,
        rt_by_local: PyReadonlyArray1<'py, f64>,
    }
    let mut guards = Vec::with_capacity(contexts_csr.len());
    for item in contexts_csr.iter() {
        let t = item.cast::<PyTuple>()?;
        guards.push(CtxGuard {
            offsets: t.get_item(0)?.extract()?,
            scans: t.get_item(1)?.extract()?,
            intensity: t.get_item(2)?.extract()?,
            rt_by_local: t.get_item(3)?.extract()?,
        });
    }
    let ctxs: Vec<StrictQuantCtx<'_>> = guards
        .iter()
        .map(|g| -> PyResult<StrictQuantCtx<'_>> {
            Ok(StrictQuantCtx {
                offsets: g.offsets.as_slice()?,
                scans: g.scans.as_slice()?,
                intensity: g.intensity.as_slice()?,
                rt_by_local: g.rt_by_local.as_slice()?,
            })
        })
        .collect::<PyResult<_>>()?;

    let mut feat_specs = Vec::with_capacity(specs.len());
    for item in specs.iter() {
        let t = item.cast::<PyTuple>()?;
        feat_specs.push(StrictQuantSpec {
            feature_id: t.get_item(0)?.extract()?,
            context_idx: t.get_item(1)?.extract()?,
            mono_idx: t.get_item(2)?.extract()?,
            iso_indices: t.get_item(3)?.extract()?,
            quality_score: t.get_item(4)?.extract()?,
            isotope_cosine: t.get_item(5)?.extract()?,
            mass_error: t.get_item(6)?.extract()?,
            supporting_psm_count: t.get_item(7)?.extract()?,
            supporting_ms2_count: t.get_item(8)?.extract()?,
        });
    }

    let is_edge_linear = baseline == "edge_linear";
    let method_code: u8 = match method {
        "all" | "envelope_area" => 0,
        "mono_area" => 1,
        _ => 2, // envelope_apex
    };

    let rows_out: Vec<StrictQuantOut> = py.detach(|| {
        run_in_pool(workers, || {
            feat_specs
                .par_iter()
                .map(|sp| {
                    let ctx = &ctxs[sp.context_idx];
                    let ms = ctx.offsets[sp.mono_idx] as usize;
                    let me = ctx.offsets[sp.mono_idx + 1] as usize;
                    let start_scan = ctx.scans[ms];
                    let end_scan = ctx.scans[me - 1] + 1;
                    let n_grid = (end_scan - start_scan).max(0) as usize;
                    let n_channels = 1 + sp.iso_indices.len();

                    let mut rt = Vec::with_capacity(n_grid);
                    for sc in start_scan..end_scan {
                        rt.push(ctx.rt_by_local[sc as usize]);
                    }

                    let mut matrix = vec![0.0f64; n_channels * n_grid];
                    // Fill channel 0 (monoisotope) + isotope channels
                    for ch in 0..n_channels {
                        let h_idx = if ch == 0 {
                            sp.mono_idx
                        } else {
                            sp.iso_indices[ch - 1]
                        };
                        let hs = ctx.offsets[h_idx] as usize;
                        let he = ctx.offsets[h_idx + 1] as usize;
                        let row_off = ch * n_grid;
                        for p in hs..he {
                            let pos = ctx.scans[p] - start_scan;
                            if pos >= 0 && (pos as usize) < n_grid {
                                matrix[row_off + pos as usize] = ctx.intensity[p];
                            }
                        }
                    }

                    // Count columns with any positive intensity
                    let mut observed_point_count = 0i64;
                    for col in 0..n_grid {
                        let mut any_pos = false;
                        for ch in 0..n_channels {
                            if matrix[ch * n_grid + col] > 0.0 {
                                any_pos = true;
                                break;
                            }
                        }
                        if any_pos {
                            observed_point_count += 1;
                        }
                    }

                    if n_grid < 2 {
                        let mut qflags = 0i64;
                        if observed_point_count == 2 {
                            qflags |= QUALITY_FLAG_TWO_POINT_QUANT;
                        }
                        return StrictQuantOut {
                            feature_id: sp.feature_id,
                            supporting_psm_count: sp.supporting_psm_count,
                            supporting_ms2_count: sp.supporting_ms2_count,
                            quant_value: None,
                            quant_status: "insufficient_points",
                            area_envelope_raw: None,
                            area_envelope_corrected: None,
                            area_mono_raw: None,
                            area_mono_corrected: None,
                            envelope_apex: None,
                            quant_envelope_area: None,
                            quant_mono_area: None,
                            quant_envelope_apex: None,
                            quality_score: sp.quality_score,
                            quality_flags: qflags,
                            points_across_peak: observed_point_count,
                            rt_start_sec: rt.first().copied(),
                            rt_apex_sec: None,
                            rt_end_sec: rt.last().copied(),
                            isotope_cosine: sp.isotope_cosine,
                            mass_error: sp.mass_error,
                        };
                    }

                    let mut raw_areas = vec![0.0f64; n_channels];
                    let mut corr_areas = vec![0.0f64; n_channels];
                    let edge_count = (n_grid / 5).max(1).min(3);
                    let rt_span = rt[n_grid - 1] - rt[0];
                    let rt0 = rt[0];
                    let baseline_avail = !is_edge_linear || n_grid >= 5;

                    let mut corr_matrix = vec![0.0f64; n_channels * n_grid];
                    for ch in 0..n_channels {
                        let row = &matrix[ch * n_grid..(ch + 1) * n_grid];
                        raw_areas[ch] = trapz_slice(row, &rt);
                        let left = median_small(&row[..edge_count]);
                        let right = median_small(&row[n_grid - edge_count..]);
                        let crow = &mut corr_matrix[ch * n_grid..(ch + 1) * n_grid];
                        for col in 0..n_grid {
                            let frac = (rt[col] - rt0) / rt_span;
                            let edge = left + frac * (right - left);
                            let v = row[col] - edge;
                            crow[col] = if v > 0.0 { v } else { 0.0 };
                        }
                        corr_areas[ch] = trapz_slice(crow, &rt);
                    }

                    let use_corr_init = is_edge_linear && baseline_avail;
                    let sel_mat = if use_corr_init { &corr_matrix } else { &matrix };
                    let mut apex_index = 0usize;
                    let mut apex_value = f64::NEG_INFINITY;
                    for col in 0..n_grid {
                        let mut env = 0.0f64;
                        for ch in 0..n_channels {
                            env += sel_mat[ch * n_grid + col];
                        }
                        if env > apex_value {
                            apex_value = env;
                            apex_index = col;
                        }
                    }

                    let raw_env_sum: f64 = raw_areas.iter().copied().sum();
                    let corr_env_sum: f64 = corr_areas.iter().copied().sum();
                    let mut selected_value = match method_code {
                        0 => if is_edge_linear { corr_env_sum } else { raw_env_sum },
                        1 => if is_edge_linear { corr_areas[0] } else { raw_areas[0] },
                        _ => apex_value,
                    };

                    let quant_status: &'static str;
                    if is_edge_linear && (!baseline_avail || selected_value <= 0.0) {
                        apex_index = 0;
                        apex_value = f64::NEG_INFINITY;
                        for col in 0..n_grid {
                            let mut env = 0.0f64;
                            for ch in 0..n_channels {
                                env += matrix[ch * n_grid + col];
                            }
                            if env > apex_value {
                                apex_value = env;
                                apex_index = col;
                            }
                        }
                        selected_value = match method_code {
                            0 => raw_env_sum,
                            1 => raw_areas[0],
                            _ => apex_value,
                        };
                        quant_status = "raw_fallback";
                    } else if is_edge_linear {
                        quant_status = "baseline_corrected";
                    } else {
                        quant_status = "quantified";
                    }

                    let mut qflags = 0i64;
                    if observed_point_count == 2 {
                        qflags |= QUALITY_FLAG_TWO_POINT_QUANT;
                    }
                    if quant_status == "raw_fallback" {
                        qflags |= QUALITY_FLAG_RAW_BASELINE_FALLBACK;
                    }

                    let use_corr_out = is_edge_linear && quant_status != "raw_fallback";
                    StrictQuantOut {
                        feature_id: sp.feature_id,
                        supporting_psm_count: sp.supporting_psm_count,
                        supporting_ms2_count: sp.supporting_ms2_count,
                        quant_value: Some(selected_value),
                        quant_status,
                        area_envelope_raw: Some(raw_env_sum),
                        area_envelope_corrected: Some(corr_env_sum),
                        area_mono_raw: Some(raw_areas[0]),
                        area_mono_corrected: Some(corr_areas[0]),
                        envelope_apex: Some(apex_value),
                        quant_envelope_area: Some(if use_corr_out { corr_env_sum } else { raw_env_sum }),
                        quant_mono_area: Some(if use_corr_out { corr_areas[0] } else { raw_areas[0] }),
                        quant_envelope_apex: Some(apex_value),
                        quality_score: sp.quality_score,
                        quality_flags: qflags,
                        points_across_peak: observed_point_count,
                        rt_start_sec: Some(rt[0]),
                        rt_apex_sec: Some(rt[apex_index]),
                        rt_end_sec: Some(rt[n_grid - 1]),
                        isotope_cosine: sp.isotope_cosine,
                        mass_error: sp.mass_error,
                    }
                })
                .collect()
        })
    })?;

    // Materialize exact Python dicts with shared/interned PyString values
    let run_id_py = run_id.into_pyobject(py)?;
    let origin_py = origin.into_pyobject(py)?;
    let method_py = method.into_pyobject(py)?;
    let tier_direct_py = "direct_id".into_pyobject(py)?;
    let tier_strict_py = "strict".into_pyobject(py)?;

    let out = PyList::empty(py);
    for r in rows_out {
        let d = PyDict::new(py);
        d.set_item("run_id", &run_id_py)?;
        d.set_item("feature_id", r.feature_id)?;
        d.set_item("feature_origin", &origin_py)?;
        d.set_item(
            "confidence_tier",
            if r.supporting_psm_count > 0 {
                &tier_direct_py
            } else {
                &tier_strict_py
            },
        )?;
        d.set_item("quant_value", r.quant_value)?;
        d.set_item("quant_method", &method_py)?;
        d.set_item("quant_status", r.quant_status)?;
        d.set_item("area_envelope_raw", r.area_envelope_raw)?;
        d.set_item("area_envelope_corrected", r.area_envelope_corrected)?;
        d.set_item("area_mono_raw", r.area_mono_raw)?;
        d.set_item("area_mono_corrected", r.area_mono_corrected)?;
        d.set_item("envelope_apex", r.envelope_apex)?;
        d.set_item("quant_envelope_area", r.quant_envelope_area)?;
        d.set_item("quant_mono_area", r.quant_mono_area)?;
        d.set_item("quant_envelope_apex", r.quant_envelope_apex)?;
        d.set_item("feature_quality_score", r.quality_score)?;
        d.set_item("quality_flags", r.quality_flags)?;
        d.set_item("extraction_q_value", py.None())?;
        d.set_item("supporting_psm_count", r.supporting_psm_count)?;
        d.set_item("supporting_ms2_count", r.supporting_ms2_count)?;
        d.set_item("external_support_count", 0i64)?;
        d.set_item("points_across_peak", r.points_across_peak)?;
        d.set_item("rt_start_sec", r.rt_start_sec)?;
        d.set_item("rt_apex_sec", r.rt_apex_sec)?;
        d.set_item("rt_end_sec", r.rt_end_sec)?;
        d.set_item("isotope_cosine", r.isotope_cosine)?;
        d.set_item("mass_error_ppm_median", r.mass_error)?;
        out.append(d)?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Fast parallel raw_area_sum + intensityApex/Sum over CSR hills
// ---------------------------------------------------------------------------

#[inline]
fn normalized_trapz_area(rt_vals: &[f64], int_vals: &[f64]) -> Option<f64> {
    let n = rt_vals.len();
    if n < 2 {
        return None;
    }
    // Fast-path: all finite, strictly increasing RT (99.99% of LC-MS hills!)
    let mut fast = true;
    for i in 0..n {
        let r = rt_vals[i];
        let v = int_vals[i];
        if !r.is_finite() || !v.is_finite() || (i > 0 && r <= rt_vals[i - 1]) {
            fast = false;
            break;
        }
    }
    if fast {
        return Some(trapz_slice(int_vals, rt_vals));
    }

    // General path matching quantification.py:normalize_trace
    let mut pairs: Vec<(f64, f64)> = rt_vals
        .iter()
        .zip(int_vals.iter())
        .filter(|&(r, v)| r.is_finite() && v.is_finite())
        .map(|(&r, &v)| (r, v))
        .collect();
    if pairs.len() < 2 {
        return None;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged_rt = Vec::with_capacity(pairs.len());
    let mut merged_int = Vec::with_capacity(pairs.len());
    for (r, v) in pairs {
        if let Some(&last_r) = merged_rt.last() {
            if r == last_r {
                *merged_int.last_mut().unwrap() += v;
                continue;
            }
        }
        merged_rt.push(r);
        merged_int.push(v);
    }
    if merged_rt.len() < 2 {
        return None;
    }
    Some(trapz_slice(&merged_int, &merged_rt))
}

/// Parallel batch computation of `intensityApex`, `intensitySum`, and `area_sum`
/// for `utils.calc_peptide_features` over CSR hills.
#[pyfunction]
#[pyo3(signature = (
    csr_offsets,
    csr_scans,
    csr_intensity,
    apex_intensity,
    rt_by_local,
    data_start_id,
    feature_hill_lists,
    workers=1
))]
#[allow(clippy::too_many_arguments)]
pub fn calc_feature_quant_metrics_native<'py>(
    py: Python<'py>,
    csr_offsets: PyReadonlyArray1<'py, i64>,
    csr_scans: PyReadonlyArray1<'py, i32>,
    csr_intensity: PyReadonlyArray1<'py, f64>,
    apex_intensity: PyReadonlyArray1<'py, f64>,
    rt_by_local: PyReadonlyArray1<'py, f64>,
    data_start_id: i32,
    feature_hill_lists: &Bound<'py, PyList>,
    workers: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let offsets = csr_offsets.as_slice()?;
    let scans = csr_scans.as_slice()?;
    let ints = csr_intensity.as_slice()?;
    let apex = apex_intensity.as_slice()?;
    let rt_arr = rt_by_local.as_slice()?;

    let mut h_lists: Vec<Vec<usize>> = Vec::with_capacity(feature_hill_lists.len());
    for item in feature_hill_lists.iter() {
        h_lists.push(item.extract()?);
    }

    let (int_apex, int_sum, area_sum) = py.detach(|| {
        run_in_pool(workers, || {
            let results: Vec<(f64, f64, f64)> = h_lists
                .par_iter()
                .map(|hills| {
                    let mut sum_apex = 0.0f64;
                    let mut sum_int = 0.0f64;
                    let mut total_area = 0.0f64;
                    let mut area_valid = true;
                    let mut rt_buf: Vec<f64> = Vec::with_capacity(64);
                    for &h_idx in hills {
                        sum_apex += apex[h_idx];
                        let s = offsets[h_idx] as usize;
                        let e = offsets[h_idx + 1] as usize;
                        let h_ints = &ints[s..e];
                        for &v in h_ints {
                            sum_int += v;
                        }
                        if area_valid {
                            rt_buf.clear();
                            for &sc in &scans[s..e] {
                                let key = sc + data_start_id;
                                if key < 0 || (key as usize) >= rt_arr.len() {
                                    area_valid = false;
                                    break;
                                }
                                rt_buf.push(rt_arr[key as usize]);
                            }
                            if area_valid {
                                if let Some(a) = normalized_trapz_area(&rt_buf, h_ints) {
                                    total_area += a;
                                } else {
                                    area_valid = false;
                                }
                            }
                        }
                    }
                    (
                        sum_apex,
                        sum_int,
                        if area_valid { total_area } else { f64::NAN },
                    )
                })
                .collect();

            let n = results.len();
            let mut ia = Vec::with_capacity(n);
            let mut is = Vec::with_capacity(n);
            let mut ar = Vec::with_capacity(n);
            for (a, s, r) in results {
                ia.push(a);
                is.push(s);
                ar.push(r);
            }
            (ia, is, ar)
        })
    })?;

    PyTuple::new(
        py,
        [
            PyArray1::from_vec(py, int_apex).into_any(),
            PyArray1::from_vec(py, int_sum).into_any(),
            PyArray1::from_vec(py, area_sum).into_any(),
        ],
    )
}
