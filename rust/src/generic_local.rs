use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rayon::prelude::*;

use crate::local_refine::{joint_components_for_segment, repair_local_trace_segments, ComponentRec, EditRec};
use crate::run_in_pool;

const C13_C12_MASS_DIFF: f64 = 1.003354835;
const PROTON_MASS: f64 = 1.007276466621;

#[derive(Clone, Copy)]
enum RawIntSlice<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
}

impl<'a> RawIntSlice<'a> {
    #[inline]
    fn get(&self, idx: usize) -> f64 {
        match *self {
            RawIntSlice::F64(s) => s[idx],
            RawIntSlice::F32(s) => s[idx] as f64,
        }
    }
}

struct StoreRef<'a> {
    offsets: &'a [i64],
    mz: &'a [f64],
    intensity: RawIntSlice<'a>,
    source_scan_index: &'a [i32],
    scan_number: &'a [i64],
    rt_sec: &'a [f64],
    faims_cv: &'a [f64],
    rt_monotonic: bool,
}

#[derive(Clone)]
struct LocalEventIn {
    selected_mz: Option<f64>,
    charge: Option<i32>,
    rt_sec: Option<f64>,
    iso_target: Option<f64>,
    iso_lower: Option<f64>,
    iso_upper: Option<f64>,
    faims_cv: Option<f64>,
    precursor_ms1_index: Option<i32>,
}

#[derive(Clone, Copy)]
struct LocalOpts {
    width_limit_sec: f64,
    ppm: f64,
    rt_tolerance_sec: f64,
    isotope_count: usize,
    min_mono_points: usize,
    min_channel_points: usize,
    min_supported_channels: usize,
    min_cosine: f64,
}

struct WinningCandidate {
    status: &'static str,
    score: f64,
    isotope_error: usize,
    mono_mz: f64,
    neutral_mass: f64,
    rt_start_sec: f64,
    rt_apex_sec: f64,
    rt_end_sec: f64,
    scan_apex: i64,
    width_sec: f64,
    mono_points: usize,
    point_count: usize,
    supported_channels: usize,
    isotope_cosine: f64,
    apex_spread_sec: f64,
    mass_error_ppm: f64,
    event_apex_ratio: f64,
    score_components: [f64; 6],
    boundary_truncated: bool,
    segment_start: usize,
    segment_end: usize,
    allocated_rows: Vec<Vec<f64>>,
    edits: Vec<EditRec>,
    component_count: usize,
    alloc_group_key: Option<String>,
    alloc_comp_index: usize,
    deconv_status: &'static str,
    conserved: bool,
    // Trace grid + channel traces for the winning isotope_error
    grid_scan_index: Vec<i32>,
    grid_scan_number: Vec<i64>,
    grid_rt_sec: Vec<f64>,
    trace_target_mzs: Vec<f64>,
    trace_intensities: Vec<Vec<f64>>,
    trace_observed_mzs: Vec<Vec<f64>>,
}

enum LocalEvalOut {
    Failed(&'static str),
    Candidate(Box<WinningCandidate>),
}

// Exact port of generic_local.py:evaluate_generic_local_candidate
// ---------------------------------------------------------------------------

fn averagine_probs(mono_mz: f64, charge: i32, count: usize) -> Vec<f64> {
    let neutral_mass = ((mono_mz - PROTON_MASS) * (charge as f64)).max(0.0);
    let c_count = ((neutral_mass / 111.1254 * 4.9384).round_ties_even() as usize).max(1);
    let p = 0.0107f64;
    let q = 1.0 - p;
    let mut vals = vec![0.0f64; count];
    let mut comb = 1.0f64;
    let mut total = 0.0f64;
    for k in 0..count {
        if k > c_count {
            vals[k] = 0.0;
        } else {
            if k > 0 {
                comb = comb * ((c_count - k + 1) as f64) / (k as f64);
            }
            let v = comb * p.powi(k as i32) * q.powi((c_count - k) as i32);
            vals[k] = v;
            total += v;
        }
    }
    if total > 0.0 {
        for v in &mut vals {
            *v /= total;
        }
    }
    vals
}

fn evaluate_one_event(
    store: &StoreRef<'_>,
    ev: &LocalEventIn,
    isotope_errors: &[usize],
    opts: LocalOpts,
) -> LocalEvalOut {
    let Some(selected) = ev.selected_mz.filter(|v| v.is_finite() && *v > 0.0) else {
        return LocalEvalOut::Failed("invalid_selected_mz");
    };
    let Some(charge) = ev.charge.filter(|&c| c > 0) else {
        return LocalEvalOut::Failed("invalid_charge");
    };
    let Some(rt) = ev.rt_sec.filter(|v| v.is_finite()) else {
        return LocalEvalOut::Failed("invalid_rt");
    };
    if let (Some(t), Some(lo), Some(hi)) = (ev.iso_target, ev.iso_lower, ev.iso_upper) {
        if !(selected >= t - lo && selected <= t + hi) {
            return LocalEvalOut::Failed("selected_outside_isolation_window");
        }
    }
    if isotope_errors.is_empty() {
        return LocalEvalOut::Failed("no_nonnegative_isotope_errors");
    }

    // Select local MS1 indices
    let rt_lo = rt - opts.rt_tolerance_sec;
    let rt_hi = rt + opts.rt_tolerance_sec;
    let mut local_indices: Vec<usize> = Vec::new();
    let (scan_start, scan_end) = if store.rt_monotonic {
        let s = store.rt_sec.partition_point(|&x| x < rt_lo);
        let e = s + store.rt_sec[s..].partition_point(|&x| x <= rt_hi);
        (s, e)
    } else {
        (0, store.rt_sec.len())
    };
    for i in scan_start..scan_end {
        let r = store.rt_sec[i];
        if r < rt_lo || r > rt_hi {
            continue;
        }
        let fc = store.faims_cv[i];
        let ok = match ev.faims_cv {
            None => fc.is_nan(),
            Some(ef) => fc.is_finite() && (fc - ef).abs() <= 1e-6,
        };
        if ok {
            local_indices.push(i);
        }
    }
    if local_indices.is_empty() {
        return LocalEvalOut::Failed("no_ms1_scans_in_window");
    }

    let n_sc = local_indices.len();
    let grid_scan_index: Vec<i32> = local_indices
        .iter()
        .map(|&i| store.source_scan_index[i])
        .collect();
    let grid_rt: Vec<f64> = local_indices.iter().map(|&i| store.rt_sec[i]).collect();

    // Locate event_position_in_trace
    let event_pos = if let Some(prec) = ev.precursor_ms1_index {
        if let Some(pos) = grid_scan_index.iter().position(|&s| s == prec) {
            pos
        } else {
            let mut bp = 0usize;
            let mut bd = f64::INFINITY;
            for (p, &r) in grid_rt.iter().enumerate() {
                let d = (r - rt).abs();
                if d < bd {
                    bd = d;
                    bp = p;
                }
            }
            bp
        }
    } else {
        let mut bp = 0usize;
        let mut bd = f64::INFINITY;
        for (p, &r) in grid_rt.iter().enumerate() {
            let d = (r - rt).abs();
            if d < bd {
                bd = d;
                bp = p;
            }
        }
        bp
    };

    // Extract all needed relative channels ONCE
    let rel_min: i32 = isotope_errors.iter().map(|&e| -(e as i32)).min().unwrap();
    let rel_max: i32 = isotope_errors
        .iter()
        .map(|&e| (opts.isotope_count as i32) - (e as i32) - 1)
        .max()
        .unwrap();
    let n_rel = (rel_max - rel_min + 1) as usize;
    let rel_targets: Vec<f64> = (rel_min..=rel_max)
        .map(|r| selected + (r as f64) * C13_C12_MASS_DIFF / (charge as f64))
        .collect();

    let mut rel_int = vec![0.0f64; n_rel * n_sc];
    let mut rel_obs = vec![f64::NAN; n_rel * n_sc];
    for (out_idx, &loc_i) in local_indices.iter().enumerate() {
        let s = store.offsets[loc_i] as usize;
        let e = store.offsets[loc_i + 1] as usize;
        let scan_mz = &store.mz[s..e];
        for r_i in 0..n_rel {
            let tmz = rel_targets[r_i];
            let tol = tmz * opts.ppm * 1e-6;
            let lo = scan_mz.partition_point(|&x| x < tmz - tol);
            let hi = lo + scan_mz[lo..].partition_point(|&x| x <= tmz + tol);
            let mut tot = 0.0f64;
            let mut wmz = 0.0f64;
            for p in lo..hi {
                let v = store.intensity.get(s + p);
                if v > 0.0 {
                    tot += v;
                    wmz += scan_mz[p] * v;
                }
            }
            rel_int[r_i * n_sc + out_idx] = tot;
            if tot > 0.0 {
                rel_obs[r_i * n_sc + out_idx] = wmz / tot;
            }
        }
    }

    let n_ch = opts.isotope_count;
    let mut best: Option<WinningCandidate> = None;
    // Failure bitmask in order:
    // 0: no_component_at_event_scan
    // 1: selected_isotope_absent_at_event_scan
    // 2: insufficient_mono_points
    // 3: insufficient_isotope_channel_support
    // 4: component_too_wide
    // 5: low_averagine_cosine
    // 6: isotope_apex_spread
    let mut fail_mask: u8 = 0;

    let mut matrix = vec![0.0f64; n_ch * n_sc];
    for &iso_err in isotope_errors {
        let base_rel = (-(iso_err as i32) - rel_min) as usize;
        for ch in 0..n_ch {
            let src = &rel_int[(base_rel + ch) * n_sc..(base_rel + ch + 1) * n_sc];
            matrix[ch * n_sc..(ch + 1) * n_sc].copy_from_slice(src);
        }
        let mono_mz = selected - (iso_err as f64) * C13_C12_MASS_DIFF / (charge as f64);
        let theoretical = averagine_probs(mono_mz, charge, n_ch);

        let (segments, edits) = repair_local_trace_segments(&matrix, n_ch, n_sc, &theoretical);
        let mut components: Vec<ComponentRec> = Vec::new();
        for &(s, e) in &segments {
            components.extend(joint_components_for_segment(&matrix, n_ch, n_sc, s, e));
        }

        let containing_indices: Vec<usize> = components
            .iter()
            .enumerate()
            .filter(|(_, c)| c.start <= event_pos && event_pos < c.end)
            .map(|(i, _)| i)
            .collect();
        if containing_indices.is_empty() {
            fail_mask |= 1 << 0;
            continue;
        }
        let sel_rel_idx = (0i32 - rel_min) as usize;
        if rel_int[sel_rel_idx * n_sc + event_pos] <= 0.0 {
            fail_mask |= 1 << 1;
            continue;
        }

        let mut selected_comp_found = false;
        for &c_i in &containing_indices {
            let comp = &components[c_i];
            let c_len = comp.end - comp.start;
            let ev_local = event_pos - comp.start;
            if comp.allocated[iso_err * c_len + ev_local] <= 0.0 {
                continue;
            }
            selected_comp_found = true;

            // Exact port of cutils.pyx:generic_local_component_metrics
            let seg_rt = &grid_rt[comp.start..comp.end];
            let width = seg_rt[c_len - 1] - seg_rt[0];
            let mut mono_pts = 0usize;
            let mut integrated = vec![0.0f64; n_ch];
            let mut supported_ch = 0usize;

            for ch in 0..n_ch {
                let row = &comp.allocated[ch * c_len..(ch + 1) * c_len];
                let mut integ = 0.0f64;
                let mut ch_pos = 0usize;
                if row[0] > 0.0 {
                    ch_pos += 1;
                }
                for sc in 1..c_len {
                    if row[sc] > 0.0 {
                        ch_pos += 1;
                    }
                    integ += 0.5 * (row[sc - 1] + row[sc]) * (seg_rt[sc] - seg_rt[sc - 1]);
                }
                if ch == 0 {
                    mono_pts = ch_pos;
                }
                if ch_pos >= opts.min_channel_points {
                    supported_ch += 1;
                }
                integrated[ch] = integ;
            }

            let mut pt_count = 0usize;
            let mut max_env = -1.0f64;
            let mut env_apex = 0usize;
            let mut ev_env = 0.0f64;
            let mut b_trunc = false;
            for sc in 0..c_len {
                let mut env = 0.0f64;
                for ch in 0..n_ch {
                    env += comp.allocated[ch * c_len + sc];
                }
                if env > 0.0 {
                    pt_count += 1;
                    if sc == 0 || sc == c_len - 1 {
                        b_trunc = true;
                    }
                }
                if env > max_env {
                    max_env = env;
                    env_apex = sc;
                }
                if sc == ev_local {
                    ev_env = env;
                }
            }

            let mut dot_v = 0.0f64;
            let mut inorm = 0.0f64;
            let mut tnorm = 0.0f64;
            for ch in 0..n_ch {
                dot_v += integrated[ch] * theoretical[ch];
                inorm += integrated[ch] * integrated[ch];
                tnorm += theoretical[ch] * theoretical[ch];
            }
            let (cos_def, cosine) = if inorm > 0.0 && tnorm > 0.0 {
                (true, dot_v / (inorm * tnorm).sqrt())
            } else {
                (false, 0.0)
            };

            let mut have_apex = false;
            let mut ap_min = 0.0f64;
            let mut ap_max = 0.0f64;
            for ch in 0..n_ch {
                let row = &comp.allocated[ch * c_len..(ch + 1) * c_len];
                let ch_pos = row.iter().filter(|&&v| v > 0.0).count();
                if ch_pos >= opts.min_channel_points {
                    let mut ap_sc = 0usize;
                    for sc in 1..c_len {
                        if row[sc] > row[ap_sc] {
                            ap_sc = sc;
                        }
                    }
                    let rt_ap = seg_rt[ap_sc];
                    if !have_apex {
                        ap_min = rt_ap;
                        ap_max = rt_ap;
                        have_apex = true;
                    } else if rt_ap < ap_min {
                        ap_min = rt_ap;
                    } else if rt_ap > ap_max {
                        ap_max = rt_ap;
                    }
                }
            }
            let apex_spread = ap_max - ap_min;
            let allowed_spread = (width * 0.5).clamp(3.0, 10.0);

            let m_status = if mono_pts < opts.min_mono_points {
                1
            } else if supported_ch < opts.min_supported_channels {
                2
            } else if width > opts.width_limit_sec {
                3
            } else if !cos_def || cosine < opts.min_cosine {
                4
            } else if apex_spread > allowed_spread {
                5
            } else {
                0
            };

            if m_status != 0 {
                fail_mask |= 1 << (m_status + 1);
                continue;
            }

            let ev_ap_ratio = if max_env > 0.0 {
                (ev_env / max_env).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let obs_mz = rel_obs[sel_rel_idx * n_sc + event_pos];
            let mass_err = (obs_mz - selected) * 1e6 / selected;
            let mass_sup = (1.0 - mass_err.abs() / opts.ppm).max(0.0);
            let cos_den = (1.0 - opts.min_cosine).max(1e-12);
            let cos_sup = ((cosine - opts.min_cosine) / cos_den).clamp(0.0, 1.0);
            let coel_sup = (1.0 - apex_spread / allowed_spread.max(1e-12)).max(0.0);
            let pt_sup = ((mono_pts as f64) / ((opts.min_mono_points + 2) as f64).max(1.0)).min(1.0);
            let ch_sup = ((supported_ch as f64)
                / ((opts.min_supported_channels + 1) as f64).max(1.0))
                .min(1.0);

            let sc_comps = [mass_sup, cos_sup, ev_ap_ratio, coel_sup, pt_sup, ch_sup];
            let score = 0.30 * mass_sup
                + 0.25 * cos_sup
                + 0.20 * ev_ap_ratio
                + 0.10 * coel_sup
                + 0.10 * pt_sup
                + 0.05 * ch_sup;

            let replace = match &best {
                None => true,
                Some(b) => {
                    score > b.score
                        || (score == b.score
                            && (-(iso_err as i64) > -(b.isotope_error as i64)
                                || (iso_err == b.isotope_error
                                    && -(comp.start as i64) > -(b.segment_start as i64))))
                }
            };
            if replace {
                let boundary_truncated = b_trunc && (comp.start == 0 || comp.end == n_sc);
                let alloc_group_key = if comp.source == "identifiable_nnls" {
                    let mut ap_scans: Vec<i32> = components
                        .iter()
                        .filter(|v| v.alloc_group == comp.alloc_group)
                        .map(|v| grid_scan_index[v.apex])
                        .collect();
                    ap_scans.sort_unstable();
                    let joined = ap_scans
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    Some(format!(
                        "{}:{:.8}:{}:{}:{}",
                        charge,
                        mono_mz,
                        grid_scan_index[comp.start],
                        grid_scan_index[comp.end - 1],
                        joined
                    ))
                } else {
                    None
                };

                let grid_scan_number: Vec<i64> = local_indices
                    .iter()
                    .map(|&i| store.scan_number[i])
                    .collect();
                let alloc_rows: Vec<Vec<f64>> = (0..n_ch)
                    .map(|ch| comp.allocated[ch * c_len..(ch + 1) * c_len].to_vec())
                    .collect();
                let trace_target_mzs: Vec<f64> =
                    (0..n_ch).map(|ch| rel_targets[base_rel + ch]).collect();
                let trace_intensities: Vec<Vec<f64>> = (0..n_ch)
                    .map(|ch| rel_int[(base_rel + ch) * n_sc..(base_rel + ch + 1) * n_sc].to_vec())
                    .collect();
                let trace_observed_mzs: Vec<Vec<f64>> = (0..n_ch)
                    .map(|ch| rel_obs[(base_rel + ch) * n_sc..(base_rel + ch + 1) * n_sc].to_vec())
                    .collect();

                best = Some(WinningCandidate {
                    status: "candidate",
                    score,
                    isotope_error: iso_err,
                    mono_mz,
                    neutral_mass: (mono_mz - PROTON_MASS) * (charge as f64),
                    rt_start_sec: seg_rt[0],
                    rt_apex_sec: seg_rt[env_apex],
                    rt_end_sec: seg_rt[c_len - 1],
                    scan_apex: grid_scan_number[comp.start + env_apex],
                    width_sec: width,
                    mono_points: mono_pts,
                    point_count: pt_count,
                    supported_channels: supported_ch,
                    isotope_cosine: cosine,
                    apex_spread_sec: apex_spread,
                    mass_error_ppm: mass_err,
                    event_apex_ratio: ev_ap_ratio,
                    score_components: sc_comps,
                    boundary_truncated,
                    segment_start: comp.start,
                    segment_end: comp.end,
                    allocated_rows: alloc_rows,
                    edits: edits.clone(),
                    component_count: components.len(),
                    alloc_group_key,
                    alloc_comp_index: comp.alloc_index,
                    deconv_status: comp.deconv_status,
                    conserved: comp.conserved,
                    grid_scan_index: grid_scan_index.clone(),
                    grid_scan_number,
                    grid_rt_sec: grid_rt.clone(),
                    trace_target_mzs,
                    trace_intensities,
                    trace_observed_mzs,
                });
            }
        }
        if !selected_comp_found {
            fail_mask |= 1 << 1;
        }
    }

    if let Some(winner) = best {
        return LocalEvalOut::Candidate(Box::new(winner));
    }

    const FAIL_NAMES: [&str; 7] = [
        "no_component_at_event_scan",
        "selected_isotope_absent_at_event_scan",
        "insufficient_mono_points",
        "insufficient_isotope_channel_support",
        "component_too_wide",
        "low_averagine_cosine",
        "isotope_apex_spread",
    ];
    let mut chosen = FAIL_NAMES[0];
    for i in (0..7).rev() {
        if (fail_mask & (1 << i)) != 0 {
            chosen = FAIL_NAMES[i];
            break;
        }
    }
    LocalEvalOut::Failed(chosen)
}

fn parse_local_events(list: &Bound<'_, PyList>) -> PyResult<Vec<LocalEventIn>> {
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        let t = item.cast::<PyTuple>()?;
        out.push(LocalEventIn {
            selected_mz: t.get_item(0)?.extract()?,
            charge: t.get_item(1)?.extract()?,
            rt_sec: t.get_item(2)?.extract()?,
            iso_target: t.get_item(3)?.extract()?,
            iso_lower: t.get_item(4)?.extract()?,
            iso_upper: t.get_item(5)?.extract()?,
            faims_cv: t.get_item(6)?.extract()?,
            precursor_ms1_index: t.get_item(7)?.extract()?,
        });
    }
    Ok(out)
}

fn eval_out_to_py<'py>(py: Python<'py>, out: LocalEvalOut) -> PyResult<Bound<'py, PyAny>> {
    match out {
        LocalEvalOut::Failed(status) => Ok(status.into_pyobject(py)?.into_any()),
        LocalEvalOut::Candidate(c) => {
            let d = PyDict::new(py);
            d.set_item("status", c.status)?;
            d.set_item("score", c.score)?;
            d.set_item("isotope_error", c.isotope_error)?;
            d.set_item("mono_mz", c.mono_mz)?;
            d.set_item("neutral_mass", c.neutral_mass)?;
            d.set_item("rt_start_sec", c.rt_start_sec)?;
            d.set_item("rt_apex_sec", c.rt_apex_sec)?;
            d.set_item("rt_end_sec", c.rt_end_sec)?;
            d.set_item("scan_apex", c.scan_apex)?;
            d.set_item("width_sec", c.width_sec)?;
            d.set_item("mono_points", c.mono_points)?;
            d.set_item("point_count", c.point_count)?;
            d.set_item("supported_channels", c.supported_channels)?;
            d.set_item("isotope_cosine", c.isotope_cosine)?;
            d.set_item("isotope_apex_spread_sec", c.apex_spread_sec)?;
            d.set_item("selected_event_mz_error_ppm", c.mass_error_ppm)?;
            d.set_item("selected_event_apex_ratio", c.event_apex_ratio)?;
            d.set_item("score_components", c.score_components.to_vec())?;
            d.set_item("boundary_truncated", c.boundary_truncated)?;
            d.set_item("segment_slice", (c.segment_start, c.segment_end))?;
            let alloc_py = PyList::empty(py);
            for row in c.allocated_rows {
                alloc_py.append(PyArray1::from_vec(py, row))?;
            }
            d.set_item("allocated_trace_values", alloc_py)?;
            let edits_py = PyList::empty(py);
            for ed in c.edits {
                edits_py.append((
                    ed.action,
                    ed.before,
                    ed.after,
                    ed.obj_before,
                    ed.obj_after,
                    ed.accepted,
                    ed.reason,
                ))?;
            }
            d.set_item("edits", edits_py)?;
            d.set_item("component_count", c.component_count)?;
            d.set_item("allocation_group_key", c.alloc_group_key)?;
            d.set_item("allocation_component_index", c.alloc_comp_index)?;
            d.set_item("deconvolution_status", c.deconv_status)?;
            d.set_item("intensity_conserved", c.conserved)?;
            d.set_item("grid_scan_index", PyArray1::from_vec(py, c.grid_scan_index))?;
            d.set_item("grid_scan_number", PyArray1::from_vec(py, c.grid_scan_number))?;
            d.set_item("grid_rt_sec", PyArray1::from_vec(py, c.grid_rt_sec))?;
            d.set_item("trace_target_mzs", c.trace_target_mzs)?;
            let ti_py = PyList::empty(py);
            for row in c.trace_intensities {
                ti_py.append(PyArray1::from_vec(py, row))?;
            }
            d.set_item("trace_intensities", ti_py)?;
            let to_py = PyList::empty(py);
            for row in c.trace_observed_mzs {
                to_py.append(PyArray1::from_vec(py, row))?;
            }
            d.set_item("trace_observed_mzs", to_py)?;
            Ok(d.into_any())
        }
    }
}

#[pyfunction]
#[pyo3(signature = (
    store_offsets,
    store_mz,
    store_intensity,
    store_source_scan_index,
    store_scan_number,
    store_rt_sec,
    store_faims_cv,
    rt_monotonic,
    target_events,
    decoy_events,
    width_limit_sec,
    ppm,
    rt_tolerance_sec,
    isotope_count,
    isotope_errors,
    min_mono_points,
    min_channel_points,
    min_supported_channels,
    min_cosine,
    relaxed,
    workers=1
))]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_generic_local_pairs_native<'py>(
    py: Python<'py>,
    store_offsets: PyReadonlyArray1<'py, i64>,
    store_mz: PyReadonlyArray1<'py, f64>,
    store_intensity: &Bound<'py, PyAny>,
    store_source_scan_index: PyReadonlyArray1<'py, i32>,
    store_scan_number: PyReadonlyArray1<'py, i64>,
    store_rt_sec: PyReadonlyArray1<'py, f64>,
    store_faims_cv: PyReadonlyArray1<'py, f64>,
    rt_monotonic: bool,
    target_events: &Bound<'py, PyList>,
    decoy_events: &Bound<'py, PyList>,
    width_limit_sec: f64,
    ppm: f64,
    rt_tolerance_sec: f64,
    isotope_count: usize,
    isotope_errors: Vec<usize>,
    min_mono_points: usize,
    min_channel_points: usize,
    min_supported_channels: usize,
    min_cosine: f64,
    relaxed: bool,
    workers: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let _ = relaxed;
    let int64_guard = store_intensity.extract::<PyReadonlyArray1<'py, f64>>().ok();
    let int32_guard = if int64_guard.is_none() {
        store_intensity.extract::<PyReadonlyArray1<'py, f32>>().ok()
    } else {
        None
    };
    let int_ref = if let Some(ref g) = int64_guard {
        RawIntSlice::F64(g.as_slice()?)
    } else if let Some(ref g) = int32_guard {
        RawIntSlice::F32(g.as_slice()?)
    } else {
        return Err(PyValueError::new_err(
            "store_intensity must be float64 or float32",
        ));
    };

    let store = StoreRef {
        offsets: store_offsets.as_slice()?,
        mz: store_mz.as_slice()?,
        intensity: int_ref,
        source_scan_index: store_source_scan_index.as_slice()?,
        scan_number: store_scan_number.as_slice()?,
        rt_sec: store_rt_sec.as_slice()?,
        faims_cv: store_faims_cv.as_slice()?,
        rt_monotonic,
    };

    let _ = relaxed;
    let t_in = parse_local_events(target_events)?;
    let d_in = parse_local_events(decoy_events)?;
    let opts = LocalOpts {
        width_limit_sec,
        ppm,
        rt_tolerance_sec,
        isotope_count,
        min_mono_points,
        min_channel_points,
        min_supported_channels,
        min_cosine,
    };

    // Evaluate all target + decoy events in one balanced Rayon pass!
    let n = t_in.len();
    let (t_out, d_out): (Vec<LocalEvalOut>, Vec<LocalEvalOut>) = py.detach(|| {
        run_in_pool(workers, || {
            let mut combined: Vec<LocalEvalOut> = (0..2 * n)
                .into_par_iter()
                .map(|i| {
                    let ev = if i < n { &t_in[i] } else { &d_in[i - n] };
                    evaluate_one_event(&store, ev, &isotope_errors, opts)
                })
                .collect();
            let dec = combined.split_off(n);
            (combined, dec)
        })
    })?;

    let py_t = PyList::empty(py);
    for o in t_out {
        py_t.append(eval_out_to_py(py, o)?)?;
    }
    let py_d = PyList::empty(py);
    for o in d_out {
        py_d.append(eval_out_to_py(py, o)?)?;
    }
    PyTuple::new(py, [py_t.into_any(), py_d.into_any()])
}
