use std::collections::{HashMap, HashSet};

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rayon::prelude::*;

use crate::run_in_pool;

const C13_C12_MASS_DIFF: f64 = 1.003354835;

const FLAG_ELIGIBLE: u32 = 0x0001;
const FLAG_MZ_MATCH: u32 = 0x0002;
const FLAG_RT_INSIDE: u32 = 0x0004;
const FLAG_RT_TOLERANCE: u32 = 0x0008;
const FLAG_SCAN_EXACT: u32 = 0x0010;
const FLAG_SCAN_ADJACENT: u32 = 0x0020;
const FLAG_SCAN_UNAVAILABLE: u32 = 0x0040;
const FLAG_ISOLATION_INTERSECTS: u32 = 0x0080;
const FLAG_ISOLATION_UNAVAILABLE: u32 = 0x0100;
const FLAG_ISOLATION_EXCLUDES: u32 = 0x0200;
const FLAG_INVALID_SELECTED_MZ: u32 = 0x0400;
const FLAG_INVALID_CHARGE: u32 = 0x0800;
const FLAG_INVALID_RT: u32 = 0x1000;
const FLAG_UNRESOLVED_FAIMS: u32 = 0x2000;
const FLAG_STANDARD_CANDIDATE: u32 = 0x4000;
const FLAG_SELECTED_CANDIDATE: u32 = 0x8000;

const SCORE_WEIGHT_NAMES: [&str; 12] = [
    "mz_support",
    "selected_intensity_support",
    "event_apex_support",
    "isotope_cosine_support",
    "scan_support",
    "isolation_support",
    "rt_support",
    "isotope_count_support",
    "isotope_mass_support",
    "coelution_support",
    "point_support",
    "precursor_joint_support",
];

const SCORE_WEIGHTS: [f64; 12] = [
    0.20, 0.20, 0.15, 0.12, 0.10, 0.08, 0.04, 0.04, 0.03, 0.02, 0.02, 0.00,
];

struct Ms2EventInput {
    event_id: i64,
    selected_mz: Option<f64>,
    charge: Option<i32>,
    rt_sec: Option<f64>,
    precursor_ms1_index: Option<i32>,
    iso_target: Option<f64>,
    iso_lower: Option<f64>,
    iso_upper: Option<f64>,
    selected_intensity: Option<f64>,
    faims_cv: Option<f64>,
}

struct StrictCandInput {
    feature_idx: i64,
    mono_idx: usize,
    charge: i32,
    hill_mz_1: f64,
    cos_cor_isotopes: f64,
    n_isotopes: i32,
    mean_iso_mass_error: Option<f64>,
    hill_indices: Vec<usize>,
}

struct StrictContextData<'a> {
    faims_cv: Option<f64>,
    mz_median: &'a [f64],
    csr_offsets: &'a [i64],
    csr_scans: &'a [i32],
    csr_mz: &'a [f64],
    csr_intensity: &'a [f64],
    rt_by_local: &'a [f64],
    source_to_local: HashMap<i32, usize>,
    scan_count: usize,
    candidates: Vec<StrictCandInput>,
}

struct PreparedContextIndex {
    ordered_hills: Vec<usize>,
    ordered_mz: Vec<f64>,
    sp_offsets: Vec<usize>,
    sp_mz: Vec<f64>,
    sp_hill: Vec<i32>,
    hill_to_cands: HashMap<usize, Vec<usize>>,
    mono_to_cands: HashMap<usize, Vec<usize>>,
}

#[derive(Clone)]
struct EdgeResult {
    feature_idx: i64,
    support: f64,
    offset: i32,
    ppm_error: f64,
    rt_distance: f64,
    scan_distance: Option<i32>,
    isolated_index: Option<i32>,
    flags: u32,
    components: [f64; 12],
}

struct EventPassOut {
    eligible: bool,
    flags: u32,
    diagnostic_flags: u32,
    local_cand_count: Option<usize>,
    local_hills: Vec<usize>,
    edges: Vec<EdgeResult>,
}

#[inline]
fn faims_matches(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => (a - b).abs() <= 1e-6,
        _ => false,
    }
}

#[inline]
fn hill_has_scan(ctx: &StrictContextData<'_>, hill_idx: usize, local_scan: i32) -> bool {
    let s = ctx.csr_offsets[hill_idx] as usize;
    let e = ctx.csr_offsets[hill_idx + 1] as usize;
    ctx.csr_scans[s..e].binary_search(&local_scan).is_ok()
}

#[inline]
fn hill_point_at_scan(
    ctx: &StrictContextData<'_>,
    hill_idx: usize,
    local_scan: i32,
) -> Option<(f64, f64)> {
    let s = ctx.csr_offsets[hill_idx] as usize;
    let e = ctx.csr_offsets[hill_idx + 1] as usize;
    match ctx.csr_scans[s..e].binary_search(&local_scan) {
        Ok(rel) => Some((ctx.csr_mz[s + rel], ctx.csr_intensity[s + rel])),
        Err(_) => None,
    }
}

#[inline]
fn source_scan_match_one(
    ctx: &StrictContextData<'_>,
    hill_idx: usize,
    precursor_idx: Option<i32>,
) -> bool {
    let Some(p) = precursor_idx else {
        return true;
    };
    for src in [p, p - 1, p + 1] {
        if let Some(&loc) = ctx.source_to_local.get(&src) {
            if hill_has_scan(ctx, hill_idx, loc as i32) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn source_scan_match_hills(
    ctx: &StrictContextData<'_>,
    hill_indices: &[usize],
    precursor_idx: Option<i32>,
) -> (f64, Option<i32>, u32) {
    let Some(p) = precursor_idx else {
        return (0.6, None, FLAG_SCAN_UNAVAILABLE);
    };
    if let Some(&loc) = ctx.source_to_local.get(&p) {
        if hill_indices.iter().any(|&h| hill_has_scan(ctx, h, loc as i32)) {
            return (1.0, Some(0), FLAG_SCAN_EXACT);
        }
    }
    for src in [p - 1, p + 1] {
        if let Some(&loc) = ctx.source_to_local.get(&src) {
            if hill_indices.iter().any(|&h| hill_has_scan(ctx, h, loc as i32)) {
                return (0.8, Some(1), FLAG_SCAN_ADJACENT);
            }
        }
    }
    (0.0, None, 0)
}

#[inline]
fn event_window(ev: &Ms2EventInput) -> Option<(f64, f64)> {
    let target = ev.iso_target?;
    let lower = ev.iso_lower?;
    let upper = ev.iso_upper?;
    if !target.is_finite() || target <= 0.0 || !lower.is_finite() || !upper.is_finite() || lower < 0.0 || upper < 0.0 {
        return None;
    }
    Some((target - lower, target + upper))
}

#[inline]
fn rt_distance(rt: f64, lo: f64, hi: f64) -> f64 {
    if rt >= lo && rt <= hi {
        0.0
    } else {
        (rt - lo).abs().min((rt - hi).abs())
    }
}

fn build_context_index(ctx: &StrictContextData<'_>) -> PreparedContextIndex {
    let h_count = ctx.mz_median.len();
    let mut ordered_hills: Vec<usize> = (0..h_count).collect();
    ordered_hills.par_sort_by(|&a, &b| {
        ctx.mz_median[a]
            .total_cmp(&ctx.mz_median[b])
            .then_with(|| a.cmp(&b))
    });
    let ordered_mz: Vec<f64> = ordered_hills.iter().map(|&h| ctx.mz_median[h]).collect();

    // Build flat CSR scan-point index in O(P) + parallel per-scan sort
    let s_count = ctx.scan_count;
    let mut counts = vec![0usize; s_count];
    for &sc in ctx.csr_scans {
        if sc >= 0 && (sc as usize) < s_count {
            counts[sc as usize] += 1;
        }
    }
    let mut sp_offsets = Vec::with_capacity(s_count + 1);
    sp_offsets.push(0usize);
    let mut running = 0usize;
    for &c in &counts {
        running += c;
        sp_offsets.push(running);
    }
    let mut pairs: Vec<(f64, i32)> = vec![(0.0, 0); running];
    let mut cursor = sp_offsets[..s_count].to_vec();
    for h in 0..h_count {
        let hs = ctx.csr_offsets[h] as usize;
        let he = ctx.csr_offsets[h + 1] as usize;
        for p in hs..he {
            let sc = ctx.csr_scans[p] as usize;
            if sc < s_count {
                let dst = cursor[sc];
                cursor[sc] = dst + 1;
                pairs[dst] = (ctx.csr_mz[p], h as i32);
            }
        }
    }
    // Sort each scan's points stably by m/z in parallel
    let scan_slices: Vec<(usize, usize)> = (0..s_count)
        .map(|s| (sp_offsets[s], sp_offsets[s + 1]))
        .collect();
    // Split mutable slices safely by parallel sorting into per-scan buckets or using chunked sort:
    // Actually we can build Vec<Vec<(f64, i32)>>? No, safe disjoint slices via split_at_mut!
    {
        let mut rest = pairs.as_mut_slice();
        let mut mut_slices: Vec<&mut [(f64, i32)]> = Vec::with_capacity(s_count);
        for &(s, e) in &scan_slices {
            let (head, tail) = rest.split_at_mut(e - s);
            mut_slices.push(head);
            rest = tail;
        }
        mut_slices.into_par_iter().for_each(|sl| {
            sl.sort_by(|a, b| a.0.total_cmp(&b.0));
        });
    }
    let mut sp_mz = Vec::with_capacity(running);
    let mut sp_hill = Vec::with_capacity(running);
    for (m, h) in pairs {
        sp_mz.push(m);
        sp_hill.push(h);
    }

    let mut hill_to_cands: HashMap<usize, Vec<usize>> = HashMap::with_capacity(ctx.candidates.len() * 3);
    let mut mono_to_cands: HashMap<usize, Vec<usize>> = HashMap::with_capacity(ctx.candidates.len());
    for (c_idx, cand) in ctx.candidates.iter().enumerate() {
        mono_to_cands.entry(cand.mono_idx).or_default().push(c_idx);
        for &h in &cand.hill_indices {
            hill_to_cands.entry(h).or_default().push(c_idx);
        }
    }

    PreparedContextIndex {
        ordered_hills,
        ordered_mz,
        sp_offsets,
        sp_mz,
        sp_hill,
        hill_to_cands,
        mono_to_cands,
    }
}

fn evaluate_event_in_context(
    ev: &Ms2EventInput,
    ctx: &StrictContextData<'_>,
    idx: &PreparedContextIndex,
    faims_group_count: usize,
    cmin: i32,
    cmax: i32,
    ppm: f64,
    rt_tolerance: f64,
    itol: f64,
    offsets: &[i32],
) -> EventPassOut {
    let mut flags = 0u32;
    let mz_opt = ev.selected_mz.filter(|v| v.is_finite() && *v > 0.0);
    if mz_opt.is_none() {
        flags |= FLAG_INVALID_SELECTED_MZ;
    }
    let ch_opt = ev.charge.filter(|&c| c >= cmin && c <= cmax);
    if ch_opt.is_none() {
        flags |= FLAG_INVALID_CHARGE;
    }
    let rt_opt = ev.rt_sec.filter(|v| v.is_finite());
    if rt_opt.is_none() {
        flags |= FLAG_INVALID_RT;
    }
    if faims_group_count > 1 && (ev.faims_cv.is_none() || !faims_matches(ev.faims_cv, ctx.faims_cv)) {
        flags |= FLAG_UNRESOLVED_FAIMS;
    } else if ev.faims_cv.is_some() && ctx.faims_cv.is_some() && !faims_matches(ev.faims_cv, ctx.faims_cv) {
        flags |= FLAG_UNRESOLVED_FAIMS;
    }
    if flags != 0 {
        return EventPassOut {
            eligible: false,
            flags,
            diagnostic_flags: 0,
            local_cand_count: None,
            local_hills: Vec::new(),
            edges: Vec::new(),
        };
    }

    let mz = mz_opt.unwrap();
    let charge = ch_opt.unwrap();
    let rt = rt_opt.unwrap();
    let win = event_window(ev);

    // 1. Observed isolation hills (exact match to _observed_isolation_hills)
    let observed_isolation: Option<HashSet<usize>> = if let Some(p) = ev.precursor_ms1_index {
        let lookup = if let Some((wlo, whi)) = win {
            let delta = wlo.abs().max(whi.abs()) * ppm * 1e-6;
            Some((wlo - delta, whi + delta))
        } else {
            let delta = mz * ppm * 1e-6;
            Some((mz - delta, mz + delta))
        };
        if let (Some((llo, lhi)), true) = (lookup, win.is_some()) {
            let mut obs = HashSet::new();
            for src in [p, p - 1, p + 1] {
                if let Some(&loc) = ctx.source_to_local.get(&src) {
                    let s = idx.sp_offsets[loc];
                    let e = idx.sp_offsets[loc + 1];
                    let mzs = &idx.sp_mz[s..e];
                    let lo = mzs.partition_point(|&x| x < llo);
                    let hi = lo + mzs[lo..].partition_point(|&x| x <= lhi);
                    for &h in &idx.sp_hill[s + lo..s + hi] {
                        obs.insert(h as usize);
                    }
                }
            }
            Some(obs)
        } else {
            None
        }
    } else {
        None
    };

    // 2. Association local matches + mono fallback (exact match to prepare_association_context)
    let mut assoc_local_matches: HashSet<usize> = HashSet::new();
    let mut support_lookup_matches: HashSet<usize> = HashSet::new();
    for &off in offsets {
        let mono_mz = mz - (off as f64) * C13_C12_MASS_DIFF / (charge as f64);
        let delta = mono_mz * ppm * 1e-6;
        let lo = idx.ordered_mz.partition_point(|&x| x < mono_mz - delta);
        let hi = lo + idx.ordered_mz[lo..].partition_point(|&x| x <= mono_mz + delta);
        for &h_idx in &idx.ordered_hills[lo..hi] {
            let hs = ctx.csr_offsets[h_idx] as usize;
            let he = ctx.csr_offsets[h_idx + 1] as usize;
            let rt_lo = ctx.rt_by_local[ctx.csr_scans[hs] as usize];
            let rt_hi = ctx.rt_by_local[ctx.csr_scans[he - 1] as usize];
            if rt_distance(rt, rt_lo, rt_hi) > rt_tolerance {
                continue;
            }
            if source_scan_match_one(ctx, h_idx, ev.precursor_ms1_index) {
                assoc_local_matches.insert(h_idx);
            }
            if observed_isolation.is_none() {
                support_lookup_matches.insert(h_idx);
            }
        }
    }

    // 3. Collect candidate indices to test (exact union of events_by_mono + events_by_observed_hill)
    let mut cand_ids: Vec<usize> = Vec::new();
    for &h in &support_lookup_matches {
        if let Some(list) = idx.mono_to_cands.get(&h) {
            cand_ids.extend_from_slice(list);
        }
    }
    if let Some(ref obs) = observed_isolation {
        for &h in obs {
            if let Some(list) = idx.hill_to_cands.get(&h) {
                cand_ids.extend_from_slice(list);
            }
        }
    }
    cand_ids.sort_unstable();
    cand_ids.dedup();

    // 4. Evaluate each candidate (exact port of annotate_candidate_association)
    let mut diag_flags = 0u32;
    let mut edges: Vec<EdgeResult> = Vec::new();

    for c_idx in cand_ids {
        let cand = &ctx.candidates[c_idx];
        if cand.charge != charge {
            continue;
        }
        let mut best_ppm = f64::INFINITY;
        let mut best_off = 0i32;
        for &off in offsets {
            let expected = cand.hill_mz_1 + (off as f64) * C13_C12_MASS_DIFF / (charge as f64);
            let err = (mz - expected).abs() * 1e6 / expected;
            let better = err < best_ppm
                || (err == best_ppm
                    && (off.abs() < best_off.abs() || (off.abs() == best_off.abs() && off < best_off)));
            if better {
                best_ppm = err;
                best_off = off;
            }
        }
        if best_ppm > ppm {
            continue;
        }
        let mut c_diag = FLAG_MZ_MATCH | FLAG_STANDARD_CANDIDATE;
        diag_flags |= c_diag;

        let ms = ctx.csr_offsets[cand.mono_idx] as usize;
        let me = ctx.csr_offsets[cand.mono_idx + 1] as usize;
        let mono_rt_lo = ctx.rt_by_local[ctx.csr_scans[ms] as usize];
        let mono_rt_hi = ctx.rt_by_local[ctx.csr_scans[me - 1] as usize];
        let dist_rt = rt_distance(rt, mono_rt_lo, mono_rt_hi);
        if dist_rt > rt_tolerance {
            continue;
        }
        c_diag |= if dist_rt == 0.0 {
            FLAG_RT_INSIDE
        } else {
            FLAG_RT_TOLERANCE
        };
        diag_flags |= c_diag;

        let (scan_support, scan_distance, mut edge_flags) =
            source_scan_match_hills(ctx, &cand.hill_indices, ev.precursor_ms1_index);
        if scan_support == 0.0 {
            continue;
        }
        c_diag |= edge_flags;
        diag_flags |= c_diag;

        let (isolation_support, isolated_idx) = if let Some((wlo, whi)) = win {
            let mut best_iso: Option<(f64, i32, i32)> = None;
            if let Some(p) = ev.precursor_ms1_index {
                for src in [p, p - 1, p + 1] {
                    let Some(&loc) = ctx.source_to_local.get(&src) else {
                        continue;
                    };
                    for (iso_i, &h_idx) in cand.hill_indices.iter().enumerate() {
                        if let Some((pt_mz, pt_int)) = hill_point_at_scan(ctx, h_idx, loc as i32) {
                            if pt_mz >= wlo && pt_mz <= whi {
                                let key = (pt_int, -(iso_i as i32), iso_i as i32);
                                let replace = match best_iso {
                                    None => true,
                                    Some(b) => key.0 > b.0 || (key.0 == b.0 && key.1 > b.1),
                                };
                                if replace {
                                    best_iso = Some(key);
                                }
                            }
                        }
                    }
                }
            } else {
                for (iso_i, &h_idx) in cand.hill_indices.iter().enumerate() {
                    let hm = ctx.mz_median[h_idx];
                    if hm >= wlo && hm <= whi {
                        best_iso = Some((0.0, -(iso_i as i32), iso_i as i32));
                        break;
                    }
                }
            }
            let Some(b) = best_iso else {
                diag_flags |= c_diag | FLAG_ISOLATION_EXCLUDES;
                continue;
            };
            edge_flags |= FLAG_ISOLATION_INTERSECTS;
            c_diag |= FLAG_ISOLATION_INTERSECTS;
            (1.0, if ev.precursor_ms1_index.is_some() { Some(b.2) } else { None })
        } else {
            edge_flags |= FLAG_ISOLATION_UNAVAILABLE;
            c_diag |= FLAG_ISOLATION_UNAVAILABLE;
            (0.75, None)
        };
        diag_flags |= c_diag;

        let mz_support = (1.0 - best_ppm / ppm).max(0.0);
        let rt_support = if dist_rt == 0.0 {
            edge_flags |= FLAG_RT_INSIDE;
            1.0
        } else if rt_tolerance != 0.0 {
            edge_flags |= FLAG_RT_TOLERANCE;
            (1.0 - dist_rt / rt_tolerance).max(0.0)
        } else {
            0.0
        };

        // Composite score components (generic_ms2_composite_score = True)
        let local_scan_opt = ev
            .precursor_ms1_index
            .and_then(|p| ctx.source_to_local.get(&p).copied());
        let (ev_apex_sup, iso_cos_sup, iso_cnt_sup, iso_mass_sup, coel_sup, pt_sup) =
            if let Some(loc_scan) = local_scan_opt {
                let mut env_by_scan: HashMap<i32, f64> = HashMap::new();
                let mut iso_apex_scans: Vec<i32> = Vec::with_capacity(cand.hill_indices.len());
                for &h_idx in &cand.hill_indices {
                    let hs = ctx.csr_offsets[h_idx] as usize;
                    let he = ctx.csr_offsets[h_idx + 1] as usize;
                    if hs < he {
                        let mut best_i = f64::NEG_INFINITY;
                        let mut best_sc = ctx.csr_scans[hs];
                        for p in hs..he {
                            let sc = ctx.csr_scans[p];
                            let iv = ctx.csr_intensity[p];
                            if iv > best_i {
                                best_i = iv;
                                best_sc = sc;
                            }
                            *env_by_scan.entry(sc).or_insert(0.0) += iv;
                        }
                        iso_apex_scans.push(best_sc);
                    }
                }
                let env_apex = env_by_scan.values().copied().fold(0.0f64, f64::max);
                let ev_ap = if env_apex > 0.0 {
                    (*env_by_scan.get(&(loc_scan as i32)).unwrap_or(&0.0) / env_apex)
                        .clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let mono_pts = (me - ms) as f64;
                let p_sup = (mono_pts / 5.0).min(1.0);
                let ic_sup = ((cand.cos_cor_isotopes - 0.6) / 0.4).clamp(0.0, 1.0);
                let in_sup = ((cand.n_isotopes as f64) / 4.0).min(1.0);
                let im_sup = match cand.mean_iso_mass_error {
                    Some(m_err) => (1.0 - m_err / itol.max(1e-12)).max(0.0),
                    None => 0.0,
                };
                let co_sup = if iso_apex_scans.len() >= 2 {
                    let min_s = *iso_apex_scans.iter().min().unwrap();
                    let max_s = *iso_apex_scans.iter().max().unwrap();
                    (1.0 - ((max_s - min_s) as f64) / 5.0).max(0.0)
                } else {
                    0.0
                };
                (ev_ap, ic_sup, in_sup, im_sup, co_sup, p_sup)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

        let sel_int_sup = match ev.selected_intensity.filter(|v| v.is_finite() && *v > 0.0) {
            None => 0.5,
            Some(reference) => {
                if let Some(loc_scan) = local_scan_opt {
                    if best_off >= 0 && (best_off as usize) < cand.hill_indices.len() {
                        let h_idx = cand.hill_indices[best_off as usize];
                        if let Some((_, obs)) = hill_point_at_scan(ctx, h_idx, loc_scan as i32) {
                            if obs.is_finite() && obs > 0.0 {
                                let ratio = obs.min(reference) / obs.max(reference);
                                (-(ratio.ln().abs()) / 10.0_f64.ln()).exp()
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            }
        };

        let joint_vals = [mz_support, sel_int_sup, ev_apex_sup, iso_cos_sup];
        let joint_sup = if joint_vals.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            0.0
        } else {
            let prod = joint_vals
                .iter()
                .map(|&v| v.clamp(0.0, 1.0))
                .product::<f64>();
            prod.powf(0.25)
        };

        let comps = [
            mz_support,
            sel_int_sup,
            ev_apex_sup,
            iso_cos_sup,
            scan_support,
            isolation_support,
            rt_support,
            iso_cnt_sup,
            iso_mass_sup,
            coel_sup,
            pt_sup,
            joint_sup,
        ];
        let mut support = 0.0f64;
        for i in 0..12 {
            support += SCORE_WEIGHTS[i] * comps[i].clamp(0.0, 1.0);
        }
        edge_flags |= FLAG_MZ_MATCH | FLAG_STANDARD_CANDIDATE;

        edges.push(EdgeResult {
            feature_idx: cand.feature_idx,
            support,
            offset: best_off,
            ppm_error: best_ppm,
            rt_distance: dist_rt,
            scan_distance,
            isolated_index: isolated_idx,
            flags: edge_flags,
            components: comps,
        });
    }

    let local_hills: Vec<usize> = assoc_local_matches.into_iter().collect();
    let local_cnt = local_hills.len();
    EventPassOut {
        eligible: true,
        flags: FLAG_ELIGIBLE,
        diagnostic_flags: diag_flags,
        local_cand_count: Some(local_cnt),
        local_hills,
        edges,
    }
}

fn quantile_linear(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let idx = q * ((n - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

struct BuiltPassOutput {
    rows: Vec<BuiltAssocRow>,
    eligible_event_count: usize,
    association_local_hill_count: usize,
    local_candidate_counts: Vec<usize>,
    status_counts: HashMap<&'static str, usize>,
    best_edge_components: [Vec<f64>; 12],
}

struct BuiltAssocRow {
    event_id: i64,
    feature_id: Option<i64>,
    status: &'static str,
    offset: Option<i32>,
    isolated_index: Option<i32>,
    mz_error_ppm: Option<f64>,
    rt_distance_sec: Option<f64>,
    precursor_scan_distance: Option<i32>,
    association_support: Option<f64>,
    score_components: Option<[f64; 12]>,
    reason_flags: u32,
}

fn run_one_pass(
    events: &[Ms2EventInput],
    contexts: &[StrictContextData<'_>],
    indices: &[PreparedContextIndex],
    cmin: i32,
    cmax: i32,
    ppm: f64,
    rt_tolerance: f64,
    itol: f64,
    offsets: &[i32],
) -> BuiltPassOutput {
    let n_ctx = contexts.len();
    let n_ev = events.len();
    let mut eligible_total = 0usize;
    let mut local_hill_total = 0usize;
    let mut local_counts: Vec<usize> = Vec::with_capacity(n_ev);

    let mut agg_eligible = vec![false; n_ev];
    let mut agg_flags = vec![0u32; n_ev];
    let mut agg_diag = vec![0u32; n_ev];
    let mut agg_has = vec![false; n_ev];
    let mut agg_edges: Vec<Vec<EdgeResult>> = (0..n_ev).map(|_| Vec::new()).collect();

    for c_i in 0..n_ctx {
        let ctx = &contexts[c_i];
        let idx = &indices[c_i];
        let per_ev: Vec<EventPassOut> = events
            .par_iter()
            .map(|ev| {
                evaluate_event_in_context(
                    ev,
                    ctx,
                    idx,
                    n_ctx,
                    cmin,
                    cmax,
                    ppm,
                    rt_tolerance,
                    itol,
                    offsets,
                )
            })
            .collect();

        let mut ctx_local_hills: HashSet<usize> = HashSet::new();
        for (e_i, mut out) in per_ev.into_iter().enumerate() {
            if out.eligible {
                eligible_total += 1;
                if let Some(cnt) = out.local_cand_count {
                    local_counts.push(cnt);
                }
                for h in out.local_hills {
                    ctx_local_hills.insert(h);
                }
            }
            if out.eligible || !agg_has[e_i] {
                agg_eligible[e_i] = out.eligible;
                agg_flags[e_i] = out.flags;
                agg_diag[e_i] = out.diagnostic_flags;
                agg_has[e_i] = true;
            }
            agg_edges[e_i].append(&mut out.edges);
        }
        local_hill_total += ctx_local_hills.len();
    }

    let mut best_edge_components: [Vec<f64>; 12] = Default::default();
    let mut status_counts: HashMap<&'static str, usize> = HashMap::new();
    let mut rows = Vec::with_capacity(n_ev);

    for e_i in 0..n_ev {
        let edges = &mut agg_edges[e_i];
        if !edges.is_empty() {
            // Best edge for summary component stats (exact match to hybrid_generic_association.py:107)
            let mut best_sum_idx = 0usize;
            for k in 1..edges.len() {
                let a = &edges[k];
                let b = &edges[best_sum_idx];
                let better = a.support > b.support
                    || (a.support == b.support
                        && (-a.offset.abs() > -b.offset.abs()
                            || (-a.offset.abs() == -b.offset.abs() && -a.offset > -b.offset)));
                if better {
                    best_sum_idx = k;
                }
            }
            let comps = edges[best_sum_idx].components;
            for j in 0..12 {
                if comps[j].is_finite() {
                    best_edge_components[j].push(comps[j]);
                }
            }
        }

        let base_flags = agg_flags[e_i] | agg_diag[e_i];
        let row = if !agg_eligible[e_i] {
            BuiltAssocRow {
                event_id: events[e_i].event_id,
                feature_id: None,
                status: "ineligible_association",
                offset: None,
                isolated_index: None,
                mz_error_ppm: None,
                rt_distance_sec: None,
                precursor_scan_distance: None,
                association_support: None,
                score_components: None,
                reason_flags: base_flags,
            }
        } else if !edges.is_empty() {
            edges.sort_by(|a, b| {
                (-a.support)
                    .total_cmp(&(-b.support))
                    .then_with(|| a.offset.abs().cmp(&b.offset.abs()))
                    .then_with(|| a.offset.cmp(&b.offset))
                    .then_with(|| a.feature_idx.cmp(&b.feature_idx))
            });
            let best = &edges[0];
            if edges.len() > 1 && (best.support - edges[1].support).abs() <= 1e-6 {
                BuiltAssocRow {
                    event_id: events[e_i].event_id,
                    feature_id: None,
                    status: "ambiguous",
                    offset: None,
                    isolated_index: None,
                    mz_error_ppm: None,
                    rt_distance_sec: None,
                    precursor_scan_distance: None,
                    association_support: None,
                    score_components: None,
                    reason_flags: base_flags,
                }
            } else {
                BuiltAssocRow {
                    event_id: events[e_i].event_id,
                    feature_id: Some(best.feature_idx),
                    status: "matched_existing_feature",
                    offset: Some(best.offset),
                    isolated_index: best.isolated_index,
                    mz_error_ppm: Some(best.ppm_error),
                    rt_distance_sec: Some(best.rt_distance),
                    precursor_scan_distance: best.scan_distance,
                    association_support: Some(best.support),
                    score_components: Some(best.components),
                    reason_flags: base_flags | best.flags | FLAG_SELECTED_CANDIDATE,
                }
            }
        } else {
            BuiltAssocRow {
                event_id: events[e_i].event_id,
                feature_id: None,
                status: "no_standard_candidate",
                offset: None,
                isolated_index: None,
                mz_error_ppm: None,
                rt_distance_sec: None,
                precursor_scan_distance: None,
                association_support: None,
                score_components: None,
                reason_flags: base_flags,
            }
        };
        *status_counts.entry(row.status).or_insert(0) += 1;
        rows.push(row);
    }

    BuiltPassOutput {
        rows,
        eligible_event_count: eligible_total,
        association_local_hill_count: local_hill_total,
        local_candidate_counts: local_counts,
        status_counts,
        best_edge_components,
    }
}

fn pass_output_to_py<'py>(
    py: Python<'py>,
    run_id: &str,
    out: BuiltPassOutput,
) -> PyResult<Bound<'py, PyTuple>> {
    let run_id_py = run_id.into_pyobject(py)?;
    let rows_list = PyList::empty(py);
    for r in out.rows {
        let d = PyDict::new(py);
        d.set_item("run_id", &run_id_py)?;
        d.set_item("ms2_event_id", r.event_id)?;
        d.set_item("feature_id", r.feature_id)?;
        d.set_item("status", r.status)?;
        d.set_item("selected_ion_isotope_offset", r.offset)?;
        d.set_item("isolated_isotope_index", r.isolated_index)?;
        d.set_item("mz_error_ppm", r.mz_error_ppm)?;
        d.set_item("rt_distance_sec", r.rt_distance_sec)?;
        d.set_item("precursor_scan_distance", r.precursor_scan_distance)?;
        d.set_item("association_support", r.association_support)?;
        if let Some(comps) = r.score_components {
            let cd = PyDict::new(py);
            for i in 0..12 {
                cd.set_item(SCORE_WEIGHT_NAMES[i], comps[i])?;
            }
            d.set_item("_score_components", cd)?;
        } else {
            d.set_item("_score_components", py.None())?;
        }
        d.set_item("reason_flags", r.reason_flags as i64)?;
        rows_list.append(d)?;
    }

    let summary = PyDict::new(py);
    summary.set_item("eligible_event_count", out.eligible_event_count)?;
    summary.set_item("association_local_hill_count", out.association_local_hill_count)?;
    summary.set_item("local_candidate_counts", PyList::new(py, out.local_candidate_counts)?)?;

    let st_dict = PyDict::new(py);
    for (k, v) in out.status_counts {
        st_dict.set_item(k, v)?;
    }
    summary.set_item("status_counts", st_dict)?;

    let comp_summary = PyDict::new(py);
    let mut name_idx: Vec<(usize, &str)> = SCORE_WEIGHT_NAMES.iter().copied().enumerate().collect();
    name_idx.sort_by_key(|&(_, name)| name);
    for (i, name) in name_idx {
        let mut vals = out.best_edge_components[i].clone();
        if vals.is_empty() {
            continue;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        let item = PyDict::new(py);
        item.set_item("count", vals.len())?;
        item.set_item("min", vals[0])?;
        item.set_item("p10", quantile_linear(&vals, 0.10))?;
        item.set_item("median", quantile_linear(&vals, 0.50))?;
        item.set_item("p90", quantile_linear(&vals, 0.90))?;
        item.set_item("max", *vals.last().unwrap())?;
        comp_summary.set_item(name, item)?;
    }
    summary.set_item("best_edge_score_components", comp_summary)?;

    PyTuple::new(py, [rows_list.into_any(), summary.into_any()])
}

fn parse_events_py(list: &Bound<'_, PyList>) -> PyResult<Vec<Ms2EventInput>> {
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        let t = item.cast::<PyTuple>()?;
        out.push(Ms2EventInput {
            event_id: t.get_item(0)?.extract()?,
            selected_mz: t.get_item(1)?.extract()?,
            charge: t.get_item(2)?.extract()?,
            rt_sec: t.get_item(3)?.extract()?,
            precursor_ms1_index: t.get_item(4)?.extract()?,
            iso_target: t.get_item(5)?.extract()?,
            iso_lower: t.get_item(6)?.extract()?,
            iso_upper: t.get_item(7)?.extract()?,
            selected_intensity: t.get_item(8)?.extract()?,
            faims_cv: t.get_item(9)?.extract()?,
        });
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    run_id,
    target_events,
    decoy_events,
    contexts_py,
    cmin,
    cmax,
    ppm,
    rt_tolerance,
    itol,
    offsets,
    workers=1
))]
#[allow(clippy::too_many_arguments)]
pub fn generic_standard_link_pair_native<'py>(
    py: Python<'py>,
    run_id: &str,
    target_events: &Bound<'py, PyList>,
    decoy_events: &Bound<'py, PyList>,
    contexts_py: &Bound<'py, PyList>,
    cmin: i32,
    cmax: i32,
    ppm: f64,
    rt_tolerance: f64,
    itol: f64,
    offsets: Vec<i32>,
    workers: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let t_events = parse_events_py(target_events)?;
    let d_events = parse_events_py(decoy_events)?;

    struct CtxGuard<'py> {
        faims_cv: Option<f64>,
        mz_median: PyReadonlyArray1<'py, f64>,
        csr_offsets: PyReadonlyArray1<'py, i64>,
        csr_scans: PyReadonlyArray1<'py, i32>,
        csr_mz: PyReadonlyArray1<'py, f64>,
        csr_intensity: PyReadonlyArray1<'py, f64>,
        rt_by_local: PyReadonlyArray1<'py, f64>,
        source_scans: PyReadonlyArray1<'py, i32>,
        candidates: Vec<StrictCandInput>,
    }

    let mut guards = Vec::with_capacity(contexts_py.len());
    for item in contexts_py.iter() {
        let t = item.cast::<PyTuple>()?;
        let cands_py = t.get_item(8)?.cast_into::<PyList>()?;
        let mut cands = Vec::with_capacity(cands_py.len());
        for c_item in cands_py.iter() {
            let ct = c_item.cast::<PyTuple>()?;
            cands.push(StrictCandInput {
                feature_idx: ct.get_item(0)?.extract()?,
                mono_idx: ct.get_item(1)?.extract()?,
                charge: ct.get_item(2)?.extract()?,
                hill_mz_1: ct.get_item(3)?.extract()?,
                cos_cor_isotopes: ct.get_item(4)?.extract()?,
                n_isotopes: ct.get_item(5)?.extract()?,
                mean_iso_mass_error: ct.get_item(6)?.extract()?,
                hill_indices: ct.get_item(7)?.extract()?,
            });
        }
        guards.push(CtxGuard {
            faims_cv: t.get_item(0)?.extract()?,
            mz_median: t.get_item(1)?.extract()?,
            csr_offsets: t.get_item(2)?.extract()?,
            csr_scans: t.get_item(3)?.extract()?,
            csr_mz: t.get_item(4)?.extract()?,
            csr_intensity: t.get_item(5)?.extract()?,
            rt_by_local: t.get_item(6)?.extract()?,
            source_scans: t.get_item(7)?.extract()?,
            candidates: cands,
        });
    }

    let ctxs: Vec<StrictContextData<'_>> = guards
        .iter()
        .map(|g| -> PyResult<StrictContextData<'_>> {
            let src_s = g.source_scans.as_slice()?;
            let mut s2l = HashMap::with_capacity(src_s.len());
            for (loc, &src) in src_s.iter().enumerate() {
                s2l.insert(src, loc);
            }
            Ok(StrictContextData {
                faims_cv: g.faims_cv,
                mz_median: g.mz_median.as_slice()?,
                csr_offsets: g.csr_offsets.as_slice()?,
                csr_scans: g.csr_scans.as_slice()?,
                csr_mz: g.csr_mz.as_slice()?,
                csr_intensity: g.csr_intensity.as_slice()?,
                rt_by_local: g.rt_by_local.as_slice()?,
                source_to_local: s2l,
                scan_count: src_s.len(),
                candidates: g
                    .candidates
                    .iter()
                    .map(|c| StrictCandInput {
                        feature_idx: c.feature_idx,
                        mono_idx: c.mono_idx,
                        charge: c.charge,
                        hill_mz_1: c.hill_mz_1,
                        cos_cor_isotopes: c.cos_cor_isotopes,
                        n_isotopes: c.n_isotopes,
                        mean_iso_mass_error: c.mean_iso_mass_error,
                        hill_indices: c.hill_indices.clone(),
                    })
                    .collect(),
            })
        })
        .collect::<PyResult<_>>()?;

    let (target_out, decoy_out) = py.detach(|| {
        run_in_pool(workers, || {
            // Build scan-point and hill-mz indices ONCE and share across target + decoy!
            let indices: Vec<PreparedContextIndex> =
                ctxs.iter().map(build_context_index).collect();
            let t_out = run_one_pass(
                &t_events,
                &ctxs,
                &indices,
                cmin,
                cmax,
                ppm,
                rt_tolerance,
                itol,
                &offsets,
            );
            let d_out = run_one_pass(
                &d_events,
                &ctxs,
                &indices,
                cmin,
                cmax,
                ppm,
                rt_tolerance,
                itol,
                &offsets,
            );
            (t_out, d_out)
        })
    })?;

    let py_t = pass_output_to_py(py, run_id, target_out)?;
    let py_d = pass_output_to_py(py, run_id, decoy_out)?;
    PyTuple::new(py, [py_t.into_any(), py_d.into_any()])
}
