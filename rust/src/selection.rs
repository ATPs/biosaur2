use std::cmp::Ordering;
use std::collections::HashSet;

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::isotopes::checking_cos_correlation_for_carbon;

struct CandRecord {
    orig_idx: usize,
    mono_hill_id: i64,
    mono_idx: usize,
    apex_intensity: f64,
    hill_mz_1: f64,
    charge: i32,
    n_isotopes: i32,
    cos_cor: f64,
    iso_hill_ids: Vec<i64>,
    iso_abs_err: Vec<f64>,
    theor: Vec<f64>,
    exp: Vec<f64>,
    // Cached conflict sort key fields
    mean_abs_err: f64,
    sorted_hill_ids: Vec<i64>,
    shortened: bool,
}

impl CandRecord {
    fn refresh_key(&mut self) {
        if self.iso_abs_err.is_empty() {
            self.mean_abs_err = f64::INFINITY;
        } else {
            let sum: f64 = self.iso_abs_err.iter().copied().sum();
            self.mean_abs_err = sum / (self.iso_abs_err.len() as f64);
        }
        self.sorted_hill_ids.clear();
        self.sorted_hill_ids.push(self.mono_hill_id);
        self.sorted_hill_ids.extend_from_slice(&self.iso_hill_ids);
        self.sorted_hill_ids.sort_unstable();
    }
}

#[inline]
fn cmp_conflict(a: &CandRecord, b: &CandRecord) -> Ordering {
    let sa = -((a.n_isotopes as f64) + a.cos_cor);
    let sb = -((b.n_isotopes as f64) + b.cos_cor);
    sa.total_cmp(&sb)
        .then_with(|| (-a.n_isotopes).cmp(&(-b.n_isotopes)))
        .then_with(|| (-a.cos_cor).total_cmp(&(-b.cos_cor)))
        .then_with(|| (-a.apex_intensity).total_cmp(&(-b.apex_intensity)))
        .then_with(|| a.mean_abs_err.total_cmp(&b.mean_abs_err))
        .then_with(|| a.hill_mz_1.total_cmp(&b.hill_mz_1))
        .then_with(|| a.charge.cmp(&b.charge))
        .then_with(|| a.sorted_hill_ids.cmp(&b.sorted_hill_ids))
}

#[pyfunction]
#[pyo3(signature = (ready, apex_intensities, apex_rts, track_rejects=false))]
pub fn select_nonconflicting_native<'py>(
    py: Python<'py>,
    ready: &Bound<'py, PyList>,
    apex_intensities: PyReadonlyArray1<'py, f64>,
    apex_rts: PyReadonlyArray1<'py, f64>,
    track_rejects: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let apex_s = apex_intensities.as_slice()?;
    let rt_s = apex_rts.as_slice()?;
    let n = ready.len();

    let mut cands: Vec<CandRecord> = Vec::with_capacity(n);
    for (orig_idx, item) in ready.iter().enumerate() {
        let d = item.cast::<PyDict>()?;
        let mono_hill_id: i64 = d.get_item("monoisotope hill idx")?.unwrap().extract()?;
        let mono_idx: usize = d.get_item("monoisotope idx")?.unwrap().extract()?;
        let hill_mz_1: f64 = d.get_item("hill_mz_1")?.unwrap().extract()?;
        let charge: i32 = d.get_item("charge")?.unwrap().extract()?;
        let n_isotopes: i32 = d.get_item("nIsotopes")?.unwrap().extract()?;
        let cos_cor: f64 = d.get_item("cos_cor_isotopes")?.unwrap().extract()?;

        let iso_obj = d.get_item("isotopes")?.unwrap();
        let mut iso_hill_ids = Vec::with_capacity(9);
        let mut iso_abs_err = Vec::with_capacity(9);
        for iso_item in iso_obj.try_iter()? {
            let iso_d = iso_item?.cast_into::<PyDict>()?;
            let h_id: i64 = iso_d.get_item("isotope_hill_idx")?.unwrap().extract()?;
            let err: f64 = iso_d.get_item("mass_diff_ppm")?.unwrap().extract()?;
            iso_hill_ids.push(h_id);
            iso_abs_err.push(err.abs());
        }

        let pair_obj = d.get_item("intensity_array_for_cos_corr")?.unwrap();
        let mut pair_iter = pair_obj.try_iter()?;
        let theor: Vec<f64> = pair_iter.next().unwrap()?.extract()?;
        let exp: Vec<f64> = pair_iter.next().unwrap()?.extract()?;

        let mut rec = CandRecord {
            orig_idx,
            mono_hill_id,
            mono_idx,
            apex_intensity: apex_s[mono_idx],
            hill_mz_1,
            charge,
            n_isotopes,
            cos_cor,
            iso_hill_ids,
            iso_abs_err,
            theor,
            exp,
            mean_abs_err: f64::INFINITY,
            sorted_hill_ids: Vec::with_capacity(10),
            shortened: false,
        };
        rec.refresh_key();
        cands.push(rec);
    }

    // Run exact candidate_selection.py cur_isotopes loop with GIL released
    let (accepted_out, rejected_out, ready_set_vec) = py.detach(|| {
        if cands.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let mut pending: Vec<usize> = (0..cands.len()).collect();
        pending.sort_by(|&a, &b| cmp_conflict(&cands[a], &cands[b]));

        let mut ready_set: HashSet<i64> = HashSet::with_capacity(cands.len() * 3);
        let mut accepted: Vec<usize> = Vec::with_capacity(cands.len());
        let mut rejected: Vec<usize> = if track_rejects {
            Vec::with_capacity(cands.len())
        } else {
            Vec::new()
        };

        let mut cur_isotopes = cands[pending[0]].n_isotopes;
        let mut head = 0usize;

        while head < pending.len() {
            let mut ci = pending[head];
            if cands[ci].n_isotopes < cur_isotopes {
                cur_isotopes = cands[ci].n_isotopes;
                pending[head..].sort_by(|&a, &b| cmp_conflict(&cands[a], &cands[b]));
                ci = pending[head];
            }

            let mono_hill = cands[ci].mono_hill_id;
            if !ready_set.contains(&mono_hill) {
                let mut first_conflict: Option<usize> = None;
                for (pos, &iso_h) in cands[ci].iso_hill_ids.iter().enumerate() {
                    if ready_set.contains(&iso_h) {
                        first_conflict = Some(pos);
                        break;
                    }
                }
                if first_conflict.is_none() {
                    accepted.push(ci);
                    ready_set.insert(mono_hill);
                    for &iso_h in &cands[ci].iso_hill_ids {
                        ready_set.insert(iso_h);
                    }
                    head += 1;
                    continue;
                }

                let rem_len = first_conflict.unwrap();
                if rem_len > 0 {
                    let iso_count = rem_len + 1;
                    let th_end = iso_count.min(cands[ci].theor.len());
                    let ex_end = iso_count.min(cands[ci].exp.len());
                    let (cos_f32, _passed) = checking_cos_correlation_for_carbon(
                        &cands[ci].theor[..th_end],
                        &cands[ci].exp[..ex_end],
                        0.6f32,
                    );
                    if cos_f32 != 0.0 {
                        let rec = &mut cands[ci];
                        rec.shortened = true;
                        rec.cos_cor = cos_f32 as f64;
                        rec.iso_hill_ids.truncate(rem_len);
                        rec.iso_abs_err.truncate(rem_len);
                        rec.n_isotopes = iso_count as i32;
                        rec.theor.truncate(th_end);
                        rec.exp.truncate(ex_end);
                        rec.refresh_key();
                        // Re-rank the shortened envelope on next loop iteration
                        continue;
                    }
                }
            }

            if track_rejects || cands[ci].shortened {
                rejected.push(ci);
            }
            head += 1;
        }

        // Sort accepted by exact `final_feature_key`:
        // (hill_mz_1, apex_rt, charge, mono_hill_id, sorted_hill_ids)
        accepted.sort_by(|&a, &b| {
            let ca = &cands[a];
            let cb = &cands[b];
            ca.hill_mz_1
                .total_cmp(&cb.hill_mz_1)
                .then_with(|| rt_s[ca.mono_idx].total_cmp(&rt_s[cb.mono_idx]))
                .then_with(|| ca.charge.cmp(&cb.charge))
                .then_with(|| ca.mono_hill_id.cmp(&cb.mono_hill_id))
                .then_with(|| ca.sorted_hill_ids.cmp(&cb.sorted_hill_ids))
        });

        let acc_tuples: Vec<(usize, bool, usize, i32, f64)> = accepted
            .into_iter()
            .map(|ci| {
                let c = &cands[ci];
                (c.orig_idx, c.shortened, c.iso_hill_ids.len(), c.n_isotopes, c.cos_cor)
            })
            .collect();
        let rej_tuples: Vec<(usize, bool, usize, i32, f64)> = rejected
            .into_iter()
            .map(|ci| {
                let c = &cands[ci];
                (c.orig_idx, c.shortened, c.iso_hill_ids.len(), c.n_isotopes, c.cos_cor)
            })
            .collect();
        let rset: Vec<i64> = ready_set.into_iter().collect();
        (acc_tuples, rej_tuples, rset)
    });

    let py_acc = PyList::new(py, accepted_out)?;
    let py_rej = PyList::new(py, rejected_out)?;
    let py_set = PyList::new(py, ready_set_vec)?;
    PyTuple::new(py, [py_acc.into_any(), py_rej.into_any(), py_set.into_any()])
}

/// Fast calibration filter matching `main.py:_filter_one_isotope_candidate`.
#[pyfunction]
#[pyo3(signature = (ready, shifts, sigmas))]
pub fn filter_isotope_candidates_native<'py>(
    py: Python<'py>,
    ready: &Bound<'py, PyList>,
    shifts: PyReadonlyArray1<'py, f64>,
    sigmas: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyList>> {
    let sh = shifts.as_slice()?;
    let sg = sigmas.as_slice()?;
    let n = ready.len();

    struct FilterIn {
        iso_nums: Vec<usize>,
        iso_diffs: Vec<f64>,
        theor: Vec<f64>,
        exp: Vec<f64>,
    }

    let mut inputs = Vec::with_capacity(n);
    for item in ready.iter() {
        let d = item.cast::<PyDict>()?;
        let iso_obj = d.get_item("isotopes")?.unwrap();
        let mut iso_nums = Vec::with_capacity(9);
        let mut iso_diffs = Vec::with_capacity(9);
        for iso_item in iso_obj.try_iter()? {
            let iso_d = iso_item?.cast_into::<PyDict>()?;
            let num: usize = iso_d.get_item("isotope_number")?.unwrap().extract()?;
            let diff: f64 = iso_d.get_item("mass_diff_ppm")?.unwrap().extract()?;
            iso_nums.push(num);
            iso_diffs.push(diff);
        }
        let pair_obj = d.get_item("intensity_array_for_cos_corr")?.unwrap();
        let mut pair_iter = pair_obj.try_iter()?;
        let theor: Vec<f64> = pair_iter.next().unwrap()?.extract()?;
        let exp: Vec<f64> = pair_iter.next().unwrap()?.extract()?;
        inputs.push(FilterIn {
            iso_nums,
            iso_diffs,
            theor,
            exp,
        });
    }

    let outcomes: Vec<Option<(usize, f64)>> = py.detach(|| {
        inputs
            .iter()
            .map(|inp| {
                let mut keep = 0usize;
                for (&num, &diff) in inp.iso_nums.iter().zip(inp.iso_diffs.iter()) {
                    if num < sh.len() && (diff - sh[num]).abs() <= 5.0 * sg[num] {
                        keep += 1;
                    } else {
                        break;
                    }
                }
                if keep == 0 {
                    return None;
                }
                let end = (keep + 1).min(inp.theor.len()).min(inp.exp.len());
                let (cos_f32, _) = checking_cos_correlation_for_carbon(
                    &inp.theor[..end],
                    &inp.exp[..end],
                    0.6f32,
                );
                if cos_f32 == 0.0 {
                    return None;
                }
                Some((keep, cos_f32 as f64))
            })
            .collect()
    });

    let out = PyList::empty(py);
    for outcome in outcomes {
        match outcome {
            Some((keep, cos_val)) => out.append((keep, cos_val))?,
            None => out.append(py.None())?,
        }
    }
    Ok(out)
}
