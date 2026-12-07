use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rayon::prelude::*;

use crate::run_in_pool;

// ---------------------------------------------------------------------------
// Exact port of cutils.pyx:cos_correlation_new & checking_cos_correlation_for_carbon
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn cos_correlation_new(theoretical: &[f64], experimental: &[f64]) -> (f32, f32) {
    let mut theor_total_sum_f64 = 0.0f64;
    for &v in theoretical {
        theor_total_sum_f64 += v;
    }
    let theor_total_sum = theor_total_sum_f64 as f32;

    let suit_len = theoretical.len().min(experimental.len());
    let mut top: f32 = 0.0;
    let mut sq_t: f64 = 0.0;
    let mut sq_e: f64 = 0.0;
    let mut th_sub_sum: f64 = 0.0;

    for i in 0..suit_len {
        let i1 = theoretical[i] as f32;
        let i2 = experimental[i] as f32;
        top += i1 * i2;
        sq_t += (i1 * i1) as f64;
        sq_e += (i2 * i2) as f64;
        th_sub_sum += theoretical[i];
    }

    if top == 0.0 {
        return (0.0, 0.0);
    }
    let bottom = (sq_t.sqrt() * sq_e.sqrt()) as f32;
    let averagine_explained = (th_sub_sum / (theor_total_sum as f64)) as f32;
    (top / bottom, averagine_explained)
}

#[inline]
pub(crate) fn checking_cos_correlation_for_carbon(
    theoretical: &[f64],
    experimental: &[f64],
    thresh: f32,
) -> (f32, usize) {
    let mut best_pos: usize = 1;
    let mut best_cor: f32 = 0.0;
    let mut pos = experimental.len();
    while pos != 1 && pos > 1 {
        let (avg_cor, avg_exp) = cos_correlation_new(theoretical, &experimental[..pos]);
        if avg_exp >= 0.5f32 && avg_cor >= thresh {
            if avg_cor > best_cor {
                best_cor = avg_cor;
                best_pos = pos;
            }
            break;
        }
        pos -= 1;
    }
    (best_cor, best_pos)
}

/// Sorted 2-pointer merge cosine correlation matching `cutils.pyx:cos_correlation`.
#[inline]
fn two_pointer_cos_corr(
    scans_a: &[i32],
    ints_a: &[f64],
    sqrt_a: f32,
    scans_b: &[i32],
    ints_b: &[f64],
    sqrt_b: f32,
) -> Option<f32> {
    let mut i = 0usize;
    let mut j = 0usize;
    let na = scans_a.len();
    let nb = scans_b.len();
    let mut top: f32 = 0.0;
    let mut overlap = false;
    while i < na && j < nb {
        let sa = scans_a[i];
        let sb = scans_b[j];
        if sa == sb {
            overlap = true;
            top = ((top as f64) + ints_a[i] * ints_b[j]) as f32;
            i += 1;
            j += 1;
        } else if sa < sb {
            i += 1;
        } else {
            j += 1;
        }
    }
    if !overlap {
        return None;
    }
    Some(top / (sqrt_a * sqrt_b))
}

#[derive(Clone, Copy)]
struct LocalIsoMatch {
    isotope_number: i32,
    isotope_hill_idx: i64,
    isotope_idx: i32,
    cos_cor: f32,
    mass_diff_ppm: f64,
}

struct GeneratedCandidate {
    mono_hill_idx: i64,
    mono_idx: i32,
    cos_cor_isotopes: f32,
    hill_mz_1: f32,
    isotopes: Vec<LocalIsoMatch>,
    n_isotopes: usize,
    n_scans: i32,
    charge: i32,
    im: f32,
    theor_arr: Vec<f64>,
    exp_arr: Vec<f64>,
}

/// Recursively enumerate exact `itertools.product(*candidates)` in lexicographic order.
fn visit_cartesian<F: FnMut(&[LocalIsoMatch])>(
    slots: &[Vec<LocalIsoMatch>],
    depth: usize,
    buf: &mut Vec<LocalIsoMatch>,
    cb: &mut F,
) {
    if depth == slots.len() {
        cb(buf);
        return;
    }
    for &item in &slots[depth] {
        buf.push(item);
        visit_cartesian(slots, depth + 1, buf, cb);
        buf.pop();
    }
}

#[pyfunction]
#[pyo3(signature = (
    hill_ids_unique,
    mz_median,
    lengths,
    apex_intensity,
    sqrt_of_i,
    scan_first,
    scan_last,
    csr_offsets,
    csr_scans,
    csr_intensity,
    mz_bin_min,
    mz_bin_offsets,
    mz_bin_hills,
    averagine_int,
    averagine_max_pos,
    isotopes_mass_accuracy,
    min_charge,
    max_charge,
    mz_step,
    paseftol,
    faims_val,
    ivf,
    md_correction_int,
    im_median=None,
    im_bin_min=0,
    im_bin_offsets=None,
    im_bin_hills=None,
    workers=1
))]
#[allow(clippy::too_many_arguments)]
pub fn get_initial_isotopes_native<'py>(
    py: Python<'py>,
    hill_ids_unique: PyReadonlyArray1<'py, i64>,
    mz_median: PyReadonlyArray1<'py, f32>,
    lengths: PyReadonlyArray1<'py, i32>,
    apex_intensity: PyReadonlyArray1<'py, f64>,
    sqrt_of_i: PyReadonlyArray1<'py, f64>,
    scan_first: PyReadonlyArray1<'py, i32>,
    scan_last: PyReadonlyArray1<'py, i32>,
    csr_offsets: PyReadonlyArray1<'py, i64>,
    csr_scans: PyReadonlyArray1<'py, i32>,
    csr_intensity: PyReadonlyArray1<'py, f64>,
    mz_bin_min: i32,
    mz_bin_offsets: PyReadonlyArray1<'py, i64>,
    mz_bin_hills: PyReadonlyArray1<'py, i32>,
    averagine_int: PyReadonlyArray2<'py, f64>,
    averagine_max_pos: PyReadonlyArray1<'py, i32>,
    isotopes_mass_accuracy: f64,
    min_charge: i32,
    max_charge: i32,
    mz_step: f64,
    paseftol: f64,
    faims_val: Option<f64>,
    ivf: f64,
    md_correction_int: i32,
    im_median: Option<PyReadonlyArray1<'py, f32>>,
    im_bin_min: i32,
    im_bin_offsets: Option<PyReadonlyArray1<'py, i64>>,
    im_bin_hills: Option<PyReadonlyArray1<'py, i32>>,
    workers: usize,
) -> PyResult<Bound<'py, PyList>> {
    let h_ids = hill_ids_unique.as_slice()?;
    let h_mz = mz_median.as_slice()?;
    let h_len = lengths.as_slice()?;
    let h_apex = apex_intensity.as_slice()?;
    let h_sqrt = sqrt_of_i.as_slice()?;
    let h_first = scan_first.as_slice()?;
    let h_last = scan_last.as_slice()?;
    let offsets = csr_offsets.as_slice()?;
    let scans = csr_scans.as_slice()?;
    let ints = csr_intensity.as_slice()?;
    let mz_boff = mz_bin_offsets.as_slice()?;
    let mz_bhills = mz_bin_hills.as_slice()?;
    let avg_int = averagine_int.as_slice()?;
    let avg_cols = averagine_int.shape()[1];
    let avg_rows = averagine_int.shape()[0];
    let avg_max = averagine_max_pos.as_slice()?;

    let im_med_s = match im_median.as_ref() {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let im_boff_s = match im_bin_offsets.as_ref() {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let im_bhills_s = match im_bin_hills.as_ref() {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };

    let h_count = h_ids.len();
    let iso_tol_f32 = isotopes_mass_accuracy as f32;
    let mz_step_f32 = mz_step as f32;
    let paseftol_f32 = paseftol as f32;
    let ivf_f32 = ivf as f32;
    let use_im = paseftol_f32 > 0.0 && im_med_s.is_some() && im_boff_s.is_some() && im_bhills_s.is_some();

    let generated: Vec<GeneratedCandidate> = py.detach(|| {
        run_in_pool(workers, || {
            // Sort hill indices by ascending mz_median (exact match to main.py:388)
            let mut sorted_idx: Vec<usize> = (0..h_count).collect();
            sorted_idx.par_sort_by(|&a, &b| h_mz[a].total_cmp(&h_mz[b]).then_with(|| a.cmp(&b)));

            // Precompute charge_ban_map divisors
            let max_c = max_charge.max(1) as usize;
            let mut charge_ban_map: Vec<Vec<usize>> = vec![Vec::new(); max_c + 1];
            for ch in 1..=max_c {
                for d in 1..=ch {
                    if ch % d == 0 {
                        charge_ban_map[ch].push(d);
                    }
                }
            }
            let n_mz_bins = mz_boff.len().saturating_sub(1);
            let n_im_bins = im_boff_s.map_or(0, |s| s.len().saturating_sub(1));

            // Dynamic work-stealing over chunks of sorted_idx; preserves exact sorted_idx order!
            let per_hill: Vec<Vec<GeneratedCandidate>> = sorted_idx
                .par_iter()
                .map(|&idx_1| {
                    let hill_idx_1 = h_ids[idx_1];
                    let hill_mz_1 = h_mz[idx_1];
                    let hill_scans_1_number = h_len[idx_1];
                    let first_1 = h_first[idx_1];
                    let last_1 = h_last[idx_1];
                    let s1 = offsets[idx_1] as usize;
                    let e1 = offsets[idx_1 + 1] as usize;
                    let scans_1 = &scans[s1..e1];
                    let ints_1 = &ints[s1..e1];
                    let sqrt_1 = h_sqrt[idx_1] as f32;
                    let apex_1 = h_apex[idx_1] as f32;

                    let (im_mz_1, im_slice) = if use_im {
                        let im_val = im_med_s.unwrap()[idx_1];
                        let im_bin = (im_val / paseftol_f32) as i32;
                        let rel = im_bin - im_bin_min;
                        let sl = if rel >= 0 && (rel as usize) < n_im_bins {
                            let bo = im_boff_s.unwrap();
                            let bh = im_bhills_s.unwrap();
                            &bh[bo[rel as usize] as usize..bo[rel as usize + 1] as usize]
                        } else {
                            &[][..]
                        };
                        (im_val, sl)
                    } else {
                        (0.0f32, &[][..])
                    };

                    let mz_tol = (iso_tol_f32 as f64) * 1e-6 * (hill_mz_1 as f64);
                    let mut banned_charges = vec![1usize; max_c + 1];
                    let mut local_ready: Vec<GeneratedCandidate> = Vec::new();
                    let mut slots: Vec<Vec<LocalIsoMatch>> = Vec::with_capacity(9);
                    let mut prod_buf: Vec<LocalIsoMatch> = Vec::with_capacity(9);

                    for charge in (min_charge..=max_charge).rev() {
                        slots.clear();
                        for isotope_number in 1..10i32 {
                            let m_to_check = ((hill_mz_1 as f64)
                                + (1.00335 * (isotope_number as f64) / (charge as f64)))
                                as f32;
                            let m_to_check_fast = (m_to_check / mz_step_f32) as i32;
                            let rel_bin = m_to_check_fast - mz_bin_min;
                            if rel_bin < 0 || (rel_bin as usize) >= n_mz_bins {
                                break;
                            }
                            let b_start = mz_boff[rel_bin as usize] as usize;
                            let b_end = mz_boff[rel_bin as usize + 1] as usize;
                            if b_start == b_end {
                                break;
                            }

                            let mut tmp_cands: Vec<LocalIsoMatch> = Vec::new();
                            for &idx_2_i32 in &mz_bhills[b_start..b_end] {
                                let idx_2 = idx_2_i32 as usize;
                                // Fast RT interval overlap check BEFORE m/z and IM lookup
                                if last_1 < h_first[idx_2] || h_last[idx_2] < first_1 {
                                    continue;
                                }
                                let hill_mz_2 = h_mz[idx_2];
                                let mass_diff_abs = hill_mz_2 - m_to_check;
                                if (mass_diff_abs.abs() as f64) > mz_tol {
                                    continue;
                                }
                                if use_im && im_slice.binary_search(&idx_2_i32).is_err() {
                                    continue;
                                }
                                let s2 = offsets[idx_2] as usize;
                                let e2 = offsets[idx_2 + 1] as usize;
                                let Some(cos_rt) = two_pointer_cos_corr(
                                    scans_1,
                                    ints_1,
                                    sqrt_1,
                                    &scans[s2..e2],
                                    &ints[s2..e2],
                                    h_sqrt[idx_2] as f32,
                                ) else {
                                    continue;
                                };
                                if cos_rt < 0.6f32 {
                                    continue;
                                }
                                let m_chk_f64 = m_to_check as f64;
                                let koeff = match md_correction_int {
                                    1 => (600.0 / m_chk_f64).sqrt(),
                                    2 => 1.0,
                                    3 => 600.0 / m_chk_f64,
                                    _ => (600.0 / m_chk_f64).sqrt(),
                                };
                                let mass_diff_ppm =
                                    (mass_diff_abs as f64) * 1e6 / m_chk_f64 * koeff;
                                tmp_cands.push(LocalIsoMatch {
                                    isotope_number,
                                    isotope_hill_idx: h_ids[idx_2],
                                    isotope_idx: idx_2_i32,
                                    cos_cor: cos_rt,
                                    mass_diff_ppm,
                                });
                            }

                            if tmp_cands.is_empty() {
                                break;
                            }
                            slots.push(tmp_cands);
                            if slots.len() < isotope_number as usize {
                                break;
                            }
                        }

                        if slots.len() < banned_charges[charge as usize] {
                            continue;
                        }

                        let neutral_mass = (hill_mz_1 as f64) * (charge as f64);
                        let avg_row = ((neutral_mass / 100.0).floor() as usize).min(avg_rows - 1);
                        let tmp_int = &avg_int[avg_row * avg_cols..(avg_row + 1) * avg_cols];
                        let max_pos = (avg_max[avg_row] as usize).max(4);
                        let apex_1_f64 = apex_1 as f64;
                        let mut all_theor = [0.0f64; 10];
                        let t0 = tmp_int[0];
                        for z in 0..10 {
                            all_theor[z] = apex_1_f64 * tmp_int[z] / t0;
                        }

                        prod_buf.clear();
                        visit_cartesian(&slots, 0, &mut prod_buf, &mut |combo| {
                            let mut all_exp = [0.0f64; 10];
                            all_exp[0] = apex_1_f64;
                            let mut exp_len = 1usize;
                            let mut local_min = 0.0f32;
                            let mut local_min_pos = 0usize;

                            for (k, iso) in combo.iter().enumerate() {
                                let i_local = k + 1;
                                let apex_2 = h_apex[iso.isotope_idx as usize] as f32;
                                if i_local > max_pos {
                                    if i_local == max_pos + 1 || apex_2 < local_min {
                                        local_min = apex_2;
                                        local_min_pos = i_local;
                                    }
                                    if apex_2 >= ivf_f32 * local_min {
                                        exp_len = (local_min_pos + 1).min(exp_len);
                                        break;
                                    }
                                }
                                all_exp[exp_len] = apex_2 as f64;
                                exp_len += 1;
                            }

                            let (mut cos_corr, mut n_passed) = checking_cos_correlation_for_carbon(
                                &all_theor[..10],
                                &all_exp[..exp_len],
                                0.6f32,
                            );
                            if neutral_mass >= 1500.0 && exp_len >= 2 {
                                let (cos2, n2) = checking_cos_correlation_for_carbon(
                                    &all_theor[1..10],
                                    &all_exp[..exp_len - 1],
                                    0.6f32,
                                );
                                if cos2 >= cos_corr {
                                    cos_corr = cos2;
                                    n_passed = n2;
                                }
                            }

                            if cos_corr != 0.0 {
                                let keep_iso = n_passed.min(combo.len());
                                let keep_arr = (n_passed + 1).min(exp_len);
                                local_ready.push(GeneratedCandidate {
                                    mono_hill_idx: hill_idx_1,
                                    mono_idx: idx_1 as i32,
                                    cos_cor_isotopes: cos_corr,
                                    hill_mz_1,
                                    isotopes: combo[..keep_iso].to_vec(),
                                    n_isotopes: n_passed,
                                    n_scans: hill_scans_1_number,
                                    charge,
                                    im: if use_im { im_mz_1 } else { 0.0f32 },
                                    theor_arr: all_theor[..(n_passed + 1).min(10)].to_vec(),
                                    exp_arr: all_exp[..keep_arr].to_vec(),
                                });
                                for &ch_v in &charge_ban_map[charge as usize] {
                                    if n_passed > banned_charges[ch_v] {
                                        banned_charges[ch_v] = n_passed;
                                    }
                                }
                            }
                        });
                    }

                    local_ready
                })
                .collect();

            let total: usize = per_hill.iter().map(|v| v.len()).sum();
            let mut flat = Vec::with_capacity(total);
            for mut v in per_hill {
                flat.append(&mut v);
            }
            flat
        })
    })?;

    // Materialize exact Python candidate dicts with interned keys
    let out = PyList::empty(py);
    let faims_py = match faims_val {
        Some(v) => v.into_pyobject(py)?.into_any(),
        None => py.None().into_bound(py),
    };

    for cand in generated {
        let iso_items: Vec<Bound<'py, PyDict>> = cand
            .isotopes
            .into_iter()
            .map(|iso| -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                d.set_item("isotope_number", iso.isotope_number)?;
                d.set_item("isotope_hill_idx", iso.isotope_hill_idx)?;
                d.set_item("isotope_idx", iso.isotope_idx)?;
                d.set_item("cos_cor", iso.cos_cor as f64)?;
                d.set_item("mass_diff_ppm", iso.mass_diff_ppm)?;
                Ok(d)
            })
            .collect::<PyResult<_>>()?;
        let iso_tuple = PyTuple::new(py, iso_items)?;

        let d = PyDict::new(py);
        d.set_item("monoisotope hill idx", cand.mono_hill_idx)?;
        d.set_item("monoisotope idx", cand.mono_idx)?;
        d.set_item("cos_cor_isotopes", cand.cos_cor_isotopes as f64)?;
        d.set_item("hill_mz_1", cand.hill_mz_1 as f64)?;
        d.set_item("isotopes", iso_tuple)?;
        d.set_item("nIsotopes", cand.n_isotopes)?;
        d.set_item("nScans", cand.n_scans)?;
        d.set_item("charge", cand.charge)?;
        d.set_item("FAIMS", &faims_py)?;
        d.set_item("im", cand.im as f64)?;
        let theor_list = PyList::new(py, &cand.theor_arr)?;
        let exp_list = PyList::new(py, &cand.exp_arr)?;
        let pair = PyList::new(py, [theor_list, exp_list])?;
        d.set_item("intensity_array_for_cos_corr", pair)?;
        out.append(d)?;
    }

    Ok(out)
}
