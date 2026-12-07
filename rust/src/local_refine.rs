#[derive(Clone)]
pub(crate) struct EditRec {
    pub(crate) action: &'static str,
    pub(crate) before: Vec<(usize, usize)>,
    pub(crate) after: Vec<(usize, usize)>,
    pub(crate) obj_before: f64,
    pub(crate) obj_after: f64,
    pub(crate) accepted: bool,
    pub(crate) reason: &'static str,
}

#[derive(Clone)]
pub(crate) struct ComponentRec {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) apex: usize,
    pub(crate) allocated: Vec<f64>, // channels * (end - start)
    pub(crate) source: &'static str,
    pub(crate) alloc_group: String,
    pub(crate) alloc_index: usize,
    pub(crate) deconv_status: &'static str,
    pub(crate) conserved: bool,
}


// ---------------------------------------------------------------------------
// Small NNLS fits and condition/rank checks
// ---------------------------------------------------------------------------

struct DeconvOut {
    status: &'static str,
    coeffs: [f64; 2],
    modeled: Vec<f64>,
}

fn deconv_1d(col0: &[f64], y: &[f64], cond_max: f64, cons_tol: f64) -> DeconvOut {
    let n = col0.len();
    let mut g00 = 0.0f64;
    let mut b0 = 0.0f64;
    for i in 0..n {
        g00 += col0[i] * col0[i];
        b0 += col0[i] * y[i];
    }
    if g00 <= 0.0 || !g00.is_finite() || 1.0 > cond_max {
        return DeconvOut {
            status: "unidentifiable",
            coeffs: [0.0, 0.0],
            modeled: vec![0.0; n],
        };
    }
    let c0 = (b0 / g00).max(0.0);
    let mut modeled = Vec::with_capacity(n);
    let mut sum_m = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut all_ge = true;
    for i in 0..n {
        let m = col0[i] * c0;
        if m < -cons_tol {
            all_ge = false;
        }
        sum_m += m;
        sum_y += y[i];
        modeled.push(m);
    }
    let conserved = all_ge && sum_m <= sum_y * (1.0 + cons_tol);
    DeconvOut {
        status: if conserved {
            "accepted"
        } else {
            "intensity_conservation_failed"
        },
        coeffs: [c0, 0.0],
        modeled,
    }
}

fn deconv_2d(col0: &[f64], col1: &[f64], y: &[f64], cond_max: f64, cons_tol: f64) -> DeconvOut {
    let n = col0.len();
    let unidentifiable = || DeconvOut {
        status: "unidentifiable",
        coeffs: [0.0, 0.0],
        modeled: vec![0.0; n],
    };
    let mut norm0_sq = 0.0f64;
    let mut col_dot = 0.0f64;
    let mut signal_dot = 0.0f64;
    for i in 0..n {
        norm0_sq += col0[i] * col0[i];
        col_dot += col0[i] * col1[i];
        signal_dot += col0[i] * y[i];
    }
    let norm0 = norm0_sq.sqrt();
    if n < 2 || norm0 == 0.0 || !norm0.is_finite() {
        return unidentifiable();
    }

    // Apply a Householder reflector to QR-factor the two nonnegative basis
    // columns. This preserves the part of col1 orthogonal to col0 even when
    // the columns are nearly parallel.
    let r00 = -norm0;
    let r01 = -col_dot / norm0;
    let z0 = -signal_dot / norm0;
    let reflector_head = col0[0] + norm0;
    let col_shift = (col1[0] - r01) / reflector_head;
    let signal_shift = (y[0] - z0) / reflector_head;
    let mut norm_tail_sq = 0.0f64;
    let mut tail_dot = 0.0f64;
    for i in 1..n {
        let col_tail = (-col_shift).mul_add(col0[i], col1[i]);
        let signal_tail = (-signal_shift).mul_add(col0[i], y[i]);
        norm_tail_sq += col_tail * col_tail;
        tail_dot += col_tail * signal_tail;
    }
    let r11 = norm_tail_sq.sqrt();
    let s1 = 0.5 * ((r00 + r11).hypot(r01) + (r00 - r11).hypot(r01));
    let s2 = (r00 / s1 * r11).abs();
    let cond = if s2 > 0.0 { s1 / s2 } else { f64::INFINITY };
    let rank_tol = s1 * (n.max(2) as f64) * f64::EPSILON;
    if s2 <= rank_tol || !cond.is_finite() || cond > cond_max {
        return unidentifiable();
    }

    let z1 = tail_dot / r11;
    let u1 = z1 / r11;
    let u0 = (z0 - r01 * u1) / r00;
    let (c0, c1) = if u0 >= 0.0 && u1 >= 0.0 {
        (u0, u1)
    } else {
        // On either axis the squared projection gives the reduction in error.
        let norm1 = r01.hypot(r11);
        let gain0 = (-z0).max(0.0);
        let gain1 = ((r01 / norm1) * z0 + (r11 / norm1) * z1).max(0.0);
        if gain0 >= gain1 {
            (gain0 / norm0, 0.0)
        } else {
            (0.0, gain1 / norm1)
        }
    };

    let mut modeled = Vec::with_capacity(n);
    let mut sum_m = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut all_ge = true;
    for i in 0..n {
        let m = col0[i] * c0 + col1[i] * c1;
        if m < -cons_tol {
            all_ge = false;
        }
        sum_m += m;
        sum_y += y[i];
        modeled.push(m);
    }
    let conserved = all_ge && sum_m <= sum_y * (1.0 + cons_tol);
    DeconvOut {
        status: if conserved {
            "accepted"
        } else {
            "intensity_conservation_failed"
        },
        coeffs: [c0, c1],
        modeled,
    }
}

#[cfg(test)]
mod tests {
    use super::deconv_2d;

    #[test]
    fn fits_nearly_parallel_identifiable_columns() {
        let delta = 5e-8;
        let col0 = [1.0; 3];
        let col1 = [1.0, 1.0 + delta, 1.0 - delta];
        let observed = col1.map(|value| 0.2 + 0.8 * value);

        let fit = deconv_2d(&col0, &col1, &observed, 1e8, 1e-8);
        assert_eq!(fit.status, "accepted");
        assert!((fit.coeffs[0] - 0.2).abs() < 1e-7);
        assert!((fit.coeffs[1] - 0.8).abs() < 1e-7);
        for (&modeled, &actual) in fit.modeled.iter().zip(observed.iter()) {
            assert!((modeled - actual).abs() < 1e-12);
        }
        assert_eq!(
            deconv_2d(&col0, &col1, &observed, 1e7, 1e-8).status,
            "unidentifiable"
        );
    }
}

// ---------------------------------------------------------------------------
// Exact port of local_refinement.py + cutils.pyx:local_segment_objective_values
// ---------------------------------------------------------------------------

fn contiguous_segments(present: &[bool]) -> Vec<(usize, usize)> {
    let mut res = Vec::new();
    let mut i = 0usize;
    let n = present.len();
    while i < n {
        if !present[i] {
            i += 1;
            continue;
        }
        let s = i;
        while i < n && present[i] {
            i += 1;
        }
        res.push((s, i));
    }
    res
}

fn segment_objective(
    matrix: &[f64],
    n_ch: usize,
    n_sc: usize,
    segments: &[(usize, usize)],
    theoretical: &[f64],
) -> f64 {
    if segments.is_empty() {
        return 0.0;
    }
    let exp_norm: f64 = theoretical.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let mut total_intensity = 0.0f64;
    let mut objective = 0.0f64;

    for &(start, end) in segments {
        if end < start || end > n_sc {
            continue;
        }
        let mut int_norm = 0.0f64;
        let mut dot_val = 0.0f64;
        let mut supported = 0i32;
        for ch in 0..n_ch {
            let row = &matrix[ch * n_sc..];
            let mut val = 0.0f64;
            for sc in start..end {
                val += row[sc];
            }
            total_intensity += val;
            if val > 0.0 {
                supported += 1;
            }
            int_norm += val * val;
            dot_val += val * theoretical[ch];
        }
        let cosine = if int_norm > 0.0 && exp_norm > 0.0 {
            dot_val / (int_norm.sqrt() * exp_norm)
        } else {
            0.0
        };
        let mut internal_zeros = 0i32;
        for sc in start..end {
            let mut env = 0.0f64;
            for ch in 0..n_ch {
                env += matrix[ch * n_sc + sc];
            }
            if env == 0.0 {
                internal_zeros += 1;
            }
        }
        let mut apex_count = 0i32;
        if end > start + 2 {
            for sc in start + 1..end - 1 {
                let mut prev = 0.0f64;
                let mut cur = 0.0f64;
                let mut nxt = 0.0f64;
                for ch in 0..n_ch {
                    let row = &matrix[ch * n_sc..];
                    prev += row[sc - 1];
                    cur += row[sc];
                    nxt += row[sc + 1];
                }
                if cur > prev && cur >= nxt {
                    apex_count += 1;
                }
            }
        }
        objective += 2.0 * cosine + 0.1 * (supported as f64) - 0.2 * (internal_zeros as f64);
        if apex_count > 1 {
            objective -= 4.0 * ((apex_count - 1) as f64);
        }
    }
    objective += total_intensity.ln_1p();
    if segments.len() > 1 {
        objective -= 5.0 * ((segments.len() - 1) as f64);
    }
    objective
}

fn append_edit(
    edits: &mut Vec<EditRec>,
    action: &'static str,
    before: Vec<(usize, usize)>,
    after: Vec<(usize, usize)>,
    matrix: &[f64],
    n_ch: usize,
    n_sc: usize,
    theoretical: &[f64],
    reason: &'static str,
    evidence_gain: f64,
) -> Vec<(usize, usize)> {
    let b_val = segment_objective(matrix, n_ch, n_sc, &before, theoretical);
    let a_val = segment_objective(matrix, n_ch, n_sc, &after, theoretical) + evidence_gain;
    let accepted = a_val + 1e-12 >= b_val;
    let result = if accepted { after } else { before.clone() };
    edits.push(EditRec {
        action,
        before,
        after: result.clone(),
        obj_before: b_val,
        obj_after: if accepted { a_val } else { b_val },
        accepted,
        reason,
    });
    result
}

pub(crate) fn repair_local_trace_segments(
    matrix: &[f64],
    n_ch: usize,
    n_sc: usize,
    theoretical: &[f64],
) -> (Vec<(usize, usize)>, Vec<EditRec>) {
    const MAX_GAP: usize = 2;
    const MAX_EDITS: usize = 32;
    const SPLIT_VALLEY_RATIO: f64 = 0.25;
    const MIN_SPLIT_PTS: usize = 3;

    let mut combined = vec![0.0f64; n_sc];
    let mut mono_pos = vec![false; n_sc];
    let mut comb_pos = vec![false; n_sc];
    for sc in 0..n_sc {
        let mut s = 0.0f64;
        for ch in 0..n_ch {
            s += matrix[ch * n_sc + sc];
        }
        combined[sc] = s;
        mono_pos[sc] = matrix[sc] > 0.0;
        comb_pos[sc] = s > 0.0;
    }

    let mono_segments = contiguous_segments(&mono_pos);
    let combined_segments = contiguous_segments(&comb_pos);
    let mut segments = mono_segments.clone();
    let mut edits: Vec<EditRec> = Vec::new();

    if mono_segments.is_empty() {
        for &seg in combined_segments.iter().take(MAX_EDITS) {
            let before = segments.clone();
            let mut after = segments.clone();
            after.push(seg);
            after.sort_unstable();
            after.dedup();
            segments = append_edit(
                &mut edits,
                "new_trace",
                before,
                after,
                matrix,
                n_ch,
                n_sc,
                theoretical,
                "coherent exact-isotope raw points without a mono fragment",
                0.0,
            );
        }
    } else {
        for &cseg in &combined_segments {
            if edits.len() >= MAX_EDITS {
                break;
            }
            let overlapping: Vec<(usize, usize)> = segments
                .iter()
                .copied()
                .filter(|&(s, e)| s.max(cseg.0) < e.min(cseg.1))
                .collect();
            if overlapping.is_empty() {
                let before = segments.clone();
                let mut after = segments.clone();
                after.push(cseg);
                after.sort_unstable();
                after.dedup();
                segments = append_edit(
                    &mut edits,
                    "new_trace",
                    before,
                    after,
                    matrix,
                    n_ch,
                    n_sc,
                    theoretical,
                    "additional coherent exact-isotope raw component",
                    0.0,
                );
                continue;
            }
            for seg in overlapping {
                let expanded = (seg.0.min(cseg.0), seg.1.max(cseg.1));
                if expanded == seg {
                    continue;
                }
                let before = segments.clone();
                let mut after: Vec<(usize, usize)> = segments
                    .iter()
                    .map(|&item| if item == seg { expanded } else { item })
                    .collect();
                after.sort_unstable();
                after.dedup();
                segments = append_edit(
                    &mut edits,
                    "extend",
                    before,
                    after,
                    matrix,
                    n_ch,
                    n_sc,
                    theoretical,
                    "adjacent exact-isotope support extends a mono boundary",
                    0.0,
                );
            }
        }
    }

    // Merge / relink
    let mut changed = true;
    while changed && edits.len() < MAX_EDITS {
        changed = false;
        segments.sort_unstable();
        for i in 0..segments.len().saturating_sub(1) {
            let left = segments[i];
            let right = segments[i + 1];
            if right.0 < left.1 {
                continue;
            }
            let gap = right.0 - left.1;
            if gap > MAX_GAP {
                continue;
            }
            let mut shared_ch = 0usize;
            for ch in 0..n_ch {
                let row = &matrix[ch * n_sc..];
                let ls: f64 = row[left.0..left.1].iter().sum();
                let rs: f64 = row[right.0..right.1].iter().sum();
                if ls > 0.0 && rs > 0.0 {
                    shared_ch += 1;
                }
            }
            if shared_ch < 2 {
                continue;
            }
            let left_edge = combined[left.1 - 1];
            let right_edge = combined[right.0];
            let min_e = left_edge.min(right_edge);
            if min_e <= 0.0 || left_edge.max(right_edge) / min_e > 10.0 {
                continue;
            }
            let merged = (left.0, right.1);
            let before = segments.clone();
            let mut after = Vec::with_capacity(segments.len() - 1);
            after.extend_from_slice(&segments[..i]);
            after.push(merged);
            after.extend_from_slice(&segments[i + 2..]);
            let action = if gap <= 1 { "merge" } else { "relink" };
            let gain = if gap <= 1 { 4.0 } else { 3.5 };
            let updated = append_edit(
                &mut edits,
                action,
                before,
                after,
                matrix,
                n_ch,
                n_sc,
                theoretical,
                "short gap with mass-fixed multi-isotope and intensity continuity",
                gain,
            );
            if updated != segments {
                segments = updated;
                changed = true;
                break;
            }
        }
    }

    // Split bimodal
    let mut snapshot = segments.clone();
    snapshot.sort_unstable();
    for seg in snapshot {
        if edits.len() >= MAX_EDITS {
            break;
        }
        let (start, end) = seg;
        let local = &combined[start..end];
        if local.len() < 2 * MIN_SPLIT_PTS + 1 {
            continue;
        }
        let mut apexes = Vec::new();
        for p in 1..local.len() - 1 {
            if local[p] > local[p - 1] && local[p] >= local[p + 1] {
                apexes.push(p);
            }
        }
        let mut accepted_boundary = None;
        for w in apexes.windows(2) {
            let (left, right) = (w[0], w[1]);
            if right - left < MIN_SPLIT_PTS {
                continue;
            }
            let mut valley = left;
            let mut v_min = local[left];
            for p in left + 1..=right {
                if local[p] < v_min {
                    v_min = local[p];
                    valley = p;
                }
            }
            if local[valley] > SPLIT_VALLEY_RATIO * local[left].min(local[right]) {
                continue;
            }
            let boundary = start + valley + 1;
            let left_nz = combined[start..boundary].iter().filter(|&&v| v != 0.0).count();
            let right_nz = combined[boundary..end].iter().filter(|&&v| v != 0.0).count();
            if left_nz >= MIN_SPLIT_PTS && right_nz >= MIN_SPLIT_PTS {
                accepted_boundary = Some(boundary);
                break;
            }
        }
        let Some(boundary) = accepted_boundary else {
            continue;
        };
        let before = segments.clone();
        let mut after = Vec::with_capacity(segments.len() + 1);
        for &item in &segments {
            if item == seg {
                after.push((start, boundary));
                after.push((boundary, end));
            } else {
                after.push(item);
            }
        }
        after.sort_unstable();
        segments = append_edit(
            &mut edits,
            "split",
            before,
            after,
            matrix,
            n_ch,
            n_sc,
            theoretical,
            "two joint-isotope apexes separated by a deep valley",
            4.0,
        );
    }

    segments.sort_unstable();
    segments.dedup();
    (segments, edits)
}

fn gaussian_basis(length: usize, center: f64, sigma: f64) -> Vec<f64> {
    let mut vals = Vec::with_capacity(length);
    let mut total = 0.0f64;
    for i in 0..length {
        let d = (i as f64 - center) / sigma;
        let v = (-0.5 * d * d).exp();
        vals.push(v);
        total += v;
    }
    if total > 0.0 {
        for v in &mut vals {
            *v /= total;
        }
    }
    vals
}

fn compute_bic(observed: &[f64], modeled: &[f64], param_count: f64) -> f64 {
    let n = observed.len().max(1);
    let mut sq_err = 0.0f64;
    let mut max_obs = 0.0f64;
    for i in 0..observed.len() {
        let r = observed[i] - modeled[i];
        sq_err += r * r;
        if observed[i] > max_obs {
            max_obs = observed[i];
        }
    }
    let mse = sq_err / (n as f64);
    let scale = (max_obs * max_obs).max(1.0);
    (n as f64) * (mse / scale + 1e-12).ln() + param_count * (n as f64).ln()
}

pub(crate) fn joint_components_for_segment(
    matrix: &[f64],
    n_ch: usize,
    n_sc: usize,
    start: usize,
    end: usize,
) -> Vec<ComponentRec> {
    const BIC_IMPROVEMENT_MIN: f64 = 6.0;
    const CONDITION_MAX: f64 = 1e4;
    const MIN_COMP_FRAC: f64 = 0.05;

    let length = end - start;
    let mut local_mat = vec![0.0f64; n_ch * length];
    let mut envelope = vec![0.0f64; length];
    for ch in 0..n_ch {
        let src = &matrix[ch * n_sc + start..ch * n_sc + end];
        let dst = &mut local_mat[ch * length..(ch + 1) * length];
        dst.copy_from_slice(src);
        for i in 0..length {
            envelope[i] += src[i];
        }
    }
    let mut apex = 0usize;
    let mut max_env = f64::NEG_INFINITY;
    let mut nz_count = 0usize;
    let mut total = 0.0f64;
    for (i, &v) in envelope.iter().enumerate() {
        if v > max_env {
            max_env = v;
            apex = i;
        }
        if v != 0.0 {
            nz_count += 1;
        }
        total += v;
    }

    let make_single = |status: &'static str, conserved: bool, mat: Vec<f64>| {
        vec![ComponentRec {
            start,
            end,
            apex: start + apex,
            allocated: mat,
            source: "single_component",
            alloc_group: format!("{start}:{end}:single"),
            alloc_index: 0,
            deconv_status: status,
            conserved,
        }]
    };

    if length < 7 || nz_count < 5 {
        return make_single("not_attempted", true, local_mat);
    }

    let mut w_var = 0.0f64;
    for (i, &v) in envelope.iter().enumerate() {
        let d = (i as f64) - (apex as f64);
        w_var += v * d * d;
    }
    w_var /= total.max(1e-12);
    let sigma_single = w_var.sqrt().max(1.0).min((length as f64) / 2.0);
    let single_basis = gaussian_basis(length, apex as f64, sigma_single);
    let single = deconv_1d(&single_basis, &envelope, CONDITION_MAX, 0.05);
    let single_bic = compute_bic(&envelope, &single.modeled, 3.0);

    // _local_apexes: convolve with [0.25, 0.5, 0.25] mode='same'
    let mut smoothed = vec![0.0f64; length];
    for i in 0..length {
        let l = if i > 0 { envelope[i - 1] } else { 0.0 };
        let r = if i + 1 < length { envelope[i + 1] } else { 0.0 };
        smoothed[i] = 0.25 * l + 0.5 * envelope[i] + 0.25 * r;
    }
    let mut apexes = Vec::new();
    for p in 1..length - 1 {
        if smoothed[p] > smoothed[p - 1] && smoothed[p] >= smoothed[p + 1] {
            apexes.push(p);
        }
    }
    apexes.sort_by(|&a, &b| (-envelope[a]).total_cmp(&(-envelope[b])).then_with(|| a.cmp(&b)));

    let mut best_pair: Option<(usize, usize)> = None;
    for &first in &apexes {
        for &second in &apexes {
            if second <= first || second - first < 3 {
                continue;
            }
            let replace = match best_pair {
                None => true,
                Some((p0, p1)) => {
                    let s_new = -(envelope[first] + envelope[second]);
                    let s_old = -(envelope[p0] + envelope[p1]);
                    s_new < s_old || (s_new == s_old && (first, second) < (p0, p1))
                }
            };
            if replace {
                best_pair = Some((first, second));
            }
        }
    }
    let Some((p0, p1)) = best_pair else {
        return make_single("not_identifiable", true, local_mat);
    };

    let dist = (p1 - p0) as f64;
    let sigma = (dist / 3.0).min(sigma_single).max(1.0);
    let b0 = gaussian_basis(length, p0 as f64, sigma);
    let b1 = gaussian_basis(length, p1 as f64, sigma);
    let deconv = deconv_2d(&b0, &b1, &envelope, CONDITION_MAX, 0.05);
    let two_bic = compute_bic(&envelope, &deconv.modeled, 6.0);
    let c_tot = deconv.coeffs[0] + deconv.coeffs[1];
    let suff_large = c_tot > 0.0
        && deconv.coeffs[0] >= MIN_COMP_FRAC * c_tot
        && deconv.coeffs[1] >= MIN_COMP_FRAC * c_tot;

    if deconv.status != "accepted" || !suff_large || single_bic - two_bic < BIC_IMPROVEMENT_MIN {
        return make_single(deconv.status, true, local_mat);
    }

    let mut frac0 = vec![0.0f64; length];
    let mut frac1 = vec![0.0f64; length];
    for pos in 0..length {
        let m0 = b0[pos] * deconv.coeffs[0];
        let m1 = b1[pos] * deconv.coeffs[1];
        let mt = m0 + m1;
        if mt > 0.0 {
            frac0[pos] = m0 / mt;
            frac1[pos] = m1 / mt;
        } else {
            let d0 = (pos as isize - p0 as isize).abs();
            let d1 = (pos as isize - p1 as isize).abs();
            if d0 <= d1 {
                frac0[pos] = 1.0;
            } else {
                frac1[pos] = 1.0;
            }
        }
    }

    let mut alloc0 = vec![0.0f64; n_ch * length];
    let mut alloc1 = vec![0.0f64; n_ch * length];
    for ch in 0..n_ch {
        for pos in 0..length {
            let idx = ch * length + pos;
            let orig = local_mat[idx];
            let a0 = orig * frac0[pos];
            let a1 = orig * frac1[pos];
            if ((a0 + a1) - orig).abs() > 1e-12 + 1e-12 * orig.abs() {
                return make_single("intensity_conservation_failed", false, local_mat);
            }
            alloc0[idx] = a0;
            alloc1[idx] = a1;
        }
    }

    let group = format!("{start}:{end}:{p0},{p1}");
    let mut out = Vec::with_capacity(2);
    for (idx, alloc) in [(0usize, alloc0), (1usize, alloc1)] {
        let mut ap = 0usize;
        let mut best_e = f64::NEG_INFINITY;
        for pos in 0..length {
            let mut env = 0.0f64;
            for ch in 0..n_ch {
                env += alloc[ch * length + pos];
            }
            if env > best_e {
                best_e = env;
                ap = pos;
            }
        }
        out.push(ComponentRec {
            start,
            end,
            apex: start + ap,
            allocated: alloc,
            source: "identifiable_nnls",
            alloc_group: group.clone(),
            alloc_index: idx,
            deconv_status: "accepted",
            conserved: true,
        });
    }
    out
}

// ---------------------------------------------------------------------------
