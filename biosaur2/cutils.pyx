cimport cython
import numpy as np
cimport numpy as np
from libc.limits cimport INT_MAX, INT_MIN
from libc.math cimport NAN, fabs, isfinite, log1p, sqrt
import itertools
import math
from collections import defaultdict
from copy import copy

np.import_array()


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(False)
def extract_trace_values(
    np.ndarray[np.int64_t, ndim=1] offsets,
    np.ndarray[np.float64_t, ndim=1] mz,
    np.ndarray[np.float64_t, ndim=1] intensity,
    np.ndarray[np.int64_t, ndim=1] local_indices,
    double target_mz,
    double ppm,
):
    """Extract one centroid XIC without allocating a Python slice per scan."""

    cdef Py_ssize_t output_index, local_index, start, end, left, right, middle
    cdef Py_ssize_t point_index, count = local_indices.shape[0]
    cdef double tolerance = target_mz * ppm * 1e-6
    cdef double lower = target_mz - tolerance
    cdef double upper = target_mz + tolerance
    cdef double total, weighted_mz, value
    cdef np.ndarray[np.float64_t, ndim=1] values = np.zeros(count, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] observed = np.empty(count, dtype=np.float64)
    cdef const long long[::1] offsets_view = offsets
    cdef const double[::1] mz_view = mz
    cdef const double[::1] intensity_view = intensity
    cdef const long long[::1] local_indices_view = local_indices
    cdef double[::1] values_view = values
    cdef double[::1] observed_view = observed

    with nogil:
        for output_index in range(count):
            local_index = local_indices_view[output_index]
            start = offsets_view[local_index]
            end = offsets_view[local_index + 1]
            left = start
            right = end
            while left < right:
                middle = left + (right - left) // 2
                if mz_view[middle] < lower:
                    left = middle + 1
                else:
                    right = middle
            point_index = left
            left = point_index
            right = end
            while left < right:
                middle = left + (right - left) // 2
                if mz_view[middle] <= upper:
                    left = middle + 1
                else:
                    right = middle
            end = left
            total = 0.0
            weighted_mz = 0.0
            while point_index < end:
                value = intensity_view[point_index]
                if value > 0.0:
                    total += value
                    weighted_mz += mz_view[point_index] * value
                point_index += 1
            values_view[output_index] = total
            observed_view[output_index] = weighted_mz / total if total > 0.0 else NAN
    return values, observed


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(False)
def extract_traces_values(
    np.ndarray[np.int64_t, ndim=1] offsets,
    np.ndarray[np.float64_t, ndim=1] mz,
    np.ndarray[np.float64_t, ndim=1] intensity,
    np.ndarray[np.int64_t, ndim=1] local_indices,
    np.ndarray[np.float64_t, ndim=1] target_mzs,
    double ppm,
):
    """Extract several XICs sharing one selected MS1 scan grid."""

    cdef Py_ssize_t output_index, target_index, local_index, start, end, scan_end, left, right, middle
    cdef Py_ssize_t point_index, scan_count = local_indices.shape[0]
    cdef Py_ssize_t target_count = target_mzs.shape[0]
    cdef double target_mz, tolerance, lower, upper, total, weighted_mz, value
    cdef np.ndarray[np.float64_t, ndim=2] values = np.zeros(
        (target_count, scan_count), dtype=np.float64
    )
    cdef np.ndarray[np.float64_t, ndim=2] observed = np.empty(
        (target_count, scan_count), dtype=np.float64
    )
    cdef const long long[::1] offsets_view = offsets
    cdef const double[::1] mz_view = mz
    cdef const double[::1] intensity_view = intensity
    cdef const long long[::1] local_indices_view = local_indices
    cdef const double[::1] target_mzs_view = target_mzs
    cdef double[:, ::1] values_view = values
    cdef double[:, ::1] observed_view = observed

    with nogil:
        for output_index in range(scan_count):
            local_index = local_indices_view[output_index]
            start = offsets_view[local_index]
            scan_end = offsets_view[local_index + 1]
            for target_index in range(target_count):
                target_mz = target_mzs_view[target_index]
                tolerance = target_mz * ppm * 1e-6
                lower = target_mz - tolerance
                upper = target_mz + tolerance
                left = start
                right = scan_end
                while left < right:
                    middle = left + (right - left) // 2
                    if mz_view[middle] < lower:
                        left = middle + 1
                    else:
                        right = middle
                point_index = left
                left = point_index
                right = scan_end
                while left < right:
                    middle = left + (right - left) // 2
                    if mz_view[middle] <= upper:
                        left = middle + 1
                    else:
                        right = middle
                end = left
                total = 0.0
                weighted_mz = 0.0
                while point_index < end:
                    value = intensity_view[point_index]
                    if value > 0.0:
                        total += value
                        weighted_mz += mz_view[point_index] * value
                    point_index += 1
                values_view[target_index, output_index] = total
                observed_view[target_index, output_index] = (
                    weighted_mz / total if total > 0.0 else NAN
                )
    return values, observed


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(False)
def generic_local_component_metrics(
    np.ndarray[np.float64_t, ndim=2] allocated,
    np.ndarray[np.float64_t, ndim=1] rt_sec,
    np.ndarray[np.float64_t, ndim=1] theoretical,
    int isotope_error,
    int event_local,
    int min_mono_points,
    int min_channel_points,
    int min_supported_channels,
    double min_cosine,
    double width_limit_sec,
):
    """Return the hot generic-local component gates without Python/NumPy loops.

    The caller owns all policy and result-object construction.  Integer status
    codes intentionally keep this kernel free of Python objects while its
    numeric loops run without the GIL:
    0 accepted, 1 mono, 2 channels, 3 width, 4 cosine, 5 apex spread.
    """

    cdef Py_ssize_t channel_count = allocated.shape[0]
    cdef Py_ssize_t scan_count = allocated.shape[1]
    cdef Py_ssize_t channel, scan, apex_scan, envelope_apex = 0
    cdef int mono_points = 0
    cdef int point_count = 0
    cdef int supported_channels = 0
    cdef int status = 0
    cdef double value, previous, envelope, event_envelope = 0.0
    cdef double max_envelope = -1.0
    cdef double integral, dot_value = 0.0, integrated_norm = 0.0
    cdef double theoretical_norm = 0.0, cosine = 0.0
    cdef double width = 0.0, apex_min = 0.0, apex_max = 0.0
    cdef double apex_spread = 0.0, event_apex_ratio = 0.0
    cdef double allowed_apex_spread = 0.0
    cdef bint boundary_truncated = False
    cdef bint have_apex = False
    cdef bint cosine_defined = False
    cdef np.ndarray[np.float64_t, ndim=1] integrated = np.empty(
        channel_count, dtype=np.float64
    )
    cdef const double[:, ::1] allocated_view = allocated
    cdef const double[::1] rt_view = rt_sec
    cdef const double[::1] theoretical_view = theoretical
    cdef double[::1] integrated_view = integrated

    if channel_count == 0 or scan_count == 0:
        return (1, 0, 0, 0, None, None, 0.0, 0, 0.0, False)
    if theoretical.shape[0] != channel_count:
        raise ValueError("theoretical isotope vector does not match channels")
    if isotope_error < 0 or isotope_error >= channel_count:
        raise ValueError("isotope error is outside allocated channels")
    if event_local < 0 or event_local >= scan_count:
        raise ValueError("event position is outside allocated component")

    with nogil:
        width = rt_view[scan_count - 1] - rt_view[0]
        for channel in range(channel_count):
            integral = 0.0
            apex_scan = 0
            value = allocated_view[channel, 0]
            if value > 0.0:
                if channel == 0:
                    mono_points += 1
            for scan in range(1, scan_count):
                previous = value
                value = allocated_view[channel, scan]
                if value > 0.0:
                    if channel == 0:
                        mono_points += 1
                if value > allocated_view[channel, apex_scan]:
                    apex_scan = scan
                integral += 0.5 * (previous + value) * (
                    rt_view[scan] - rt_view[scan - 1]
                )
            integrated_view[channel] = integral
        # Recount channels and envelope in a single cache-friendly scan.  This
        # also preserves NumPy's first-maximum apex convention.
        for channel in range(channel_count):
            value = 0.0
            for scan in range(scan_count):
                if allocated_view[channel, scan] > 0.0:
                    value += 1.0
            if value >= min_channel_points:
                supported_channels += 1

        for scan in range(scan_count):
            envelope = 0.0
            for channel in range(channel_count):
                envelope += allocated_view[channel, scan]
            if envelope > 0.0:
                point_count += 1
            if envelope > max_envelope:
                max_envelope = envelope
                envelope_apex = scan
            if scan == event_local:
                event_envelope = envelope
            if scan == 0 and envelope > 0.0:
                boundary_truncated = True
            if scan == scan_count - 1 and envelope > 0.0:
                boundary_truncated = True

        for channel in range(channel_count):
            dot_value += integrated_view[channel] * theoretical_view[channel]
            integrated_norm += integrated_view[channel] * integrated_view[channel]
            theoretical_norm += theoretical_view[channel] * theoretical_view[channel]

        if integrated_norm > 0.0 and theoretical_norm > 0.0:
            cosine = dot_value / sqrt(integrated_norm * theoretical_norm)
            cosine_defined = True

        if status == 0:
            for channel in range(channel_count):
                value = 0.0
                for scan in range(scan_count):
                    if allocated_view[channel, scan] > 0.0:
                        value += 1.0
                if value >= min_channel_points:
                    apex_scan = 0
                    for scan in range(1, scan_count):
                        if allocated_view[channel, scan] > allocated_view[channel, apex_scan]:
                            apex_scan = scan
                    if not have_apex:
                        apex_min = rt_view[apex_scan]
                        apex_max = rt_view[apex_scan]
                        have_apex = True
                    elif rt_view[apex_scan] < apex_min:
                        apex_min = rt_view[apex_scan]
                    elif rt_view[apex_scan] > apex_max:
                        apex_max = rt_view[apex_scan]
            apex_spread = apex_max - apex_min
            if mono_points < min_mono_points:
                status = 1
            elif supported_channels < min_supported_channels:
                status = 2
            elif width > width_limit_sec:
                status = 3
            elif not cosine_defined or cosine < min_cosine:
                status = 4
            allowed_apex_spread = width * 0.5
            if allowed_apex_spread < 3.0:
                allowed_apex_spread = 3.0
            elif allowed_apex_spread > 10.0:
                allowed_apex_spread = 10.0
            if status == 0 and apex_spread > allowed_apex_spread:
                status = 5
        if max_envelope > 0.0:
            event_apex_ratio = event_envelope / max_envelope

    return (
        status, mono_points, point_count, supported_channels, cosine,
        apex_spread, width, envelope_apex, event_apex_ratio,
        bool(boundary_truncated),
    )


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(False)
def local_segment_objective_values(
    np.ndarray[np.float64_t, ndim=2] matrix,
    np.ndarray[np.int64_t, ndim=2] segments,
    np.ndarray[np.float64_t, ndim=1] theoretical,
):
    """Evaluate local-refinement segment proposals using one native pass."""

    cdef Py_ssize_t channel_count = matrix.shape[0]
    cdef Py_ssize_t scan_count = matrix.shape[1]
    cdef Py_ssize_t segment_count = segments.shape[0]
    cdef Py_ssize_t segment_index, channel, scan, start, end, length
    cdef double value = 0.0, total_intensity = 0.0, objective = 0.0
    cdef double expected_norm = 0.0, integrated_norm, dot_value, cosine
    cdef double envelope, previous, current, following
    cdef int supported, internal_zeros, apex_count
    cdef np.ndarray[np.float64_t, ndim=1] integrated = np.empty(
        channel_count, dtype=np.float64
    )
    cdef const double[:, ::1] matrix_view = matrix
    cdef const long long[:, ::1] segments_view = segments
    cdef const double[::1] theoretical_view = theoretical
    cdef double[::1] integrated_view = integrated

    if matrix.ndim != 2 or channel_count == 0:
        raise ValueError("local trace matrix must be channels by scans")
    if theoretical.shape[0] != channel_count:
        raise ValueError("theoretical isotope vector does not match channels")
    if segments.ndim != 2 or segments.shape[1] != 2:
        raise ValueError("segments must be a two-column integer array")
    if segment_count == 0:
        return 0.0

    with nogil:
        for channel in range(channel_count):
            expected_norm += theoretical_view[channel] * theoretical_view[channel]
        expected_norm = sqrt(expected_norm)
        for segment_index in range(segment_count):
            start = segments_view[segment_index, 0]
            end = segments_view[segment_index, 1]
            if start < 0 or end < start or end > scan_count:
                continue
            length = end - start
            integrated_norm = 0.0
            dot_value = 0.0
            supported = 0
            for channel in range(channel_count):
                value = 0.0
                for scan in range(start, end):
                    value += matrix_view[channel, scan]
                integrated_view[channel] = value
                total_intensity += value
                if value > 0.0:
                    supported += 1
                integrated_norm += value * value
                dot_value += value * theoretical_view[channel]
            if integrated_norm > 0.0 and expected_norm > 0.0:
                cosine = dot_value / (sqrt(integrated_norm) * expected_norm)
            else:
                cosine = 0.0
            internal_zeros = 0
            for scan in range(start, end):
                envelope = 0.0
                for channel in range(channel_count):
                    envelope += matrix_view[channel, scan]
                if envelope == 0.0:
                    internal_zeros += 1
            apex_count = 0
            for scan in range(start + 1, end - 1):
                previous = 0.0
                current = 0.0
                following = 0.0
                for channel in range(channel_count):
                    previous += matrix_view[channel, scan - 1]
                    current += matrix_view[channel, scan]
                    following += matrix_view[channel, scan + 1]
                if current > previous and current >= following:
                    apex_count += 1
            objective += 2.0 * cosine
            objective += 0.1 * supported - 0.2 * internal_zeros
            if apex_count > 1:
                objective -= 4.0 * (apex_count - 1)
        objective += log1p(total_intensity)
        if segment_count > 1:
            objective -= 5.0 * (segment_count - 1)
    return objective


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def get_and_calc_values_for_cos_corr(dict hills_dict, int idx_1):

    hill_idict_1 = hills_dict['hills_idict'][idx_1]
    if hill_idict_1 is None:
        hill_idict_1 = dict()
        for scan_id_val, intensity_val in zip(hills_dict['hills_scan_lists'][idx_1], hills_dict['hills_intensity_array'][idx_1]):
            hill_idict_1[scan_id_val] = intensity_val
        hills_dict['hills_idict'][idx_1] = hill_idict_1

    hill_sqrt_of_i_1 = hills_dict['hill_sqrt_of_i'][idx_1]
    if hill_sqrt_of_i_1 is None:
        hill_sqrt_of_i_1 = math.sqrt(sum(v**2 for v in hill_idict_1.values()))
        hills_dict['hill_sqrt_of_i'][idx_1] = hill_sqrt_of_i_1

    return hills_dict, hill_idict_1, hill_sqrt_of_i_1


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def get_and_calc_apex_intensity_and_scan(dict hills_dict, int idx_1):

    hill_intensity_apex_1 = hills_dict['hills_intensity_apex'][idx_1]
    hill_scan_apex_1 = hills_dict['hills_scan_apex'][idx_1]
    if hill_intensity_apex_1 is None:

        if not hills_dict['hills_intensity_array'][idx_1]:
            raise ValueError('Cannot calculate an apex for an empty hill.')
        hill_intensity_apex_1 = hills_dict['hills_intensity_array'][idx_1][0]
        hill_scan_apex_1 = hills_dict['hills_scan_lists'][idx_1][0]

        for int_val, scan_val in zip(hills_dict['hills_intensity_array'][idx_1], hills_dict['hills_scan_lists'][idx_1]):
            if int_val > hill_intensity_apex_1:
                hill_intensity_apex_1 = int_val
                hill_scan_apex_1 = scan_val

        hills_dict['hills_intensity_apex'][idx_1] = hill_intensity_apex_1
        hills_dict['hills_scan_apex'][idx_1] = hill_scan_apex_1

    return hills_dict, hill_intensity_apex_1, hill_scan_apex_1


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def cos_correlation(set hill_scans_1, dict hill_idict_1, float hill_sqrt_of_i_1, set hill_scans_2, dict hill_idict_2, float hill_sqrt_of_i_2):

    cdef int i
    cdef float top

    top = 0
    for i in hill_scans_1.intersection(hill_scans_2):
        top += hill_idict_1.get(i, 0) * hill_idict_2.get(i, 0)
    
    return top / (hill_sqrt_of_i_1 * hill_sqrt_of_i_2)

@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def get_initial_isotopes(dict hills_dict, float isotopes_mass_accuracy, list isotopes_list, dict a, int min_charge, int max_charge, float mz_step, float paseftol, float faims_val, float ivf, list sorted_idx_child_process, int md_correction_int):

    cdef list ready, charges, hill_scans_1_list, hill_scans_2_list, candidates, tmp_candidates
    cdef int idx_1, hill_idx_1, idx_2, hill_idx_2, im_to_check_fast, hill_scans_1_list_first, hill_scans_1_list_last, ch_cur, ch_iter
    cdef int hill_scans_2_list_first, hill_scans_2_list_last, charge, isotope_number, m_to_check_fast, max_pos, i_local_isotope
    cdef float im_mz_1, hill_mz_1, im_mz_2, hill_mz_2, m_to_check, mass_diff_abs, cos_cor_RT
    cdef float hill_sqrt_of_i_1, hill_sqrt_of_i_2, local_minimum, hill_intensity_apex_1, hill_intensity_apex_2
    cdef double mass_diff_ppm
    cdef dict banned_charges, hill_idict_1, hill_idict_2, local_isotopes_dict
    cdef set hill_scans_1, hill_scans_2
    cdef dict charge_ban_map

    charge_ban_map = {1: [1, ]}
    for ch_cur in range(2, max_charge + 1):
        charge_ban_map[ch_cur] = [ch_iter for ch_iter in charge_ban_map.keys() if (ch_cur % ch_iter) == 0]


    ready = []

    charges = list(range(min_charge, max_charge + 1, 1)[::-1])

    for idx_1 in sorted_idx_child_process:
        hill_idx_1 = hills_dict['hills_idx_array_unique'][idx_1]
        hill_mz_1 = hills_dict['hills_mz_median'][idx_1]

    #for (idx_1, hill_idx_1), hill_mz_1 in sorted(list(zip(list(enumerate(hills_dict['hills_idx_array_unique'])), hills_dict['hills_mz_median'])), key=lambda x: x[-1]):

        if paseftol > 0:
            im_mz_1 = hills_dict['hills_im_median'][idx_1]
            im_to_check_fast = int(im_mz_1 / paseftol)

        banned_charges = dict()

        hill_scans_1_number = hills_dict['hills_lengths'][idx_1]
        hill_scans_1 = hills_dict['hills_scan_sets'][idx_1]
        hill_scans_1_list = hills_dict['hills_scan_lists'][idx_1]
        hill_scans_1_list_first, hill_scans_1_list_last = hill_scans_1_list[0], hill_scans_1_list[-1]

        mz_tol = isotopes_mass_accuracy * 1e-6 * hill_mz_1

        for charge in charges:
            
            candidates = []

            for isotope_number in isotopes_list[1:]:

                tmp_candidates = []

                m_to_check = hill_mz_1 + (1.00335 * isotope_number / charge)
                m_to_check_fast = int(m_to_check/mz_step)

                for idx_2, hill_scans_2_list_first, hill_scans_2_list_last in hills_dict['hills_mz_median_fast_dict'][m_to_check_fast]:

                    if paseftol == 0 or idx_2 in hills_dict['hills_im_median_fast_dict'][im_to_check_fast]:

                        if not hill_scans_1_list_last < hill_scans_2_list_first and not hill_scans_2_list_last < hill_scans_1_list_first:
                            hill_mz_2 = hills_dict['hills_mz_median'][idx_2]
                            mass_diff_abs = hill_mz_2 - m_to_check

                            if abs(mass_diff_abs) <= mz_tol:
                                hill_scans_2 = hills_dict['hills_scan_sets'][idx_2]
                                if len(hill_scans_1.intersection(hill_scans_2)) >= 1:


                                    hills_dict, hill_idict_1, hill_sqrt_of_i_1 = get_and_calc_values_for_cos_corr(hills_dict, idx_1)
                                    hills_dict, hill_idict_2, hill_sqrt_of_i_2 = get_and_calc_values_for_cos_corr(hills_dict, idx_2)

                                    cos_cor_RT = cos_correlation(hill_scans_1, hill_idict_1, hill_sqrt_of_i_1, hill_scans_2, hill_idict_2, hill_sqrt_of_i_2)

                                    if cos_cor_RT >= 0.6:

                                        hill_idx_2 = hills_dict['hills_idx_array_unique'][idx_2]

                                        hills_dict, _, _ = get_and_calc_apex_intensity_and_scan(hills_dict, idx_1)
                                        hills_dict, _, _ = get_and_calc_apex_intensity_and_scan(hills_dict, idx_2)

                                        if md_correction_int == 1:
                                            mass_diff_error_koeff = math.sqrt(600 / m_to_check)
                                        elif md_correction_int == 2:
                                            mass_diff_error_koeff = 1
                                        elif md_correction_int == 3:
                                            mass_diff_error_koeff = 600 / m_to_check

                                        mass_diff_ppm = mass_diff_abs*1e6/m_to_check * mass_diff_error_koeff

                                        local_isotopes_dict = {
                                            'isotope_number': isotope_number,
                                            'isotope_hill_idx': hill_idx_2,
                                            'isotope_idx': idx_2,
                                            'cos_cor': cos_cor_RT,
                                            'mass_diff_ppm': mass_diff_ppm,
                                        }

                                        tmp_candidates.append(local_isotopes_dict)



                if len(tmp_candidates):
                    candidates.append(tmp_candidates)

                if len(candidates) < isotope_number:
                    break



            if len(candidates) >= banned_charges.get(charge, 1):

                neutral_mass = hill_mz_1 * charge

                tmp_intensity, max_pos = a[int(100 * (neutral_mass // 100))]
                if max_pos < 4:
                    max_pos = 4

                _, hill_intensity_apex_1, hill_scan_apex_1 = get_and_calc_apex_intensity_and_scan(hills_dict, idx_1)
                mono_hills_scan_lists =  hills_dict['hills_scan_lists'][idx_1]
                mono_hills_intensity_list =  hills_dict['hills_intensity_array'][idx_1]

                all_theoretical_int = [
                    hill_intensity_apex_1 *
                    tmp_intensity[z] /
                    tmp_intensity[0] for z in isotopes_list]

                for iter_candidates in itertools.product(*candidates):

                    all_exp_intensity = [hill_intensity_apex_1, ]

                    i_local_isotope = 1

                    for local_isotopes_dict in iter_candidates:

                        idx_2 = local_isotopes_dict['isotope_idx']

                        _, hill_intensity_apex_2, hill_scan_apex_2 = get_and_calc_apex_intensity_and_scan(hills_dict, idx_2)
                        
                        if i_local_isotope > max_pos:
                            if i_local_isotope == max_pos + 1 or hill_intensity_apex_2 < local_minimum:
                                local_minimum = hill_intensity_apex_2
                                local_minimum_pos = i_local_isotope
                            if hill_intensity_apex_2 >= ivf * local_minimum:
                                all_exp_intensity = all_exp_intensity[:local_minimum_pos+1]
                                break

                        all_exp_intensity.append(hill_intensity_apex_2)
                        i_local_isotope += 1

                    cos_corr, number_of_passed_isotopes = checking_cos_correlation_for_carbon(all_theoretical_int, all_exp_intensity, 0.6)
                    if neutral_mass >= 1500:
                        cos_corr2, number_of_passed_isotopes2 = checking_cos_correlation_for_carbon(all_theoretical_int[1:], all_exp_intensity[:-1], 0.6)
                        if cos_corr2 >= cos_corr:
                            cos_corr = cos_corr2
                            number_of_passed_isotopes = number_of_passed_isotopes2


                    if cos_corr:

                        iter_candidates = iter_candidates[:number_of_passed_isotopes]

                        local_res_dict = {
                            'monoisotope hill idx': hill_idx_1,
                            'monoisotope idx': idx_1,
                            'cos_cor_isotopes': cos_corr,
                            'hill_mz_1': hill_mz_1,
                            'isotopes': iter_candidates,
                            'nIsotopes': number_of_passed_isotopes,
                            'nScans': hill_scans_1_number,
                            'charge': charge,
                            'FAIMS': faims_val,
                            'im': 0 if paseftol == 0 else im_mz_1,
                            'intensity_array_for_cos_corr': [all_theoretical_int[:number_of_passed_isotopes+1], all_exp_intensity[:number_of_passed_isotopes+1]],
                        }

                        ready.append(local_res_dict)

                        for ch_v in charge_ban_map[charge]:
                            banned_charges[ch_v] = max(number_of_passed_isotopes, banned_charges.get(ch_v, 1))
    return ready

@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def cos_correlation_new(list theoretical_list, list experimental_list):
    cdef float theor_total_sum, top, i1, i2, bottom, numb, averagineExplained
    cdef int suit_len


    theor_total_sum = sum(theoretical_list)
    suit_len = min(len(theoretical_list), len(experimental_list))
    theoretical_list = theoretical_list[:suit_len]
    experimental_list = experimental_list[:suit_len]

    top = 0

    for i1, i2 in zip(theoretical_list, experimental_list):
        top += i1 * i2

    if not top:
        return 0, 0
    else:

        bottom = math.sqrt(sum([numb * numb for numb in theoretical_list])) * \
            math.sqrt(sum([numb * numb for numb in experimental_list]))

        averagineExplained = sum(theoretical_list) / theor_total_sum

        return top / bottom, averagineExplained

@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def checking_cos_correlation_for_carbon(list theoretical_list, list experimental_list, float thresh):

    cdef float averagineCorrelation, averagineExplained, best_cor
    cdef int best_pos, pos

    best_pos = 1
    best_cor = 0

    pos = len(experimental_list)

    while pos != 1:

        averagineCorrelation, averagineExplained = cos_correlation_new(theoretical_list, experimental_list[:pos])

        if averagineExplained >= 0.5 and averagineCorrelation >= thresh:
            if averagineCorrelation > best_cor:
                best_cor = averagineCorrelation
                best_pos = pos

            break

        pos -= 1

    return best_cor, best_pos


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def get_fast_dict(np.ndarray mz_sorted, float mz_step, list basic_id_sorted):

    cdef dict fast_dict
    cdef list fast_array
    cdef int idx, fm

    fast_dict = dict()
    fast_array = list((mz_sorted/mz_step).astype(int))
    for idx, fm in zip(basic_id_sorted, fast_array):
        if fm not in fast_dict:
            fast_dict[fm] = [idx, ]
        else:
            fast_dict[fm].append(idx)
    return fast_dict, fast_array


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def meanfilt(list data, int window_width):
    cdef np.ndarray kern
    kern=np.ones(2*window_width+1)/(2*window_width+1)

    return np.clip(np.convolve(data,kern, mode='same'), a_min=0, a_max=None)


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def meanfilt_from_nparray(np.ndarray data, int window_width):
    cdef np.ndarray kern
    kern=np.ones(2*window_width+1)/(2*window_width+1)
    return np.clip(np.convolve(data,kern, mode='same'), a_min=0, a_max=None)



@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def compute_xic_area_fast(np.ndarray rts, np.ndarray intensities):
    if rts.size < 2:
        return 0.0
    return float(np.trapz(intensities, rts))


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def find_apex(np.ndarray tmp_intensity, np.ndarray tmp_rts, float rt_msms, bint autoxic):

    cdef float hillValleyFactor, min_val, mult_val
    cdef int min_length_hill, idx_end, cur_new_idx, hill_length, c_len, l_idx, idx
    cdef np.ndarray new_index_list, smothed_intensity
    cdef list min_idx_list, recheck_r_r 

    hillValleyFactor = 1.5
    min_length_hill = 3


    hill_length = len(tmp_intensity)
    idx_end = hill_length

    new_index_list = np.zeros(hill_length).astype(int)

    cur_new_idx = 1


    if hill_length >= min_length_hill * 2:

        smothed_intensity = meanfilt_from_nparray(tmp_intensity, 3)
        c_len = hill_length - min_length_hill
        idx = min_length_hill - 1
        min_idx_list = []
        min_val = 0
        l_idx = 0
        recheck_r_r = []


        while idx <= c_len:

            if len(min_idx_list) and (idx >= min_idx_list[-1] + min_length_hill - (min_idx_list[-1] - recheck_r_r[-1])):
                l_idx = min_idx_list[-1]

            l_r = max(smothed_intensity[l_idx:idx]) / float(smothed_intensity[idx])
            if l_r >= hillValleyFactor:
                r_r = max(smothed_intensity[idx+1:]) / float(smothed_intensity[idx])
                if r_r >= hillValleyFactor:
                    mult_val = l_r * r_r
                    include_factor = (1 if l_r > r_r else 0)
                    if (min_length_hill <= idx + include_factor <= c_len):
                        if not len(min_idx_list) or (idx + include_factor >= min_idx_list[-1] + min_length_hill):
                            min_idx_list.append(idx + include_factor)
                            recheck_r_r.append(idx)
                            min_val = mult_val
                        elif mult_val > min_val:
                            min_idx_list[-1] = idx + include_factor
                            recheck_r_r[-1] = idx
                            min_val = mult_val
            idx += 1
        if len(min_idx_list):
            for min_idx, end_idx, recheck_idx in zip(min_idx_list, min_idx_list[1:] + [hill_length, ], recheck_r_r):
                r_r = max(smothed_intensity[recheck_idx+1:end_idx+1]) / float(smothed_intensity[recheck_idx])
                if r_r >= hillValleyFactor:
                    new_index_list[min_idx:hill_length] = cur_new_idx
                    cur_new_idx += 1


        for first_opt_rt_index, first_opt_rt in enumerate(tmp_rts):
            if first_opt_rt > rt_msms:
                break
        new_id_by_rt = new_index_list[first_opt_rt_index]
        idx_mask = (new_index_list == new_id_by_rt)
        tmp_intensity_masked = tmp_intensity[idx_mask]
        tmp_rts_masked = tmp_rts[idx_mask]
        if len(tmp_intensity_masked):
            idx_max = np.argmax(tmp_intensity_masked)
            i_apex = tmp_intensity_masked[idx_max]
            rt_apex = tmp_rts_masked[idx_max]

            if autoxic:
                pass
            else:
                tmp_intensity_masked = tmp_intensity
                tmp_rts_masked = tmp_rts
            pep_xic = compute_xic_area_fast(tmp_rts_masked, tmp_intensity_masked)
        else:
            if len(tmp_intensity):
                tmp_intensity_masked = tmp_intensity
                tmp_rts_masked = tmp_rts
                idx_max = np.argmax(tmp_intensity_masked)
                i_apex = tmp_intensity_masked[idx_max]
                rt_apex = tmp_rts_masked[idx_max]
                pep_xic = compute_xic_area_fast(tmp_rts_masked, tmp_intensity_masked)
            else:
                return 0, rt_msms, rt_msms, rt_msms, 0
    else:
        if len(tmp_intensity):
            tmp_intensity_masked = tmp_intensity
            tmp_rts_masked = tmp_rts
            idx_max = np.argmax(tmp_intensity_masked)
            i_apex = tmp_intensity_masked[idx_max]
            rt_apex = tmp_rts_masked[idx_max]
            pep_xic = compute_xic_area_fast(tmp_rts_masked, tmp_intensity_masked)
        else:
            return 0, rt_msms, rt_msms, rt_msms, 0
    return i_apex, rt_apex, tmp_rts_masked[0], tmp_rts_masked[-1], pep_xic


cdef tuple _pasef_bins(np.ndarray mz, np.ndarray mobility, float mz_step, float mobility_step):
    return (mz / mz_step).astype(int), (mobility / mobility_step).astype(int)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef Py_ssize_t _centroid_pasef_peaks(
    const np.int64_t[::1] mz_bins, const np.int64_t[::1] mobility_bins,
    const double[::1] mz, const double[::1] intensity, const double[::1] mobility,
    const float[::1] mz_tolerances, float mobility_tolerance, float min_intensity,
    int min_points, bint mz_is_float32, bint mobility_is_float32,
    double[:, ::1] output,
) noexcept nogil:
    """Walk the original bins and accumulate each centroid in float64."""
    cdef Py_ssize_t peak = 0, following, count, written = 0, size = mz.shape[0]
    cdef np.int64_t mz_bin, mobility_bin
    cdef float mz_tolerance, rounded_intensity
    cdef double total, weighted_mz, weighted_mobility, weight, difference

    while peak < size:
        mz_bin = mz_bins[peak]
        mobility_bin = mobility_bins[peak]
        mz_tolerance = mz_tolerances[peak]
        total = intensity[peak]
        weighted_mz = mz[peak] * total
        weighted_mobility = mobility[peak] * total
        count = 1

        # Keep the seed bins and m/z tolerance while advancing the comparison peak.
        following = peak + 1
        while following < size and mz_bins[following] - mz_bin <= 1:
            if -1 <= mobility_bins[following] - mobility_bin <= 1:
                difference = mz[peak] - mz[following]
                if mz_is_float32:
                    difference = <float>difference
                if fabs(difference) <= mz_tolerance:
                    difference = mobility[peak] - mobility[following]
                    if mobility_is_float32:
                        difference = <float>difference
                    if fabs(difference) <= mobility_tolerance:
                        weight = intensity[following]
                        total += weight
                        weighted_mz += mz[following] * weight
                        weighted_mobility += mobility[following] * weight
                        count += 1
                        peak = following
            following += 1

        rounded_intensity = <float>total
        if count >= min_points and rounded_intensity >= min_intensity:
            if count == 1:
                output[0, written] = <float>mz[peak]
                output[2, written] = <float>mobility[peak]
            else:
                if total == 0 or not (
                    isfinite(total) and isfinite(weighted_mz) and isfinite(weighted_mobility)
                ):
                    return -1
                output[0, written] = <float>(weighted_mz / total)
                output[2, written] = <float>(weighted_mobility / total)
            output[1, written] = rounded_intensity
            written += 1
        peak += 1
    return written


def centroid_pasef_scan_fast(
    dict spectrum, float mz_step, float hill_mz_accuracy,
    float ion_mobility_accuracy, float pasefmini, int pasefminlh,
):
    """Centroid finite float32/float64 arrays, or return None for legacy handling."""
    cdef np.ndarray mz = spectrum['m/z array']
    cdef np.ndarray intensity = spectrum['intensity array']
    cdef np.ndarray mobility = spectrum['mean inverse reduced ion mobility array']
    cdef Py_ssize_t size = mz.shape[0] if mz.ndim else 0
    float_dtypes = (np.dtype(np.float32), np.dtype(np.float64))
    if not size or any(
        array.ndim != 1 or len(array) != size or array.dtype not in float_dtypes
        or not np.isfinite(array).all()
        for array in (mz, intensity, mobility)
    ):
        return None
    if mz_step <= 0 or not isfinite(mz_step) or intensity.min() < 0:
        return None
    cdef float mobility_step = mobility.max() * ion_mobility_accuracy
    if mobility_step <= 0 or not isfinite(mobility_step):
        return None
    with np.errstate(over='ignore', invalid='ignore'):
        mz_bins, mobility_bins = _pasef_bins(mz, mobility, mz_step, mobility_step)
    if any(bins.min() < INT_MIN or bins.max() > INT_MAX for bins in (mz_bins, mobility_bins)):
        return None

    order = np.argsort(mz_bins)
    # Match the reference's NumPy scalar promotion before rounding the tolerance.
    mz_tolerance_dtype = (mz[0] * 1e-6).dtype
    tolerances = mz[order].astype(mz_tolerance_dtype, copy=False) * 1e-6 * hill_mz_accuracy
    cdef const float[::1] ordered_tolerances = np.ascontiguousarray(tolerances, dtype=np.float32)
    cdef const np.int64_t[::1] ordered_mz_bins = np.ascontiguousarray(mz_bins[order], dtype=np.int64)
    cdef const np.int64_t[::1] ordered_mobility_bins = np.ascontiguousarray(mobility_bins[order], dtype=np.int64)
    cdef const double[::1] ordered_mz = np.ascontiguousarray(mz[order], dtype=np.float64)
    cdef const double[::1] ordered_intensity = np.ascontiguousarray(intensity[order], dtype=np.float64)
    cdef const double[::1] ordered_mobility = np.ascontiguousarray(mobility[order], dtype=np.float64)
    cdef bint mz_is_float32 = mz.dtype == np.float32
    cdef bint mobility_is_float32 = mobility.dtype == np.float32
    result = np.empty((3, size), dtype=np.float64)
    cdef double[:, ::1] output = result
    cdef Py_ssize_t written
    with nogil:
        written = _centroid_pasef_peaks(
            ordered_mz_bins, ordered_mobility_bins, ordered_mz, ordered_intensity,
            ordered_mobility, ordered_tolerances, ion_mobility_accuracy, pasefmini,
            pasefminlh, mz_is_float32, mobility_is_float32, output,
        )
    if written < 0:
        return None
    return tuple(result[:, :written].copy())


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def centroid_pasef_scan(dict scandict, float mz_step, float hill_mz_accuracy, float ion_mobility_accuracy, float pasefmini, int pasefminlh):
    cdef np.ndarray mz_ar, intensity_ar, ion_mobility_ar, ion_mobility_ar_fast, mz_ar_fast
    cdef list mz_ar_new, intensity_ar_new, ion_mobility_ar_new, tmp, all_intensity, all_mz, all_ion_mob
    cdef float ion_mobility_step, mass_accuracy_cur, i_val_new, mz_val_new, ion_mob_new
    cdef int max_peak_idx, peak_idx, mz_val_int, ion_mob_val_int, peak_idx_2, mz_val_int_2, ion_mob_val_int_2, l_new
    cdef set banned_idx

    mz_ar_new = []
    intensity_ar_new = []
    ion_mobility_ar_new = []

    mz_ar = scandict['m/z array']
    intensity_ar = scandict['intensity array']
    ion_mobility_ar = scandict['mean inverse reduced ion mobility array']

    ion_mobility_step = max(ion_mobility_ar) * ion_mobility_accuracy

    mz_ar_fast, ion_mobility_ar_fast = _pasef_bins(mz_ar, ion_mobility_ar, mz_step, ion_mobility_step)

    idx = np.argsort(mz_ar_fast)
    mz_ar_fast = mz_ar_fast[idx]
    ion_mobility_ar_fast = ion_mobility_ar_fast[idx]

    mz_ar = mz_ar[idx]
    intensity_ar = intensity_ar[idx]
    ion_mobility_ar = ion_mobility_ar[idx]

    max_peak_idx = len(mz_ar)

    banned_idx = set()

    peak_idx = 0
    while peak_idx < max_peak_idx:

        if peak_idx not in banned_idx:

            mass_accuracy_cur = mz_ar[peak_idx] * 1e-6 * hill_mz_accuracy

            mz_val_int = mz_ar_fast[peak_idx]
            ion_mob_val_int = ion_mobility_ar_fast[peak_idx]

            tmp = [peak_idx, ]

            peak_idx_2 = peak_idx + 1

            while peak_idx_2 < max_peak_idx:


                if peak_idx_2 not in banned_idx:

                    mz_val_int_2 = mz_ar_fast[peak_idx_2]
                    if mz_val_int_2 - mz_val_int > 1:
                        break
                    elif abs(mz_ar[peak_idx]-mz_ar[peak_idx_2]) <= mass_accuracy_cur:
                        ion_mob_val_int_2 = ion_mobility_ar_fast[peak_idx_2]
                        if abs(ion_mob_val_int - ion_mob_val_int_2) <= 1:
                            if abs(ion_mobility_ar[peak_idx] - ion_mobility_ar[peak_idx_2]) <= ion_mobility_accuracy:
                                tmp.append(peak_idx_2)
                                peak_idx = peak_idx_2
                peak_idx_2 += 1

        l_new = len(tmp)
        if l_new >= pasefminlh:

            if l_new == 1:
                i_val_new = intensity_ar[peak_idx]
                if i_val_new >= pasefmini:
                    mz_val_new = mz_ar[peak_idx]
                    ion_mob_new = ion_mobility_ar[peak_idx]

                    intensity_ar_new.append(i_val_new)
                    mz_ar_new.append(mz_val_new)
                    ion_mobility_ar_new.append(ion_mob_new)

                    banned_idx.add(peak_idx)

            else:

                all_intensity = [intensity_ar[p_id] for p_id in tmp]
                i_val_new = sum(all_intensity)

                if i_val_new >= pasefmini:

                    all_mz = [mz_ar[p_id] for p_id in tmp]
                    all_ion_mob = [ion_mobility_ar[p_id] for p_id in tmp]

                    mz_val_new = np.average(all_mz, weights=all_intensity)
                    ion_mob_new = np.average(all_ion_mob, weights=all_intensity)

                    intensity_ar_new.append(i_val_new)
                    mz_ar_new.append(mz_val_new)
                    ion_mobility_ar_new.append(ion_mob_new)

                    banned_idx.update(tmp)

        peak_idx += 1


    return mz_ar_new, intensity_ar_new, ion_mobility_ar_new


def order_hill_points(dict hills, int minimum_length, bint splitting):
    """Filter short hills and group points by the existing hill/scan sort key."""
    hill_ids = np.asarray(hills['hills_idx_array'])
    scan_ids = np.asarray(hills['scan_idx_array'])
    point_ids = np.asarray(hills['orig_idx_array'])
    labels, inverse, lengths = np.unique(hill_ids, return_inverse=True, return_counts=True)
    retained = lengths >= minimum_length
    keep = retained[inverse]
    hill_ids = hill_ids[keep]
    scan_ids = scan_ids[keep]
    point_ids = point_ids[keep]
    if len(hill_ids):
        # Preserve each caller's exact floating sort key, including duplicate scan ties.
        if splitting:
            order = np.argsort(hill_ids + (scan_ids + 1) / (scan_ids.max() + 2))
        else:
            order = np.argsort(hill_ids + scan_ids / (scan_ids.max() + 1))
        hill_ids = hill_ids[order]
        scan_ids = scan_ids[order]
        point_ids = point_ids[order]
    hills['hills_idx_array'] = hill_ids
    hills['scan_idx_array'] = scan_ids
    hills['orig_idx_array'] = point_ids
    return labels[retained], lengths[retained]


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline double _hill_range_max(const double[::1] values, Py_ssize_t start, Py_ssize_t stop):
    cdef double largest = values[start]
    cdef Py_ssize_t i
    for i in range(start + 1, stop):
        if values[i] > largest:
            largest = values[i]
    return largest


@cython.cdivision(True)
cdef inline double _hill_valley_ratio(double peak, double valley) except *:
    if valley == 0:
        # Retain NumPy's floating error behavior for zero-smoothed valleys.
        return np.float64(peak) / float(valley)
    return peak / valley


@cython.boundscheck(False)
@cython.wraparound(False)
cdef list _hill_valley_splits(
    const double[::1] smoothed, int hill_length, int minimum_length, float valley_factor,
):
    cdef Py_ssize_t n = smoothed.shape[0], idx, last_valley, start = 0, end
    cdef int candidate, following_valley, scan_start = minimum_length - 1
    cdef int scan_end = hill_length - minimum_length
    cdef double left_peak, left_ratio, right_ratio, valley
    cdef float score, best_score = 0
    cdef list valleys = [], recheck = [], splits = []
    cdef bint finite = np.isfinite(np.asarray(smoothed)).all()
    cdef double[::1] right_peaks

    # Use a running maximum on the left and precomputed maxima on the right.
    # Nonfinite data uses the same first-element comparison order as max().
    if finite:
        right_peaks = np.empty(n)
        right_peaks[n - 1] = smoothed[n - 1]
        for idx in range(n - 2, scan_start, -1):
            right_peaks[idx] = max(smoothed[idx], right_peaks[idx + 1])
        left_peak = _hill_range_max(smoothed, 0, scan_start)

    for idx in range(scan_start, scan_end + 1):
        if valleys:
            last_valley = valleys[len(valleys) - 1]
            if idx >= minimum_length + recheck[len(recheck) - 1]:
                if finite and start != last_valley:
                    left_peak = _hill_range_max(smoothed, last_valley, idx)
                start = last_valley

        if not finite:
            left_peak = _hill_range_max(smoothed, start, idx)
        valley = smoothed[idx]
        left_ratio = _hill_valley_ratio(left_peak, valley)
        if left_ratio >= valley_factor:
            right_ratio = _hill_valley_ratio(
                right_peaks[idx + 1] if finite else _hill_range_max(smoothed, idx + 1, n),
                valley,
            )
            if right_ratio >= valley_factor:
                score = <float>(left_ratio * right_ratio)
                candidate = <int>idx + (1 if left_ratio > right_ratio else 0)
                if minimum_length <= candidate <= scan_end:
                    if not valleys or candidate >= valleys[len(valleys) - 1] + minimum_length:
                        valleys.append(candidate)
                        recheck.append(idx)
                        best_score = score
                    elif score > best_score:
                        last_valley = len(valleys) - 1
                        valleys[last_valley] = candidate
                        recheck[last_valley] = idx
                        best_score = score

        if finite and valley > left_peak:
            left_peak = valley

    for candidate, following_valley, idx in zip(valleys, valleys[1:] + [hill_length], recheck):
        end = min(following_valley + 1, n)
        right_ratio = _hill_valley_ratio(_hill_range_max(smoothed, idx + 1, end), smoothed[idx])
        if right_ratio >= valley_factor:
            splits.append(candidate)
    return splits


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def split_peaks(dict hills_dict, list data_for_analyse_tmp, dict args, dict counter_hills_idx, list sorted_idx_child_process, np.ndarray sorted_idx_array_child_process, int nproc, int checked_id):
    cdef float valley_factor = args['hvf']
    cdef int minimum_length = max(2, int(args['minlh']))
    cdef Py_ssize_t start = 0, end, hill_length, split_index
    cdef int hill_idx, next_id = checked_id + max(sorted_idx_child_process) + 1
    cdef np.ndarray scans, point_ids, new_index_list = copy(sorted_idx_array_child_process)
    cdef list intensities
    for hill_idx in sorted_idx_child_process:
        hill_length = counter_hills_idx[hill_idx]
        end = start + hill_length
        if hill_length >= 2 * minimum_length:
            scans = hills_dict['scan_idx_array'][checked_id + start:checked_id + end]
            point_ids = hills_dict['orig_idx_array'][checked_id + start:checked_id + end]
            intensities = [
                data_for_analyse_tmp[scan][point] for scan, point in zip(scans, point_ids)
            ]
            smoothed = np.ascontiguousarray(meanfilt(intensities, 3), dtype=np.float64)
            for split_index in _hill_valley_splits(smoothed, hill_length, minimum_length, valley_factor):
                new_index_list[start + split_index:end] = next_id
                next_id += 1
        start = end
    return new_index_list


@cython.cdivision(True)
@cython.boundscheck(False)
@cython.wraparound(True)
def detect_hills(list data_for_analyse_tmp, dict args, float mz_step, float paseftol, bint dia=False, int md_correction_int=1):

    cdef dict hills_dict, prev_fast_dict, z
    cdef list total_num_hills, total_mass_diff, spec_mean_mass_accuracy, basic_id_sorted, all_idx, all_idx_im, all_prevs
    cdef set banned_prev_idx_set, all_idx_im_set
    cdef float hill_mass_accuracy, best_intensity, mz_cur, cur_intensity, cur_mass_diff_with_sign, cur_mass_diff, best_mass_diff, best_mass_diff_with_sign
    cdef int last_idx, prev_idx, spec_idx, len_mz, idx, fm, fi, best_idx_prev, idx_prev
    cdef np.ndarray idx_for_sort, mz_sorted, im_sorted
    cdef bint flag1, flag2, flag3, flag1_im, flag2_im, flag3_im

    hills_dict = {}

    if dia is False:
        hill_mass_accuracy = args['htol']
    else:
        hill_mass_accuracy = args['diahtol']

    hills_dict['hills_idx_array'] = []
    hills_dict['orig_idx_array'] = []
    hills_dict['scan_idx_array'] = []
    hills_dict['mzs_array'] = []
    hills_dict['intensity_array'] = []
    if paseftol > 0:
        hills_dict['im_array'] = []
        prev_fast_dict_im = dict()

    last_idx = -1
    prev_idx = -1
    prev_fast_dict = dict()

    total_num_hills = []
    total_mass_diff = []

    for spec_idx, z in enumerate(data_for_analyse_tmp):

        len_mz = len(z['m/z array'])

        hills_dict['hills_idx_array'].extend(list(range(last_idx+1, last_idx+1+len_mz, 1)))
        hills_dict['orig_idx_array'].extend(range(len_mz))
        hills_dict['scan_idx_array'].extend([spec_idx] * len_mz)

        idx_for_sort = np.argsort(z['intensity array'])[::-1]

        mz_sorted = z['m/z array'][idx_for_sort]
        basic_id_sorted = list(np.array(range(len_mz))[idx_for_sort])

        hills_dict['mzs_array'].extend(z['m/z array'])
        hills_dict['intensity_array'].extend(z['intensity array'])

        if paseftol > 0:
            im_sorted = z['mean inverse reduced ion mobility array'][idx_for_sort]
            hills_dict['im_array'].extend(z['mean inverse reduced ion mobility array'])

            fast_dict_im, fast_array_im = get_fast_dict(im_sorted, paseftol, basic_id_sorted)

        fast_dict, fast_array = get_fast_dict(mz_sorted, mz_step, basic_id_sorted)

        banned_prev_idx_set = set()

        for idx, fm, fi in zip(basic_id_sorted, fast_array, (fast_array if paseftol == 0 else fast_array_im)):

            flag1 = fm in prev_fast_dict
            flag2 = fm-1 in prev_fast_dict
            flag3 = fm+1 in prev_fast_dict

            if flag1 or flag2 or flag3:

                if flag1:
                    all_idx = list(prev_fast_dict[fm])
                    if flag2:
                        all_idx += prev_fast_dict[fm-1]
                    if flag3:
                        all_idx += prev_fast_dict[fm+1]
                elif flag2:
                    all_idx = list(prev_fast_dict[fm-1])
                    if flag3:
                        all_idx += prev_fast_dict[fm+1]
                elif flag3:
                    all_idx = list(prev_fast_dict[fm+1])

                if paseftol > 0:
                    flag1_im = fi in prev_fast_dict_im
                    flag2_im = fi-1 in prev_fast_dict_im
                    flag3_im = fi+1 in prev_fast_dict_im

                best_intensity = 0
                best_idx_prev = -1
                mz_cur = z['m/z array'][idx]


                #all_prevs = [[idx_prev, data_for_analyse_tmp[spec_idx-1]['intensity array'][idx_prev]] for idx_prev in all_idx if (idx_prev not in banned_prev_idx_set and (paseftol == 0 or idx_prev in all_idx_im_set))]
                all_prevs = [[idx_prev, data_for_analyse_tmp[spec_idx-1]['intensity array'][idx_prev]] for idx_prev in all_idx if (idx_prev not in banned_prev_idx_set and (paseftol == 0 or (flag2_im and idx_prev in prev_fast_dict_im[fi-1]) or (flag1_im and idx_prev in prev_fast_dict_im[fi]) or (flag3_im and idx_prev in prev_fast_dict_im[fi+1])))]
                for idx_prev, cur_intensity in all_prevs:
                    cur_mass_diff_with_sign = (mz_cur - data_for_analyse_tmp[spec_idx-1]['m/z array'][idx_prev]) / mz_cur * 1e6


                    if md_correction_int == 1:
                        mass_diff_error_koeff = math.sqrt(600 / mz_cur)
                    elif md_correction_int == 2:
                        mass_diff_error_koeff = 1
                    elif md_correction_int == 3:
                        mass_diff_error_koeff = 600 / mz_cur

                    cur_mass_diff_with_sign = cur_mass_diff_with_sign * mass_diff_error_koeff



                    cur_mass_diff = abs(cur_mass_diff_with_sign)
                    if cur_mass_diff <= hill_mass_accuracy and cur_intensity >= best_intensity:
                        best_mass_diff = cur_mass_diff
                        best_mass_diff_with_sign = cur_mass_diff_with_sign
                        best_intensity = cur_intensity
                        best_idx_prev = idx_prev
                        hills_dict['hills_idx_array'][last_idx+1+idx] = hills_dict['hills_idx_array'][prev_idx+1+idx_prev]
                        
                if best_idx_prev != -1:
                    banned_prev_idx_set.add(best_idx_prev)
                    total_mass_diff.append(best_mass_diff_with_sign)


        prev_fast_dict = fast_dict
        if paseftol > 0:
            prev_fast_dict_im = fast_dict_im
        prev_idx = last_idx
        last_idx = last_idx+len_mz

    return hills_dict, total_mass_diff


@cython.cdivision(True)
@cython.wraparound(True)
def process_hills(dict hills_dict, list data_for_analyse_tmp, float mz_step, float paseftol, dict args, bint dia=False):
    cdef float mz_median, i_sum_tmp, mz_val_tmp, i_val_tmp, im_median
    cdef list tmp_intensity, tmp_mz_array, tmp_im_array, tmp_scans_list
    cdef tuple tmp_val
    cdef int min_length_hill = args['diaminlh'] if dia else args['minlh']
    cdef int mz_median_int, im_median_int
    cdef Py_ssize_t idx_start = 0, idx_end, idx_1, hill_length, offset, scan, point
    cdef const np.int64_t[::1] scans, points, lengths
    cdef list scan_list, mz_by_scan, intensity_by_scan, im_by_scan
    cdef object mz_value, intensity_value
    cdef bint use_im = paseftol > 0

    labels, hill_lengths = order_hill_points(hills_dict, min_length_hill, splitting=False)
    if len(labels):
        hills_dict['hills_idx_array_unique'] = list(labels)
        hills_dict['hills_mz_median'] = []
        hills_dict['hills_mz_median_fast_dict'] = defaultdict(list)
        if use_im:
            hills_dict['hills_im_median'] = []
            hills_dict['hills_im_median_fast_dict'] = defaultdict(set)

        hills_dict['hills_intensity_array'] = []
        hills_dict['hills_scan_sets'] = []
        hills_dict['hills_scan_lists'] = []
        hills_dict['hills_lengths'] = []
        hills_dict['tmp_mz_array'] = []

        scans = np.ascontiguousarray(hills_dict['scan_idx_array'], dtype=np.int64)
        points = np.ascontiguousarray(hills_dict['orig_idx_array'], dtype=np.int64)
        lengths = np.ascontiguousarray(hill_lengths, dtype=np.int64)
        scan_list = list(hills_dict['scan_idx_array'])
        hills_dict['scan_idx_array'] = scan_list
        hills_dict['orig_idx_array'] = list(hills_dict['orig_idx_array'])
        hills_dict['hills_idx_array'] = list(hills_dict['hills_idx_array'])
        mz_by_scan = [spectrum['m/z array'] for spectrum in data_for_analyse_tmp]
        intensity_by_scan = [spectrum['intensity array'] for spectrum in data_for_analyse_tmp]
        if use_im:
            im_by_scan = [spectrum['mean inverse reduced ion mobility array'] for spectrum in data_for_analyse_tmp]

        for idx_1 in range(lengths.shape[0]):
            hill_length = lengths[idx_1]
            idx_end = idx_start + hill_length
            tmp_scans_list = scan_list[idx_start:idx_end]
            tmp_intensity = []
            tmp_mz_array = []
            tmp_im_array = []
            mz_median = 0
            i_sum_tmp = 0
            for offset in range(idx_start, idx_end):
                scan = scans[offset]
                point = points[offset]
                mz_value = mz_by_scan[scan][point]
                intensity_value = intensity_by_scan[scan][point]
                tmp_mz_array.append(mz_value)
                tmp_intensity.append(intensity_value)
                mz_val_tmp = mz_value
                i_val_tmp = intensity_value
                mz_median += mz_val_tmp * i_val_tmp
                i_sum_tmp += i_val_tmp
                if use_im:
                    tmp_im_array.append(im_by_scan[scan][point])
            mz_median = mz_median / i_sum_tmp
            if use_im:
                im_median = np.average(tmp_im_array, weights=tmp_intensity)

            idx_start = idx_end

            hills_dict['hills_mz_median'].append(mz_median)

            mz_median_int = int(mz_median/mz_step)
            tmp_val = (idx_1, tmp_scans_list[0], tmp_scans_list[-1])
            hills_dict['hills_mz_median_fast_dict'][mz_median_int-1].append(tmp_val)
            hills_dict['hills_mz_median_fast_dict'][mz_median_int].append(tmp_val)
            hills_dict['hills_mz_median_fast_dict'][mz_median_int+1].append(tmp_val)

            if use_im:
                hills_dict['hills_im_median'].append(im_median)

                im_median_int = int(im_median/paseftol)
                hills_dict['hills_im_median_fast_dict'][im_median_int-1].add(idx_1)
                hills_dict['hills_im_median_fast_dict'][im_median_int].add(idx_1)
                hills_dict['hills_im_median_fast_dict'][im_median_int+1].add(idx_1)


            hills_dict['hills_intensity_array'].append(tmp_intensity)
            hills_dict['hills_scan_sets'].append(set(tmp_scans_list))
            hills_dict['hills_scan_lists'].append(tmp_scans_list)
            hills_dict['hills_lengths'].append(hill_length)
            hills_dict['tmp_mz_array'].append(tmp_mz_array)


        hills_dict['hills_idict'] = [None] * len(hills_dict['hills_idx_array_unique'])
        hills_dict['hill_sqrt_of_i'] = [None] * len(hills_dict['hills_idx_array_unique'])
        hills_dict['hills_intensity_apex'] = [None] * len(hills_dict['hills_idx_array_unique'])
        hills_dict['hills_scan_apex'] = [None] * len(hills_dict['hills_idx_array_unique'])

    return hills_dict
