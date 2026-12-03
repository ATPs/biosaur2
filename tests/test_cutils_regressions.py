import copy

import numpy as np
import pytest

from biosaur2.cutils import (
    centroid_pasef_scan,
    centroid_pasef_scan_fast,
    detect_hills,
    get_and_calc_apex_intensity_and_scan,
)


def _spectrum(mz, intensity):
    return {
        "m/z array": np.asarray(mz, dtype=np.float64),
        "intensity array": np.asarray(intensity, dtype=np.float64),
        "mean inverse reduced ion mobility array": np.zeros(len(mz)),
    }


def test_predecessor_index_zero_is_a_valid_link_and_calibration_observation():
    spectra = [_spectrum([500.0], [100.0]), _spectrum([500.0001], [200.0])]
    hills, mass_differences = detect_hills(
        spectra,
        {"htol": 8.0},
        0.001,
        0.0,
        md_correction_int=2,
    )

    assert hills["hills_idx_array"] == [0, 0]
    assert len(mass_differences) == 1


def test_detect_hills_does_not_mutate_spectrum_arrays():
    spectra = [
        _spectrum([499.9999, 500.0, 500.0001], [30.0, 100.0, 20.0]),
        _spectrum([500.0], [200.0]),
    ]
    original = copy.deepcopy(spectra)

    detect_hills(spectra, {"htol": 8.0}, 0.001, 0.0, md_correction_int=2)

    for before, after in zip(original, spectra):
        np.testing.assert_array_equal(before["m/z array"], after["m/z array"])
        np.testing.assert_array_equal(
            before["intensity array"], after["intensity array"]
        )


def test_apex_is_initialized_for_an_all_negative_hill():
    hills = {
        "hills_intensity_apex": [None],
        "hills_scan_apex": [None],
        "hills_intensity_array": [[-2.0, -1.0]],
        "hills_scan_lists": [[4, 5]],
    }
    _, intensity, scan = get_and_calc_apex_intensity_and_scan(hills, 0)
    assert intensity == -1.0
    assert scan == 5


@pytest.mark.parametrize("mz_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mobility_dtype", [np.float32, np.float64])
def test_pasef_centroid_preserves_seed_bins_for_mixed_precision(mz_dtype, mobility_dtype):
    spectrum = {
        "m/z array": np.array([512, 512.001953125, 512.0048828125, 512.0087890625], dtype=mz_dtype),
        "intensity array": np.array([2, 4, 8, 16], dtype=np.float32),
        "mean inverse reduced ion mobility array": np.array([1, 1.015625, 1.03125, 1.046875], dtype=mobility_dtype),
    }
    args = (spectrum, 0.00390625, 8.0, 0.05, 0.0, 1)
    reference = centroid_pasef_scan(*args)
    result = centroid_pasef_scan_fast(*args)

    np.testing.assert_array_equal(result[1], [14, 16])
    np.testing.assert_allclose(result, reference, rtol=1e-7, atol=0)


def test_pasef_centroid_accumulates_float32_intensities_before_rounding():
    spectrum = _spectrum([500] * 3, [2**24, 1, 1])
    spectrum["intensity array"] = spectrum["intensity array"].astype(np.float32)
    spectrum["mean inverse reduced ion mobility array"][:] = 1.0
    exact_total = 2**24 + 2
    _, intensity, _ = centroid_pasef_scan_fast(spectrum, 0.004, 8, 0.05, exact_total, 3)
    np.testing.assert_array_equal(intensity, [exact_total])
    _, intensity, _ = centroid_pasef_scan_fast(spectrum, 0.004, 8, 0.05, exact_total + 2, 3)
    assert intensity.size == 0


def test_pasef_centroid_uses_legacy_for_zero_weight_cluster():
    spectrum = _spectrum([500, 500], [0, 0])
    spectrum["mean inverse reduced ion mobility array"][:] = 1.0
    assert centroid_pasef_scan_fast(spectrum, 0.004, 8, 0.05, 0, 1) is None
