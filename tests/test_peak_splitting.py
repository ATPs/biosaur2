import numpy as np

from biosaur2.cutils import process_hills
from biosaur2.hills import assign_deterministic_hill_ids
from biosaur2.peak_splitting import _remap_worker_ids, split_peaks_multi


def test_split_artifact_remap_preserves_first_encounter_order():
    remapped, next_id = _remap_worker_ids(
        np.asarray([9, 4, 9, 12, 4, 7]), next_id=31
    )
    assert remapped.tolist() == [31, 32, 31, 33, 32, 34]
    assert next_id == 35


def test_peak_splitting_preserves_hill_order_and_aggregation():
    profile = [1000] * 8 + [1] * 8 + [1000] * 8 + [1] * 8 + [1000] * 8
    spectra = [
        {
            "m/z array": np.array([512.0, 510.0]),
            "intensity array": np.array([intensity, 50], dtype=np.float32),
            "mean inverse reduced ion mobility array": np.array([1.125, 1.25]),
        }
        for intensity in profile
    ]
    hills = {
        "hills_idx_array": [8, 9] * len(spectra),
        "scan_idx_array": np.repeat(np.arange(len(spectra)), 2),
        "orig_idx_array": [0, 1] * len(spectra),
    }
    args = {"minlh": 2, "nprocs": 1, "hvf": 1.3}

    hills = split_peaks_multi(hills, spectra, args)
    hills = process_hills(hills, spectra, 0.01, 0.05, args)
    assert assign_deterministic_hill_ids(hills, 10) == 14
    assert hills["hills_lengths"] == [11, 16, 13, 40]
    np.testing.assert_array_equal(hills["hills_idx_array_unique"], [11, 12, 13, 10])
    np.testing.assert_array_equal(hills["hills_mz_median"], [512, 512, 512, 510])
    np.testing.assert_array_equal(hills["hills_im_median"], [1.125, 1.125, 1.125, 1.25])
    assert [scans[0] for scans in hills["hills_scan_lists"]] == [0, 11, 27, 0]
    assert [scans[-1] for scans in hills["hills_scan_lists"]] == [10, 26, 39, 39]
