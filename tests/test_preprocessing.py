import pytest
import numpy as np
from pyteomics.auxiliary import unitfloat

from biosaur2 import preprocessing, utils


def test_no_ms1_input_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(utils, "iter_ms1_spectra", lambda _path: iter(()))
    with pytest.raises(ValueError, match="No usable MS1"):
        preprocessing.process_mzml(
            {
                "file": "empty.mzML",
                "combine_every": 1,
                "mini": 1,
                "minmz": 350,
                "maxmz": 1500,
            }
        )


def test_unknown_raw_mobility_is_not_relabelled_as_inverse_k0(monkeypatch):
    spectrum = {
        "id": "scan=9",
        "ms level": 1,
        "scanList": {"scan": [{"scan start time": 2.0}]},
        "m/z array": np.asarray([500.0]),
        "intensity array": np.asarray([10.0]),
        "raw ion mobility array": np.asarray([7.5]),
    }
    monkeypatch.setattr(utils, "iter_ms1_spectra", lambda _path: iter([spectrum]))
    result = preprocessing.process_mzml(
        {
            "file": "one.mzML",
            "combine_every": 1,
            "mini": 1,
            "minmz": 350,
            "maxmz": 1500,
        }
    )
    assert result[0]["ignore_ion_mobility"] is True
    np.testing.assert_array_equal(
        result[0]["mean inverse reduced ion mobility array"], [0.0]
    )


def test_mzml_rt_window_filters_in_seconds_and_preserves_source_indices(monkeypatch):
    def spectrum(scan, level, rt, unit="second"):
        return {
            "id": f"scan={scan}",
            "ms level": level,
            "scanList": {"scan": [{"scan start time": unitfloat(rt, unit)}]},
            "m/z array": np.asarray([500.0]),
            "intensity array": np.asarray([10.0]),
        }

    spectra = [
        spectrum(10, 1, 59),
        spectrum(11, 2, 59),
        spectrum(12, 2, 1, "minute"),
        spectrum(13, 1, 1, "minute"),
        spectrum(14, 1, 121),
        spectrum(15, 1, 2, "minute"),
        spectrum(16, 2, 120),
        {"id": "scan=17", "ms level": 2},
    ]
    monkeypatch.setattr(
        utils, "iter_ms1_and_ms2_metadata", lambda _path: iter(spectra)
    )
    result = preprocessing.ingest_mzml({
        "file": "run.mzML",
        "combine_every": 1,
        "mini": 1,
        "minmz": 350,
        "maxmz": 1500,
        "write_ms1": True,
        "write_ms2": True,
        "rt_min_sec": 60.0,
        "rt_max_sec": 120.0,
    })

    assert [scan["scan_number"] for scan in result.spectra] == [13, 15]
    assert [row["scan_index"] for row in result.ms1_rows] == [1, 3]
    assert [row["ms2_event_id"] for row in result.ms2_rows] == [1, 2]
    assert [row["precursor_ms1_index"] for row in result.ms2_rows] == [0, 3]


@pytest.mark.parametrize("enabled, expected", [(False, 10.0), (True, 20.0)])
def test_pasef_float64_requires_opt_in(monkeypatch, enabled, expected):
    spectrum = {
        "m/z array": np.array([500.0]),
        "intensity array": np.array([10.0]),
        "mean inverse reduced ion mobility array": np.array([1.0]),
    }
    monkeypatch.setattr(
        preprocessing, "centroid_pasef_scan_fast",
        lambda *_args: (np.array([500.0]), np.array([20.0]), np.array([1.0])),
    )
    args = {"paseftol": 0.05, "htol": 8.0, "pasefmini": 1.0, "pasefminlh": 1}
    if enabled:
        args["pasef_float64"] = True
    result = preprocessing.centroid_pasef_data([spectrum], args, 0.004)
    np.testing.assert_array_equal(result[0]["intensity array"], [expected])
