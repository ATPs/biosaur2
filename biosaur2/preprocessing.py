"""Spectrum ingestion and preprocessing for LC-MS and DIA workflows."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import logging
import math
import os
import shutil

import numpy as np

from ._native_backend import get_native_module
from .cutils import centroid_pasef_scan, centroid_pasef_scan_fast
from .output import input_stem
from .schema import (
    MS2_MISSING_CHARGE,
    MS2_MISSING_PRECURSOR_MZ,
    MS2_MISSING_PRECURSOR_MS1,
    MS2_UNRESOLVED_SPECTRUM_REF,
)
from .spectra import extract_scan_number, faims_value, retention_time_seconds
from .raw_ms1 import (
    IncompatibleRawMS1CacheError,
    RawMS1Store,
    RawMS1StoreBuilder,
    load_raw_ms1_cache,
    save_raw_ms1_cache,
)


logger = logging.getLogger(__name__)


@dataclass
class MzMLIngestion:
    spectra: list
    ms1_rows: list
    ms2_rows: list
    ms1_metadata: dict
    raw_ms1_store: object = None


def centroid_pasef_data(data, args, mz_step):
    """Collapse nearby PASEF points within each spectrum."""
    ion_mobility_accuracy = args["paseftol"]
    hill_mz_accuracy = args["htol"]
    use_float64 = args.get("pasef_float64", False)
    for spectrum_index, spectrum in enumerate(data):
        logger.debug("PASEF scans analysis: %d/%d", spectrum_index + 1, len(data))
        if "ignore_ion_mobility" in spectrum:
            continue
        centroid_args = (
            spectrum,
            mz_step,
            hill_mz_accuracy,
            ion_mobility_accuracy,
            args["pasefmini"],
            args["pasefminlh"],
        )
        result = centroid_pasef_scan_fast(*centroid_args) if use_float64 else None
        if result is None:
            result = centroid_pasef_scan(*centroid_args)
        mz, intensity, mobility = result
        spectrum["m/z array"] = np.asarray(mz)
        spectrum["intensity array"] = np.asarray(intensity)
        spectrum["mean inverse reduced ion mobility array"] = np.asarray(mobility)
    data[:] = [spectrum for spectrum in data if len(spectrum["m/z array"])]
    logger.info(
        "Number of MS1 scans after combining ion mobility peaks: %d", len(data)
    )
    return data


def process_profile(data):
    """Centroid a simple profile trace using the historical peak rule."""
    result = []
    for spectrum in data:
        output_mz = []
        output_intensity = []
        output_mobility = []
        best_mz = best_intensity = best_mobility = 0
        previous_mz = previous_intensity = None
        for mz, intensity, mobility in zip(
            spectrum["m/z array"],
            spectrum["intensity array"],
            spectrum["mean inverse reduced ion mobility array"],
        ):
            if previous_mz is None:
                best_mz, best_intensity, best_mobility = mz, intensity, mobility
            elif mz - previous_mz > 0.05 or (
                best_intensity > previous_intensity
                and intensity > previous_intensity
            ):
                output_mz.append(best_mz)
                output_intensity.append(best_intensity)
                output_mobility.append(best_mobility)
                best_mz, best_intensity, best_mobility = mz, intensity, mobility
            elif intensity > best_intensity:
                best_mz, best_intensity, best_mobility = mz, intensity, mobility
            previous_mz, previous_intensity = mz, intensity
        if previous_mz is not None:
            output_mz.append(best_mz)
            output_intensity.append(best_intensity)
            output_mobility.append(best_mobility)
        spectrum["m/z array"] = np.asarray(output_mz)
        spectrum["intensity array"] = np.asarray(output_intensity)
        spectrum["mean inverse reduced ion mobility array"] = np.asarray(
            output_mobility
        )
        result.append(spectrum)
    return result


def process_tof(data):
    """Apply the historical experimental TOF intensity filtering."""
    from .utils import calibrate_mass

    thresholds = {}
    samples = defaultdict(list)
    for spectrum_index, spectrum in enumerate(data[:25]):
        bins = spectrum["m/z array"] // 50
        for mz_bin in set(bins):
            if mz_bin in thresholds:
                continue
            values = np.log10(spectrum["intensity array"][bins == mz_bin])
            samples[mz_bin].extend(values)
            if len(samples[mz_bin]) > 150:
                values = np.asarray(samples[mz_bin])
                shift, sigma, covariance = calibrate_mass(
                    0.05, values.min(), values.max(), values
                )
                logger.debug(
                    "TOF calibration bin %s: shift=%s sigma=%s covariance=%s",
                    mz_bin,
                    shift,
                    sigma,
                    covariance,
                )
                thresholds[mz_bin] = 10 ** (shift + 2 * sigma)

    for spectrum in data:
        bins = spectrum["m/z array"] // 50
        keep = spectrum["intensity array"] > np.asarray(
            [thresholds.get(value, 150) for value in bins]
        )
        for key in (
            "m/z array",
            "intensity array",
            "mean inverse reduced ion mobility array",
        ):
            spectrum[key] = spectrum[key][keep]
    return [spectrum for spectrum in data if len(spectrum["m/z array"])]


def _filter_and_sort_spectrum(spectrum, min_intensity, min_mz, max_mz):
    keep = (
        (spectrum["intensity array"] >= min_intensity)
        & (spectrum["m/z array"] >= min_mz)
        & (spectrum["m/z array"] <= max_mz)
    )
    for key in (
        "m/z array",
        "intensity array",
        "mean inverse reduced ion mobility array",
    ):
        spectrum[key] = spectrum[key][keep]
    order = np.argsort(spectrum["m/z array"])
    for key in (
        "m/z array",
        "intensity array",
        "mean inverse reduced ion mobility array",
    ):
        spectrum[key] = spectrum[key][order]


def _merge_spectra(buffer):
    merged = {
        key: np.concatenate([spectrum[key] for spectrum in buffer])
        for key in (
            "m/z array",
            "intensity array",
            "mean inverse reduced ion mobility array",
        )
    }
    merged.update({key: value for key, value in buffer[0].items() if key not in merged})
    return merged


def _scan_info(spectrum):
    scans = spectrum.get("scanList", {}).get("scan", [])
    return scans[0] if scans else {}


def _finite_float(value, positive=False):
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or (positive and numeric <= 0):
        return None
    return numeric


def _nullable_int(value, minimum=-32768, maximum=32767):
    numeric = _finite_float(value)
    if numeric is None or not numeric.is_integer():
        return None
    numeric = int(numeric)
    if numeric < minimum or numeric > maximum:
        return None
    return numeric


def _as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _ms2_faims_value(spectrum):
    value = faims_value(spectrum)
    if value is not None:
        return value
    return _finite_float(_scan_info(spectrum).get("FAIMS compensation voltage"))


def _ms2_ion_mobility(spectrum, selected_ion):
    for source in (selected_ion or {}, _scan_info(spectrum), spectrum):
        value = _finite_float(source.get("inverse reduced ion mobility"))
        if value is not None:
            return value
    return None


def _ms2_rt_seconds(spectrum, args):
    scan_info = _scan_info(spectrum)
    value = scan_info.get("scan start time")
    if value is None:
        return None
    return retention_time_seconds(value, args.get("input_rt_unit", "seconds"))


def _append_ms2_rows(rows, spectrum, ms2_index, spectrum_index, preceding_ms1, args):
    precursor_list = spectrum.get("precursorList", {}).get("precursor")
    precursors = _as_list(precursor_list) or [None]
    event_id = len(rows)
    native_id = spectrum.get("id")
    for precursor in precursors:
        precursor = precursor or {}
        selected_list = precursor.get("selectedIonList", {}).get("selectedIon")
        selected_ions = _as_list(selected_list) or [None]
        isolation = precursor.get("isolationWindow", {})
        isolation_target = _finite_float(
            isolation.get("isolation window target m/z"), positive=True
        )
        for selected_ion in selected_ions:
            selected_ion = selected_ion or {}
            selected_mz = _finite_float(
                selected_ion.get("selected ion m/z"), positive=True
            )
            precursor_mz = selected_mz
            precursor_mz_source = "selected_ion" if selected_mz is not None else None
            if precursor_mz is None and isolation_target is not None:
                precursor_mz = isolation_target
                precursor_mz_source = "isolation_target"
            charge = _nullable_int(selected_ion.get("charge state"))
            if charge is None:
                charge = _nullable_int(selected_ion.get("possible charge state"))
            flags = 0
            if precursor_mz is None:
                flags |= MS2_MISSING_PRECURSOR_MZ
            if charge is None:
                flags |= MS2_MISSING_CHARGE
            rows.append(
                {
                    "run_id": input_stem(args["file"]),
                    "ms2_event_id": event_id,
                    "ms2_index": ms2_index,
                    "spectrum_index": spectrum_index,
                    "native_id": native_id,
                    "native_scan_number": extract_scan_number(spectrum),
                    "rt_sec": _ms2_rt_seconds(spectrum, args),
                    "precursor_ms1_index": None,
                    "precursor_resolution": None,
                    "selected_ion_mz": selected_mz,
                    "isolation_target_mz": isolation_target,
                    "isolation_lower_offset": _finite_float(
                        isolation.get("isolation window lower offset")
                    ),
                    "isolation_upper_offset": _finite_float(
                        isolation.get("isolation window upper offset")
                    ),
                    "precursor_mz": precursor_mz,
                    "precursor_mz_source": precursor_mz_source,
                    "charge": charge,
                    "selected_ion_intensity": _finite_float(
                        selected_ion.get("peak intensity")
                    ),
                    "faims_cv": _ms2_faims_value(spectrum),
                    "ion_mobility": _ms2_ion_mobility(spectrum, selected_ion),
                    "metadata_flags": flags,
                    "_spectrum_ref": precursor.get("spectrumRef"),
                    "_preceding_ms1_index": preceding_ms1,
                }
            )
            event_id += 1


def _resolve_ms2_precursors(rows, ms1_by_native_id):
    for row in rows:
        spectrum_ref = row.pop("_spectrum_ref")
        preceding_ms1 = row.pop("_preceding_ms1_index")
        exact_index = ms1_by_native_id.get(spectrum_ref)
        if spectrum_ref is not None and exact_index is not None:
            row["precursor_ms1_index"] = exact_index
            row["precursor_resolution"] = "spectrum_ref"
            continue
        if spectrum_ref is not None:
            row["metadata_flags"] |= MS2_UNRESOLVED_SPECTRUM_REF
        if preceding_ms1 is None:
            row["metadata_flags"] |= MS2_MISSING_PRECURSOR_MS1
            continue
        row["precursor_ms1_index"] = preceding_ms1
        row["precursor_resolution"] = "preceding_ms1"


def _can_use_native_mzml_reader(path, iter_fn, expected_qualname):
    return (
        get_native_module() is not None
        and isinstance(path, (str, os.PathLike))
        and os.path.isfile(path)
        and getattr(iter_fn, "__module__", None) == "biosaur2.utils"
        and getattr(iter_fn, "__qualname__", None) == expected_qualname
    )


def _ingest_mzml_native(args, *, collect_ms1, collect_ms2, collect_raw_ms1, raw_dtype):
    from . import utils

    native = get_native_module()
    workers = max(1, int(args.get("nprocs", 1) or 1))
    combine_every = args["combine_every"]
    payload = native.ingest_mzml_native(
        str(args["file"]),
        input_stem(args["file"]),
        bool(collect_ms1),
        bool(collect_ms2),
        bool(collect_raw_ms1),
        float(args["mini"]),
        float(args["minmz"]),
        float(args["maxmz"]),
        args.get("rt_min_sec"),
        args.get("rt_max_sec"),
        str(args.get("input_rt_unit", "seconds")),
        str(np.dtype(raw_dtype)) == "float32",
        workers,
    )

    mismatch = payload["scan_id_mismatch"]
    if mismatch is not None and not utils._SCAN_ID_MISMATCH_WARNED:
        utils.logger.warning(
            "Mismatch between spectrum id scan= value (%d) and index+1 (%d). "
            "Using scan= value for scan_id/scanApex.",
            mismatch[0],
            mismatch[1],
        )
        utils._SCAN_ID_MISMATCH_WARNED = True

    raw_dict = payload["raw"]
    raw_store = (
        None
        if raw_dict is None
        else RawMS1Store(
            offsets=raw_dict["offsets"],
            mz=raw_dict["mz"],
            intensity=raw_dict["intensity"],
            source_scan_index=raw_dict["source_scan_index"],
            scan_number=raw_dict["scan_number"],
            rt_sec=raw_dict["rt_sec"],
            faims_cv=raw_dict["faims_cv"],
        )
    )

    det = payload["det"]
    det_offsets = det["offsets"]
    det_mz = det["mz"]
    det_int = det["intensity"]
    det_im = det["im"]
    det_has_im = det["has_im"]
    det_scan_index = det["scan_index"]
    det_scan_number = det["scan_number"]
    det_rt_sec = det["rt_sec"]
    det_faims_cv = det["faims_cv"]
    n_det = int(det_scan_index.size)

    shared_zeros = None
    if det_im is None and n_det > 0:
        max_len = int(np.max(np.diff(det_offsets)))
        shared_zeros = np.zeros(max_len, dtype=np.float64)
        shared_zeros.setflags(write=False)

    spectra = []
    for i in range(n_det):
        s = int(det_offsets[i])
        e = int(det_offsets[i + 1])
        scan_num = int(det_scan_number[i])
        faims_val = float(det_faims_cv[i])
        spec = {
            "m/z array": det_mz[s:e],
            "intensity array": det_int[s:e],
            "scan_index": int(det_scan_index[i]),
            "scan_number": scan_num,
            "scan_id": scan_num,
            "rt_sec": float(det_rt_sec[i]),
        }
        if det_im is None:
            spec["ignore_ion_mobility"] = True
            spec["mean inverse reduced ion mobility array"] = shared_zeros[: e - s]
        else:
            if not bool(det_has_im[i]):
                spec["ignore_ion_mobility"] = True
            spec["mean inverse reduced ion mobility array"] = det_im[s:e]
        if math.isfinite(faims_val):
            spec["FAIMS compensation voltage"] = faims_val
        spectra.append(spec)

    skipped = int(payload["skipped"])
    if combine_every > 1:
        merged_data = []
        buffer = []
        for spec in spectra:
            buffer.append(spec)
            if len(buffer) == combine_every:
                merged = _merge_spectra(buffer)
                if len(merged["m/z array"]):
                    merged_data.append(merged)
                else:
                    skipped += 1
                buffer = []
        if buffer:
            logger.info("Combining %s leftover MS1 scans.", len(buffer))
            merged = _merge_spectra(buffer)
            if len(merged["m/z array"]):
                merged_data.append(merged)
            else:
                skipped += 1
        spectra = merged_data

    ms1 = payload["ms1"]
    ms1_rows = []
    ms1_metadata = {}
    if collect_ms1 or collect_ms2:
        m_idx = ms1["scan_index"]
        m_num = ms1["scan_number"]
        m_rt = ms1["rt_sec"]
        m_tot = ms1["total_intensity"]
        m_faims = ms1["faims_cv"]
        for i in range(int(m_idx.size)):
            idx_val = int(m_idx[i])
            rt_val = float(m_rt[i])
            f_val = float(m_faims[i])
            f_opt = f_val if math.isfinite(f_val) else None
            if collect_ms2:
                ms1_metadata[idx_val] = {
                    "rt_sec": rt_val,
                    "faims_cv": f_opt,
                }
            if collect_ms1:
                ms1_rows.append(
                    {
                        "scan_index": idx_val,
                        "scan_number": int(m_num[i]),
                        "rt_sec": rt_val,
                        "total_intensity": float(m_tot[i]),
                        "faims_cv": f_opt,
                        "ion_mobility_1_over_k0": None,
                    }
                )

    source_count = int(payload["source_count"])
    ms2_rows = payload["ms2_rows"]
    return spectra, ms1_rows, ms2_rows, ms1_metadata, raw_store, source_count, skipped


def ingest_mzml(args):
    """Read source spectra once and return MS1 data plus optional sidecars."""
    from . import utils

    combine_every = args["combine_every"]
    if not isinstance(combine_every, int) or combine_every <= 0:
        raise ValueError("combine_every must be a positive integer")
    if combine_every > 1:
        logger.info("Combining every %s MS1 scans.", combine_every)

    collect_ms1 = (
        bool(args.get("write_ms1"))
        or args.get("feature_mode") == "hybrid"
    )
    # Hybrid association needs MS2 metadata internally even though --write-ms2
    # remains a legacy diagnostic output option.
    collect_ms2 = bool(args.get("write_ms2")) or args.get("feature_mode") == "hybrid"
    collect_raw_ms1 = (
        args.get("feature_mode") == "hybrid" or bool(args.get("_collect_raw_ms1"))
    )
    raw_dtype = str(args.get("raw_ms1_intensity_dtype", "float64"))
    if raw_dtype not in ("float64", "float32"):
        raise ValueError("raw_ms1_intensity_dtype must be 'float64' or 'float32'")

    iter_fn = (
        utils.iter_ms1_and_ms2_metadata if collect_ms2 else utils.iter_ms1_spectra
    )
    expected_name = (
        "iter_ms1_and_ms2_metadata" if collect_ms2 else "iter_ms1_spectra"
    )

    used_native = False
    if _can_use_native_mzml_reader(args["file"], iter_fn, expected_name):
        try:
            (
                data,
                ms1_rows,
                ms2_rows,
                ms1_metadata,
                raw_store,
                source_count,
                skipped,
            ) = _ingest_mzml_native(
                args,
                collect_ms1=collect_ms1,
                collect_ms2=collect_ms2,
                collect_raw_ms1=collect_raw_ms1,
                raw_dtype=raw_dtype,
            )
            used_native = True
        except NotImplementedError as exc:
            logger.debug(
                "Falling back to Pyteomics mzML reader for %s (%s)",
                args["file"],
                exc,
            )

    if not used_native:
        iterator = iter_fn(args["file"])
        data = []
        ms1_rows = []
        ms2_rows = []
        buffer = []
        skipped = 0
        source_count = 0
        ms2_count = 0
        preceding_ms1 = None
        ms1_by_native_id = {}
        ms1_scan_ids = set()
        ms1_metadata = {}
        rt_min = args.get("rt_min_sec")
        rt_max = args.get("rt_max_sec")
        rt_bounded = rt_min is not None or rt_max is not None
        rt_min = -math.inf if rt_min is None else rt_min
        rt_max = math.inf if rt_max is None else rt_max
        raw_builder = (
            RawMS1StoreBuilder(intensity_dtype=raw_dtype)
            if collect_raw_ms1
            else None
        )

        for spectrum_index, spectrum in enumerate(iterator):
            ms_level = spectrum.get("ms level")
            if ms_level == 2 and collect_ms2:
                _append_ms2_rows(
                    ms2_rows,
                    spectrum,
                    ms2_count,
                    spectrum_index,
                    preceding_ms1,
                    args,
                )
                ms2_count += 1
                continue
            if ms_level != 1:
                continue

            # Record source positions before filtering so MS2 precursor links stay stable.
            fallback_index = source_count
            source_count += 1
            preceding_ms1 = fallback_index
            native_id = spectrum.get("id")
            if native_id is not None:
                ms1_by_native_id[str(native_id)] = fallback_index
            scan_info = _scan_info(spectrum)
            rt_sec = retention_time_seconds(
                scan_info["scan start time"], args.get("input_rt_unit", "seconds")
            )
            in_rt_window = not rt_bounded or rt_min <= rt_sec <= rt_max
            if not in_rt_window and raw_builder is None:
                continue
            scan_number = utils._extract_ms1_scan_id(spectrum, fallback_index)
            spectrum_faims = faims_value(spectrum)
            if raw_builder is not None:
                raw_builder.append(
                    spectrum["m/z array"],
                    spectrum["intensity array"],
                    source_scan_index=fallback_index,
                    scan_number=scan_number,
                    rt_sec=rt_sec,
                    faims_cv=spectrum_faims,
                )
            if not in_rt_window:
                continue
            if collect_ms2:
                ms1_metadata[fallback_index] = {
                    "rt_sec": rt_sec,
                    "faims_cv": spectrum_faims,
                }
            if collect_ms1:
                if scan_number in ms1_scan_ids:
                    raise ValueError(
                        "Duplicate canonical MS1 scan_id %d" % scan_number
                    )
                ms1_scan_ids.add(scan_number)
                ms1_rows.append(
                    {
                        "scan_index": fallback_index,
                        "scan_number": scan_number,
                        "rt_sec": rt_sec,
                        "total_intensity": float(
                            spectrum.get(
                                "total ion current",
                                np.sum(spectrum.get("intensity array", [])),
                            )
                        ),
                        "faims_cv": spectrum_faims,
                        "ion_mobility_1_over_k0": None,
                    }
                )
            spectrum["scan_index"] = fallback_index
            spectrum["scan_number"] = scan_number
            spectrum["scan_id"] = scan_number
            spectrum["rt_sec"] = rt_sec
            if "mean inverse reduced ion mobility array" not in spectrum:
                spectrum["ignore_ion_mobility"] = True
                spectrum["mean inverse reduced ion mobility array"] = np.zeros(
                    len(spectrum["m/z array"])
                )
            _filter_and_sort_spectrum(
                spectrum, args["mini"], args["minmz"], args["maxmz"]
            )
            if combine_every == 1:
                if len(spectrum["m/z array"]):
                    data.append(spectrum)
                else:
                    skipped += 1
                continue
            buffer.append(spectrum)
            if len(buffer) == combine_every:
                merged = _merge_spectra(buffer)
                if len(merged["m/z array"]):
                    data.append(merged)
                else:
                    skipped += 1
                buffer = []
        if buffer:
            logger.info("Combining %s leftover MS1 scans.", len(buffer))
            merged = _merge_spectra(buffer)
            if len(merged["m/z array"]):
                data.append(merged)
            else:
                skipped += 1

        if collect_ms2:
            _resolve_ms2_precursors(ms2_rows, ms1_by_native_id)
            if rt_bounded:
                ms2_rows = [
                    row for row in ms2_rows
                    if row["rt_sec"] is not None and rt_min <= row["rt_sec"] <= rt_max
                ]
        raw_store = None if raw_builder is None else raw_builder.finalize()

    logger.info("Number of MS1 scans: %d", len(data))
    logger.info("Number of skipped MS1 scans: %d", skipped)
    if source_count == 0 or not data:
        raise ValueError("No usable MS1 scans remain after input filtering.")
    raw_cache = args.get("raw_ms1_cache_dir")
    if raw_store is not None and raw_cache:
        from pathlib import Path

        cache_path = Path(raw_cache)
        if cache_path.exists():
            try:
                cached = load_raw_ms1_cache(
                    cache_path,
                    args["file"],
                    mmap=True,
                    expected_intensity_dtype=raw_dtype,
                )
            except IncompatibleRawMS1CacheError:
                if cache_path.is_symlink() or cache_path.is_file():
                    cache_path.unlink()
                else:
                    shutil.rmtree(cache_path)
                save_raw_ms1_cache(raw_store, cache_path, args["file"])
                cached = load_raw_ms1_cache(
                    cache_path,
                    args["file"],
                    mmap=True,
                    expected_intensity_dtype=raw_dtype,
                )
                logger.info(
                    "Replaced incompatible raw MS1 cache: %s", cache_path
                )
            if (
                cached.scan_count != raw_store.scan_count
                or cached.point_count != raw_store.point_count
            ):
                raise ValueError("existing raw MS1 cache does not match current ingestion")
            raw_store = cached
            logger.info("Validated and mapped existing raw MS1 cache: %s", cache_path)
        else:
            save_raw_ms1_cache(raw_store, cache_path, args["file"])
            raw_store = load_raw_ms1_cache(
                cache_path,
                args["file"],
                mmap=True,
                expected_intensity_dtype=raw_dtype,
            )
            logger.info(
                "Published raw MS1 cache: %s (%d scans, %d points, %d bytes in arrays)",
                cache_path,
                raw_store.scan_count,
                raw_store.point_count,
                raw_store.memory_bytes,
            )
    return MzMLIngestion(
        data,
        ms1_rows,
        ms2_rows,
        ms1_metadata,
        raw_store,
    )


def process_mzml(args):
    """Compatibility wrapper returning the historical MS1 spectrum list."""
    return ingest_mzml(args).spectra


def collect_mzml_metadata(args):
    """Return lightweight MS1/MS2 metadata for standalone rescue."""

    from .utils import _extract_ms1_scan_id, iter_spectrum_metadata

    ms1_rows = []
    ms2_rows = []
    ms1_by_native_id = {}
    preceding_ms1 = None
    ms1_count = 0
    ms2_count = 0
    for spectrum_index, spectrum in enumerate(iter_spectrum_metadata(args["file"])):
        if spectrum.get("ms level") == 2:
            _append_ms2_rows(
                ms2_rows, spectrum, ms2_count, spectrum_index, preceding_ms1, args
            )
            ms2_count += 1
            continue
        if spectrum.get("ms level") != 1:
            continue
        scan_info = _scan_info(spectrum)
        rt_sec = retention_time_seconds(
            scan_info["scan start time"], args.get("input_rt_unit", "seconds")
        )
        scan_number = _extract_ms1_scan_id(spectrum, ms1_count)
        native_id = spectrum.get("id")
        if native_id is not None:
            ms1_by_native_id[str(native_id)] = ms1_count
        ms1_rows.append(
            {
                "scan_index": ms1_count,
                "scan_number": scan_number,
                "rt_sec": rt_sec,
                "faims_cv": faims_value(spectrum),
            }
        )
        preceding_ms1 = ms1_count
        ms1_count += 1
    _resolve_ms2_precursors(ms2_rows, ms1_by_native_id)
    return ms1_rows, ms2_rows


def process_mzml_dia(args):
    """Read and minimally filter MS2 spectra for experimental DIA modes."""
    from .utils import iter_all_spectra

    data = []
    skipped = 0
    ms1_scans = 0
    ms2_scans = 0
    for spectrum in iter_all_spectra(args["file"]):
        if spectrum["ms level"] == 1:
            ms1_scans += 1
            continue
        if spectrum["ms level"] != 2:
            continue
        ms2_scans += 1
        if "mean inverse reduced ion mobility array" not in spectrum:
            spectrum["ignore_ion_mobility"] = True
            spectrum["mean inverse reduced ion mobility array"] = np.zeros(
                len(spectrum["m/z array"])
            )
        _filter_and_sort_spectrum(spectrum, 0, 1, 1e6)
        if len(spectrum["m/z array"]):
            data.append(spectrum)
        else:
            skipped += 1
    logger.info("Number of MS2 scans: %d", len(data))
    logger.info("Number of skipped MS2 scans: %d", skipped)
    return data, ms1_scans, ms2_scans
