"""Compact one-read raw MS1 storage and bounded local trace extraction."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Optional

import numpy as np

from .cutils import extract_traces_values
from ._native_backend import backend_fingerprint, get_native_module


RAW_MS1_CACHE_VERSION = 3
_CACHE_ARRAYS = (
    "offsets",
    "mz",
    "intensity",
    "source_scan_index",
    "scan_number",
    "rt_sec",
    "faims_cv",
)


class IncompatibleRawMS1CacheError(ValueError):
    """Raised when a cache uses an older raw-MS1 representation."""


def source_fingerprint(path, *, block_bytes=1024 * 1024):
    """Return a bounded content/stat fingerprint for cache invalidation."""

    source = Path(path).resolve()
    stat = source.stat()
    digest = hashlib.sha256()
    digest.update(str(stat.st_size).encode("ascii"))
    with source.open("rb") as handle:
        digest.update(handle.read(block_bytes))
        if stat.st_size > block_bytes:
            handle.seek(max(0, stat.st_size - block_bytes))
            digest.update(handle.read(block_bytes))
    return {
        "resolved_path": str(source),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "edge_sha256": digest.hexdigest(),
    }


@dataclass(frozen=True)
class ExtractedTrace:
    scan_index: np.ndarray
    scan_number: np.ndarray
    rt_sec: np.ndarray
    intensity: np.ndarray
    observed_mz: np.ndarray
    point_present: np.ndarray
    target_mz: float
    ppm: float


def event_position_in_trace(
    trace: ExtractedTrace,
    event_rt_sec: float,
    precursor_ms1_index: Optional[int],
) -> int:
    """Locate an MS2 event on an extracted MS1 grid.

    mzML precursor metadata identifies the actual source survey scan.  Use it
    before an RT-nearest fallback because the survey scan after an MS2 can be
    closer in time than the survey scan that produced the precursor.
    """

    if trace.rt_sec.size == 0:
        raise ValueError("cannot locate an event on an empty trace")
    if precursor_ms1_index is not None:
        exact = np.flatnonzero(
            trace.scan_index == int(precursor_ms1_index)
        )
        if exact.size:
            return int(exact[0])
    return int(np.argmin(np.abs(trace.rt_sec - float(event_rt_sec))))


@dataclass(frozen=True)
class RawMS1Store:
    offsets: np.ndarray
    mz: np.ndarray
    intensity: np.ndarray
    source_scan_index: np.ndarray
    scan_number: np.ndarray
    rt_sec: np.ndarray
    faims_cv: np.ndarray

    @property
    def scan_count(self):
        return int(self.rt_sec.size)

    @property
    def point_count(self):
        return int(self.mz.size)

    @property
    def memory_bytes(self):
        return int(
            sum(
                value.nbytes
                for value in (
                    self.offsets,
                    self.mz,
                    self.intensity,
                    self.source_scan_index,
                    self.scan_number,
                    self.rt_sec,
                    self.faims_cv,
                )
            )
        )

    def scan(self, local_index: int):
        start = int(self.offsets[local_index])
        end = int(self.offsets[local_index + 1])
        return self.mz[start:end], self.intensity[start:end]

    @cached_property
    def _rt_is_monotonic(self):
        return bool(np.all(np.diff(self.rt_sec) >= 0.0))

    def select_local_indices(self, rt_start_sec, rt_end_sec, *, faims_cv=None):
        """Select one RT/FAIMS grid without scanning all MS1 RT values."""

        if self._rt_is_monotonic:
            start = int(np.searchsorted(self.rt_sec, rt_start_sec, side="left"))
            end = int(np.searchsorted(self.rt_sec, rt_end_sec, side="right"))
            candidates = np.arange(start, end, dtype=np.int64)
            faims = self.faims_cv[start:end]
            if faims_cv is None:
                keep = np.isnan(faims)
            else:
                keep = np.isfinite(faims) & np.isclose(
                    faims, float(faims_cv), atol=1e-6, rtol=0.0
                )
            return candidates if np.all(keep) else candidates[keep]

        selected = (self.rt_sec >= rt_start_sec) & (self.rt_sec <= rt_end_sec)
        if faims_cv is None:
            selected &= np.isnan(self.faims_cv)
        else:
            selected &= np.isfinite(self.faims_cv) & np.isclose(
                self.faims_cv, float(faims_cv), atol=1e-6, rtol=0.0
            )
        return np.flatnonzero(selected).astype(np.int64, copy=False)

    def detector_spectra(
        self,
        *,
        min_intensity: float,
        min_mz: float,
        max_mz: float,
    ):
        """Materialize ordinary centroid spectra from this immutable store."""

        spectra = []
        max_kept = 0
        raw_items = []
        min_i = float(min_intensity)
        min_m = float(min_mz)
        max_m = float(max_mz)
        for local_index in range(self.scan_count):
            mz, intensity = self.scan(local_index)
            keep = (intensity >= min_i) & (mz >= min_m) & (mz <= max_m)
            count = int(np.count_nonzero(keep))
            if count == 0:
                continue
            if count > max_kept:
                max_kept = count
            raw_items.append(
                (
                    local_index,
                    np.asarray(mz[keep], dtype=np.float64),
                    np.asarray(intensity[keep], dtype=np.float64),
                )
            )
        shared_zeros = np.zeros(max_kept, dtype=np.float64)
        shared_zeros.setflags(write=False)
        for local_index, kept_mz, kept_int in raw_items:
            faims_cv = float(self.faims_cv[local_index])
            scan_num = int(self.scan_number[local_index])
            spectrum = {
                "m/z array": kept_mz,
                "intensity array": kept_int,
                "mean inverse reduced ion mobility array": shared_zeros[: kept_mz.size],
                "ignore_ion_mobility": True,
                "scan_index": int(self.source_scan_index[local_index]),
                "scan_number": None if scan_num < 0 else scan_num,
                "scan_id": scan_num,
                "rt_sec": float(self.rt_sec[local_index]),
            }
            if math.isfinite(faims_cv):
                spectrum["FAIMS compensation voltage"] = faims_cv
            spectra.append(spectrum)
        return spectra

    def extract_trace(
        self,
        target_mz: float,
        ppm: float,
        rt_start_sec: float,
        rt_end_sec: float,
        *,
        faims_cv: Optional[float] = None,
    ) -> ExtractedTrace:
        """Extract one zero-filled centroid XIC on the real MS1 scan grid."""

        return self.extract_traces(
            (target_mz,), ppm, rt_start_sec, rt_end_sec, faims_cv=faims_cv
        )[0]

    def extract_traces(
        self,
        target_mzs,
        ppm: float,
        rt_start_sec: float,
        rt_end_sec: float,
        *,
        faims_cv: Optional[float] = None,
    ) -> tuple[ExtractedTrace, ...]:
        """Extract several zero-filled XICs that share one real MS1 scan grid."""

        targets = np.asarray(tuple(target_mzs), dtype=np.float64)
        if targets.ndim != 1 or not targets.size or np.any(~np.isfinite(targets)) or np.any(targets <= 0):
            raise ValueError("target m/z values must be finite and positive")
        if not math.isfinite(ppm) or ppm <= 0:
            raise ValueError("ppm must be finite and positive")
        if rt_end_sec < rt_start_sec:
            raise ValueError("RT end must not precede RT start")
        local_indices = self.select_local_indices(
            rt_start_sec, rt_end_sec, faims_cv=faims_cv
        )
        native = get_native_module()
        if native is not None and self.intensity.dtype in (np.float64, np.float32):
            intensities, observed = native.extract_traces_values_native(
                np.asarray(self.offsets, dtype=np.int64),
                np.asarray(self.mz, dtype=np.float64),
                self.intensity,
                np.asarray(local_indices, dtype=np.int64),
                targets,
                float(ppm),
            )
        else:
            intensities, observed = extract_traces_values(
                np.asarray(self.offsets, dtype=np.int64),
                np.asarray(self.mz, dtype=np.float64),
                np.asarray(self.intensity, dtype=np.float64),
                np.asarray(local_indices, dtype=np.int64),
                targets,
                float(ppm),
            )
        scan_idx_grid = self.source_scan_index[local_indices]
        scan_num_grid = self.scan_number[local_indices]
        rt_sec_grid = self.rt_sec[local_indices]
        return tuple(
            ExtractedTrace(
                scan_index=scan_idx_grid,
                scan_number=scan_num_grid,
                rt_sec=rt_sec_grid,
                intensity=intensities[index],
                observed_mz=observed[index],
                point_present=intensities[index] > 0,
                target_mz=float(target_mz),
                ppm=float(ppm),
            )
            for index, target_mz in enumerate(targets)
        )


class RawMS1StoreBuilder:
    def __init__(self, intensity_dtype=np.float64):
        self.intensity_dtype = np.dtype(intensity_dtype)
        if self.intensity_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
            raise ValueError(
                "raw MS1 intensity dtype must be float64 or float32"
            )
        self.mz = []
        self.intensity = []
        self.source_scan_index = []
        self.scan_number = []
        self.rt_sec = []
        self.faims_cv = []

    def append(
        self,
        mz,
        intensity,
        *,
        source_scan_index: int,
        scan_number: Optional[int],
        rt_sec: float,
        faims_cv: Optional[float],
    ):
        mz_values = np.asarray(mz, dtype=np.float64)
        intensity_values = np.asarray(intensity, dtype=self.intensity_dtype)
        if mz_values.size != intensity_values.size:
            raise ValueError("raw MS1 m/z and intensity arrays have different lengths")
        finite = np.isfinite(mz_values) & np.isfinite(intensity_values)
        mz_values = mz_values[finite]
        intensity_values = intensity_values[finite]
        order = np.argsort(mz_values, kind="stable")
        self.mz.append(mz_values[order])
        self.intensity.append(intensity_values[order])
        self.source_scan_index.append(int(source_scan_index))
        self.scan_number.append(-1 if scan_number is None else int(scan_number))
        self.rt_sec.append(float(rt_sec))
        self.faims_cv.append(np.nan if faims_cv is None else float(faims_cv))

    def finalize(self) -> RawMS1Store:
        lengths = np.asarray([value.size for value in self.mz], dtype=np.int64)
        offsets = np.empty(lengths.size + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        return RawMS1Store(
            offsets=offsets,
            mz=np.concatenate(self.mz) if self.mz else np.empty(0, dtype=np.float64),
            intensity=(
                np.concatenate(self.intensity)
                if self.intensity
                else np.empty(0, dtype=self.intensity_dtype)
            ),
            source_scan_index=np.asarray(self.source_scan_index, dtype=np.int32),
            scan_number=np.asarray(self.scan_number, dtype=np.int64),
            rt_sec=np.asarray(self.rt_sec, dtype=np.float64),
            faims_cv=np.asarray(self.faims_cv, dtype=np.float64),
        )


def save_raw_ms1_cache(store: RawMS1Store, directory, source_path):
    """Atomically publish a directory of mmap-compatible NumPy arrays."""

    target = Path(directory).resolve()
    if target.exists():
        raise FileExistsError("raw MS1 cache already exists: %s" % target)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix="." + target.name + ".tmp-", dir=target.parent)
    )
    try:
        for name in _CACHE_ARRAYS:
            np.save(staging / (name + ".npy"), getattr(store, name), allow_pickle=False)
        manifest = {
            "cache_version": RAW_MS1_CACHE_VERSION,
            "source_fingerprint": source_fingerprint(source_path),
            "native_backend": backend_fingerprint(),
            "scan_count": store.scan_count,
            "point_count": store.point_count,
            "intensity_dtype": str(store.intensity.dtype),
            "arrays": list(_CACHE_ARRAYS),
        }
        with (staging / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def load_raw_ms1_cache(
    directory, source_path, *, mmap=True, expected_intensity_dtype=None
):
    """Load and validate a persisted RawMS1Store, optionally using mmap."""

    cache = Path(directory).resolve()
    with (cache / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("cache_version") != RAW_MS1_CACHE_VERSION:
        raise IncompatibleRawMS1CacheError(
            "unsupported raw MS1 cache version"
        )
    if manifest.get("native_backend") != backend_fingerprint():
        raise IncompatibleRawMS1CacheError("raw MS1 cache backend changed")
    cached_dtype = manifest.get("intensity_dtype", "float64")
    if (
        expected_intensity_dtype is not None
        and str(np.dtype(expected_intensity_dtype)) != str(cached_dtype)
    ):
        raise IncompatibleRawMS1CacheError(
            f"raw MS1 cache intensity dtype mismatch: {cached_dtype} != {expected_intensity_dtype}"
        )
    if manifest.get("arrays") != list(_CACHE_ARRAYS):
        raise ValueError("raw MS1 cache array manifest is incomplete")
    actual = source_fingerprint(source_path)
    if manifest.get("source_fingerprint") != actual:
        raise ValueError("raw MS1 cache source fingerprint does not match")
    arrays = {
        name: np.load(
            cache / (name + ".npy"),
            mmap_mode="r" if mmap else None,
            allow_pickle=False,
        )
        for name in _CACHE_ARRAYS
    }
    store = RawMS1Store(**arrays)
    if (
        store.scan_count != manifest.get("scan_count")
        or store.point_count != manifest.get("point_count")
        or store.offsets.size != store.scan_count + 1
        or (store.offsets.size and int(store.offsets[-1]) != store.point_count)
    ):
        raise ValueError("raw MS1 cache dimensions do not match its manifest")
    return store
