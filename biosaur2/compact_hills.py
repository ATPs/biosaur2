"""Compact CSR-backed dict representation of processed hills."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np


class _CSRSliceView(Sequence):
    """Sequence view presenting per-hill Python lists from flat CSR NumPy arrays."""

    __slots__ = ("_offsets", "_values", "_len")

    def __init__(self, offsets: np.ndarray, values: np.ndarray):
        self._offsets = offsets
        self._values = values
        self._len = max(0, int(offsets.size) - 1)

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._len))]
        idx = int(index)
        if idx < 0:
            idx += self._len
        if idx < 0 or idx >= self._len:
            raise IndexError(idx)
        start = int(self._offsets[idx])
        end = int(self._offsets[idx + 1])
        return self._values[start:end].tolist()

    def __iter__(self):
        offsets = self._offsets
        values = self._values
        for i in range(self._len):
            yield values[int(offsets[i]) : int(offsets[i + 1])].tolist()


class _CSRSetView(Sequence):
    """Sequence view presenting per-hill Python sets from flat CSR scan arrays."""

    __slots__ = ("_offsets", "_scans", "_len")

    def __init__(self, offsets: np.ndarray, scans: np.ndarray):
        self._offsets = offsets
        self._scans = scans
        self._len = max(0, int(offsets.size) - 1)

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._len))]
        idx = int(index)
        if idx < 0:
            idx += self._len
        if idx < 0 or idx >= self._len:
            raise IndexError(idx)
        start = int(self._offsets[idx])
        end = int(self._offsets[idx + 1])
        return set(self._scans[start:end].tolist())


def compact_hills_from_native(payload: dict) -> dict:
    """Wrap raw CSR NumPy arrays returned by `detect_and_process_hills_native`.

    Returns a plain `dict` (not a subclass) so Cython `dict`-typed helpers accept
    it directly without allocating millions of boxed Python lists or sets.
    """
    offsets = payload["_csr_offsets"]
    scans = payload["_csr_scans"]
    mz = payload["_csr_mz"]
    intensity = payload["_csr_intensity"]

    hills = dict(payload)
    hills["hills_scan_lists"] = _CSRSliceView(offsets, scans)
    hills["hills_scan_sets"] = _CSRSetView(offsets, scans)
    hills["hills_intensity_array"] = _CSRSliceView(offsets, intensity)
    hills["tmp_mz_array"] = _CSRSliceView(offsets, mz)
    return hills


def ensure_legacy_fast_dicts(hills: dict) -> None:
    """Materialize Python bin-lookup dicts on demand for Cython fallback paths."""
    if "hills_idict" not in hills:
        hills["hills_idict"] = [None] * len(hills["hills_idx_array_unique"])
    if "hills_mz_median_fast_dict" not in hills and "_mz_bin_offsets" in hills:
        fast = defaultdict(list)
        min_b = int(hills["_mz_bin_min"])
        offsets = hills["_mz_bin_offsets"]
        bin_hills = hills["_mz_bin_hills"]
        scan_first = hills["_csr_scan_first"]
        scan_last = hills["_csr_scan_last"]
        n_bins = int(offsets.size) - 1
        for b in range(n_bins):
            s = int(offsets[b])
            e = int(offsets[b + 1])
            if s == e:
                continue
            fast[min_b + b] = [
                (int(h), int(scan_first[h]), int(scan_last[h]))
                for h in bin_hills[s:e]
            ]
        hills["hills_mz_median_fast_dict"] = fast
    if "hills_im_median_fast_dict" not in hills and "_im_bin_offsets" in hills:
        fast_im = defaultdict(set)
        min_b = int(hills["_im_bin_min"])
        offsets = hills["_im_bin_offsets"]
        bin_hills = hills["_im_bin_hills"]
        n_bins = int(offsets.size) - 1
        for b in range(n_bins):
            s = int(offsets[b])
            e = int(offsets[b + 1])
            if s == e:
                continue
            fast_im[min_b + b] = set(bin_hills[s:e].tolist())
        hills["hills_im_median_fast_dict"] = fast_im


def has_csr_hills(hills: dict) -> bool:
    """Return True if `hills` carries flat CSR backing arrays."""
    return (
        isinstance(hills, dict)
        and "_csr_offsets" in hills
        and "_csr_scans" in hills
        and "_csr_mz" in hills
        and "_csr_intensity" in hills
    )


def has_csr_bin_index(hills: dict) -> bool:
    return (
        has_csr_hills(hills)
        and "_mz_bin_offsets" in hills
        and "_mz_bin_hills" in hills
        and "_csr_scan_first" in hills
        and "_csr_scan_last" in hills
    )


def ensure_csr_hills(hills: dict) -> dict:
    """Return CSR point arrays for any hills_dict (zero-copy if already CSR-backed)."""
    if has_csr_hills(hills):
        return {
            "offsets": hills["_csr_offsets"],
            "scans": hills["_csr_scans"],
            "mz": hills["_csr_mz"],
            "intensity": hills["_csr_intensity"],
            "scan_first": hills["_csr_scan_first"],
            "scan_last": hills["_csr_scan_last"],
        }
    scan_lists = hills["hills_scan_lists"]
    int_lists = hills["hills_intensity_array"]
    mz_lists = hills.get("tmp_mz_array")
    count = len(scan_lists)
    lengths = np.fromiter((len(s) for s in scan_lists), dtype=np.int64, count=count)
    offsets = np.empty(count + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    total = int(offsets[-1])
    scans = np.empty(total, dtype=np.int32)
    intensity = np.empty(total, dtype=np.float64)
    mz = np.empty(total, dtype=np.float64)
    scan_first = np.empty(count, dtype=np.int32)
    scan_last = np.empty(count, dtype=np.int32)
    mz_medians = hills["hills_mz_median"]
    for i in range(count):
        s = int(offsets[i])
        e = int(offsets[i + 1])
        if s == e:
            scan_first[i] = 0
            scan_last[i] = 0
            continue
        sc = scan_lists[i]
        scans[s:e] = sc
        scan_first[i] = int(sc[0])
        scan_last[i] = int(sc[-1])
        intensity[s:e] = int_lists[i]
        if mz_lists is not None:
            mz[s:e] = mz_lists[i]
        else:
            mz[s:e] = float(mz_medians[i])
    return {
        "offsets": offsets,
        "scans": scans,
        "mz": mz,
        "intensity": intensity,
        "scan_first": scan_first,
        "scan_last": scan_last,
    }
