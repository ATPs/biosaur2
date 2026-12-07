"""Tests for the portable Rust/Rayon native backend, --temp-dir, and float32 MS1."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import pytest
from scipy.optimize import nnls

from biosaur2 import _native_backend
from biosaur2.cache_runtime import TempWorkspace
from biosaur2.optimization import nonnegative_deconvolution
from biosaur2.raw_ms1 import RawMS1Store, RawMS1StoreBuilder
from biosaur2.residual import ResidualMS1Ledger


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_MZML = REPO_ROOT / "examples" / "PXD010154_1554451_middle.mzML.gz"


def _run_cli(*args, cwd=None, env_overrides=None):
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "biosaur2.search", *args],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
    )


def test_native_module_loads_and_respects_disable_env():
    native = _native_backend.get_native_module()
    assert native is not None, "Expected compiled biosaur2._native extension"

    script = (
        "import os; "
        "from biosaur2._native_backend import get_native_module; "
        "assert get_native_module() is None"
    )
    env = os.environ.copy()
    env["BIOSAUR2_DISABLE_RUST"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc/self/status check")
def test_scoped_rayon_pool_joins_threads_after_native_calls():
    script = f"""
from pathlib import Path
from biosaur2.thread_runtime import configure_cli_thread_pools
configure_cli_thread_pools()
import numpy as np  # noqa: F401
from biosaur2._native_backend import get_native_module

def thread_count():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("Threads:"):
            return int(line.split()[1])
    raise RuntimeError("Threads line missing")

native = get_native_module()
assert native is not None
assert thread_count() == 1
native.ingest_mzml_native(
    {str(EXAMPLE_MZML)!r},
    "PXD010154_1554451_middle",
    True, True, True,
    1.0, 350.0, 1500.0,
    None, None, "seconds",
    False, 8,
)
assert thread_count() == 1, f"Leaked OS threads: {{thread_count()}}"
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_native_numpress_matches_pynumpress_including_singleton():
    pynumpress = pytest.importorskip("pynumpress")
    native = _native_backend.get_native_module()
    assert native is not None

    # 1-value 12-byte linear edge case: upstream pynumpress fails here, Rust must succeed
    singleton = np.array([400.25], dtype=np.float64)
    enc_single = bytes(pynumpress.encode_linear(singleton, pynumpress.optimal_linear_fixed_point(singleton)))
    assert len(enc_single) == 12
    fixed_point = struct.unpack(">d", enc_single[:8])[0]
    expected_single = struct.unpack("<I", enc_single[8:12])[0] / fixed_point
    dec_single = np.asarray(native.decode_numpress_linear_py(enc_single), dtype=np.float64)
    np.testing.assert_array_equal(dec_single, np.array([expected_single], dtype=np.float64))
    np.testing.assert_allclose(dec_single, singleton, rtol=1e-9, atol=1e-6)

    cases = [
        np.array([400.25, 400.50], dtype=np.float64),
        np.array([400.123456, 401.234567, 512.75, 899.999, 1200.5], dtype=np.float64),
    ]
    for values in cases:
        enc_lin = bytes(pynumpress.encode_linear(values, pynumpress.optimal_linear_fixed_point(values)))
        dec_ref = np.asarray(pynumpress.decode_linear(enc_lin), dtype=np.float64)
        dec_rs = np.asarray(native.decode_numpress_linear_py(enc_lin), dtype=np.float64)
        np.testing.assert_allclose(dec_rs, dec_ref, rtol=0.0, atol=1e-12)

        enc_slof = bytes(pynumpress.encode_slof(values, pynumpress.optimal_slof_fixed_point(values)))
        dec_slof_ref = np.asarray(pynumpress.decode_slof(enc_slof), dtype=np.float64)
        dec_slof_rs = np.asarray(native.decode_numpress_slof_py(enc_slof), dtype=np.float64)
        np.testing.assert_allclose(dec_slof_rs, dec_slof_ref, rtol=0.0, atol=1e-12)

    pic_vals = np.array([1.0, 15.0, 4096.0, 123456.0], dtype=np.float64)
    enc_pic = bytes(pynumpress.encode_pic(pic_vals))
    dec_pic_ref = np.asarray(pynumpress.decode_pic(enc_pic), dtype=np.float64)
    dec_pic_rs = np.asarray(native.decode_numpress_pic_py(enc_pic), dtype=np.float64)
    np.testing.assert_array_equal(dec_pic_rs, dec_pic_ref)


def test_vectorized_state_fingerprint_matches_reference_loop():
    builder = RawMS1StoreBuilder()
    builder.append(
        np.linspace(400.0, 500.0, 20, dtype=np.float64),
        np.linspace(100.0, 2000.0, 20, dtype=np.float64),
        source_scan_index=0,
        scan_number=1,
        rt_sec=10.0,
        faims_cv=None,
    )
    store = builder.finalize()
    ledger = ResidualMS1Ledger(store)

    def reference_fingerprint(claimed):
        digest = hashlib.sha256()
        indices = np.flatnonzero(claimed)
        digest.update(struct.pack("<Q", indices.size))
        for idx in indices:
            digest.update(struct.pack("<Qd", int(idx), float(claimed[idx])))
        return digest.hexdigest()

    # Empty ledger
    assert ledger.state_fingerprint() == reference_fingerprint(ledger._claimed)

    # Populated claims
    ledger._claimed[1] = 12.5
    ledger._claimed[7] = 333.125
    ledger._claimed[19] = 0.0009765625
    assert ledger.state_fingerprint() == reference_fingerprint(ledger._claimed)


def test_closed_form_1d_2d_nnls_matches_scipy():
    rng = np.random.default_rng(42)
    # 1D cases: positive and zero observed
    for _ in range(25):
        design = rng.uniform(0.0, 10.0, size=(12, 1))
        obs = rng.uniform(0.0, 20.0, size=12)
        res = nonnegative_deconvolution(design, obs)
        ref_x, _ = nnls(design, obs)
        np.testing.assert_allclose(res.coefficients, ref_x, rtol=1e-10, atol=1e-10)
    # Zero column 1D
    res_zero = nonnegative_deconvolution(np.zeros((5, 1)), np.ones(5))
    np.testing.assert_allclose(res_zero.coefficients, [0.0], atol=1e-12)

    # 2D cases: well-conditioned, boundary-active (one coef clamped to 0), and collinear
    for _ in range(50):
        design = rng.uniform(0.0, 10.0, size=(15, 2))
        obs = rng.uniform(0.0, 25.0, size=15)
        res = nonnegative_deconvolution(design, obs)
        ref_x, _ = nnls(design, obs)
        np.testing.assert_allclose(res.coefficients, ref_x, rtol=1e-9, atol=1e-9)
    # Explicit active-set boundary case where unconstrained OLS has negative x[1]
    design_b = np.array([[1.0, 0.9], [2.0, 1.9], [0.5, 1.5], [1.2, 2.0]], dtype=np.float64)
    obs_b = np.array([1.0, 2.0, 0.0, 0.0], dtype=np.float64)
    res_b = nonnegative_deconvolution(design_b, obs_b)
    ref_b, _ = nnls(design_b, obs_b)
    np.testing.assert_allclose(res_b.coefficients, ref_b, rtol=1e-9, atol=1e-9)

    col = rng.uniform(0.5, 5.0, size=(10, 1))
    collinear = np.hstack([col, 2.0 * col])
    obs = rng.uniform(0.0, 10.0, size=10)
    res_col = nonnegative_deconvolution(collinear, obs)
    # Collinear columns are intentionally rejected as non-identifiable
    assert res_col.status == "unidentifiable"
    assert not np.isfinite(res_col.condition_number) or res_col.condition_number > 1e8


def test_hybrid_rust_worker_determinism_and_cython_parity(tmp_path):
    out_w1 = tmp_path / "w1" / "sample.features.parquet"
    out_w4 = tmp_path / "w4" / "sample.features.parquet"
    out_py = tmp_path / "py" / "sample.features.parquet"
    for p in (out_w1, out_w4, out_py):
        p.parent.mkdir(parents=True, exist_ok=True)

    r1 = _run_cli(
        str(EXAMPLE_MZML),
        "--feature-mode", "hybrid",
        "--workers", "1",
        "--temp-dir", str(tmp_path / "tmp1"),
        "-o", str(out_w1),
    )
    assert r1.returncode == 0, r1.stderr

    r4 = _run_cli(
        str(EXAMPLE_MZML),
        "--feature-mode", "hybrid",
        "--workers", "4",
        "--temp-dir", str(tmp_path / "tmp4"),
        "-o", str(out_w4),
    )
    assert r4.returncode == 0, r4.stderr

    # Exact bit-for-bit determinism between 1 and 4 Rust/Rayon workers
    t1 = pq.read_table(out_w1)
    t4 = pq.read_table(out_w4)
    assert t1.equals(t4), "Hybrid features differed between --workers 1 and --workers 4"
    m1 = pq.read_table(out_w1.with_name("sample.ms2_events.parquet"))
    m4 = pq.read_table(out_w4.with_name("sample.ms2_events.parquet"))
    assert m1.equals(m4), "Hybrid ms2_events differed between --workers 1 and --workers 4"

    # Parity against Python/Cython fallback (BIOSAUR2_DISABLE_RUST=1)
    rpy = _run_cli(
        str(EXAMPLE_MZML),
        "--feature-mode", "hybrid",
        "--workers", "2",
        "--temp-dir", str(tmp_path / "tmppy"),
        "-o", str(out_py),
        env_overrides={"BIOSAUR2_DISABLE_RUST": "1"},
    )
    assert rpy.returncode == 0, rpy.stderr
    tpy = pq.read_table(out_py)
    mpy = pq.read_table(out_py.with_name("sample.ms2_events.parquet"))
    assert abs(t1.num_rows - tpy.num_rows) <= max(2, int(0.01 * max(tpy.num_rows, 1)))
    assert abs(m1.num_rows - mpy.num_rows) <= max(2, int(0.01 * max(mpy.num_rows, 1)))


def test_temp_dir_default_and_custom_are_self_cleaning(tmp_path):
    # Default --temp-dir "." runs cleanly and leaves cwd clean
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    out_default = tmp_path / "out_default.features.parquet"
    res = _run_cli(
        str(EXAMPLE_MZML),
        "--feature-mode", "hybrid",
        "--workers", "2",
        "-o", str(out_default),
        cwd=workdir,
    )
    assert res.returncode == 0, res.stderr
    assert list(workdir.iterdir()) == [], f"Leftover temp entries in cwd: {list(workdir.iterdir())}"

    # Custom --temp-dir routes temporary cache & staging there and removes them on exit
    custom_tmp = tmp_path / "nvme_scratch"
    out_custom = tmp_path / "out_custom.features.parquet"
    res2 = _run_cli(
        str(EXAMPLE_MZML),
        "--feature-mode", "hybrid",
        "--workers", "2",
        "--temp-dir", str(custom_tmp),
        "-o", str(out_custom),
        cwd=workdir,
    )
    assert res2.returncode == 0, res2.stderr
    assert custom_tmp.is_dir()
    assert list(custom_tmp.iterdir()) == []
    assert list(workdir.iterdir()) == []

    # TempWorkspace rejects a regular file
    occupied = tmp_path / "occupied_file"
    occupied.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        TempWorkspace.create(occupied)


def test_raw_ms1_intensity_dtype_float32_and_cache_invalidation(tmp_path):
    cache_root = tmp_path / "retained_cache"
    out64 = tmp_path / "f64.features.parquet"
    out32 = tmp_path / "f32.features.parquet"
    out32_replay = tmp_path / "f32_replay.features.parquet"

    r64 = _run_cli(
        str(EXAMPLE_MZML),
        "--feature-mode", "hybrid",
        "--workers", "2",
        "--cache-dir", str(cache_root),
        "--keep-cache",
        "--raw-ms1-intensity-dtype", "float64",
        "-o", str(out64),
    )
    assert r64.returncode == 0, r64.stderr
    manifest_paths = list(cache_root.glob("runs/*/raw-ms1/manifest.json"))
    assert len(manifest_paths) == 1
    assert json.loads(manifest_paths[0].read_text())["intensity_dtype"] == "float64"

    # Switching to float32 on the same retained cache must cleanly invalidate and rebuild
    r32 = _run_cli(
        str(EXAMPLE_MZML),
        "--feature-mode", "hybrid",
        "--workers", "2",
        "--cache-dir", str(cache_root),
        "--keep-cache",
        "--raw-ms1-intensity-dtype", "float32",
        "-o", str(out32),
    )
    assert r32.returncode == 0, r32.stderr
    manifest_32 = json.loads(manifest_paths[0].read_text())
    assert manifest_32["intensity_dtype"] == "float32"
    intensity_arr = np.load(manifest_paths[0].parent / "intensity.npy", mmap_mode="r")
    assert intensity_arr.dtype == np.float32

    # Replay with float32 reuses both raw-ms1 and strict-stage caches
    r32_replay = _run_cli(
        str(EXAMPLE_MZML),
        "--feature-mode", "hybrid",
        "--workers", "2",
        "--cache-dir", str(cache_root),
        "--keep-cache",
        "--raw-ms1-intensity-dtype", "float32",
        "-o", str(out32_replay),
    )
    assert r32_replay.returncode == 0, r32_replay.stderr
    assert "Reused strict-stage cache" in r32_replay.stderr

    t64 = pq.read_table(out64)
    t32 = pq.read_table(out32)
    t32_replay = pq.read_table(out32_replay)
    assert t32.equals(t32_replay)
    assert abs(t64.num_rows - t32.num_rows) <= max(2, int(0.01 * max(t64.num_rows, 1)))


def test_help_and_help_all_document_temp_dir_float32_and_rust_engine():
    h = _run_cli("--help")
    assert h.returncode == 0
    assert "--temp-dir" in h.stdout
    assert "--raw-ms1-intensity-dtype" not in h.stdout

    hall = _run_cli("--help-all")
    assert hall.returncode == 0
    for token in (
        "--temp-dir",
        "--raw-ms1-intensity-dtype",
        "biosaur2._native",
        "BIOSAUR2_DISABLE_RUST=1",
        "manylinux_2_28",
        "RHEL 8",
    ):
        assert token in hall.stdout
