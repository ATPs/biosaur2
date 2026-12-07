"""Optional portable Rust/Rayon native backend loader for biosaur2."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import ModuleType
from typing import Optional

_SENTINEL = object()
_CACHED_MODULE: object = _SENTINEL


def is_rust_disabled() -> bool:
    return os.environ.get("BIOSAUR2_DISABLE_RUST", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def get_native_module() -> Optional[ModuleType]:
    """Return the compiled `biosaur2._native` module, or None if disabled/unavailable."""
    global _CACHED_MODULE
    if is_rust_disabled():
        return None
    if _CACHED_MODULE is not _SENTINEL:
        return _CACHED_MODULE  # type: ignore[return-value]
    try:
        from . import _native  # type: ignore[attr-defined]
    except ImportError:
        _CACHED_MODULE = None
    else:
        _CACHED_MODULE = _native
    return _CACHED_MODULE  # type: ignore[return-value]


def native_available() -> bool:
    return get_native_module() is not None


def backend_fingerprint() -> dict[str, Optional[str]]:
    """Identify the active kernel backend and the loaded Rust binary, if any."""

    native = get_native_module()
    if native is None:
        return {"engine": "python-cython", "rust_extension_sha256": None}

    extension = Path(native.__file__).resolve()
    digest = hashlib.sha256()
    with extension.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return {"engine": "rust", "rust_extension_sha256": digest.hexdigest()}
