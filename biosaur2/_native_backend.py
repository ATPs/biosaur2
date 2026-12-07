"""Optional portable Rust/Rayon native backend loader for biosaur2."""

from __future__ import annotations

import os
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
