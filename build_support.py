"""Build helpers for producing portable native extensions."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools.command.build_ext import build_ext


_RUST_MANIFEST = Path(__file__).resolve().parent / "rust" / "Cargo.toml"
_RUST_MODULE_NAME = "biosaur2._native"
_RUST_CRATE_LIB = "biosaur2_native"


def strip_absolute_runtime_paths(arguments):
    """Drop absolute linker rpaths inherited from the active Python build."""
    cleaned = []
    index = 0
    arguments = list(arguments)
    while index < len(arguments):
        argument = arguments[index]
        if argument.startswith("-Wl,-rpath,"):
            path = argument.removeprefix("-Wl,-rpath,")
            if os.path.isabs(path):
                index += 1
                continue
        elif argument.startswith("-Wl,-rpath="):
            path = argument.removeprefix("-Wl,-rpath=")
            if os.path.isabs(path):
                index += 1
                continue
        elif argument == "-Wl,-rpath" and index + 1 < len(arguments):
            path = arguments[index + 1]
            if os.path.isabs(path):
                index += 2
                continue
        elif argument.startswith("-R") and len(argument) > 2:
            path = argument[2:]
            if os.path.isabs(path):
                index += 1
                continue
        elif argument == "-R" and index + 1 < len(arguments):
            path = arguments[index + 1]
            if os.path.isabs(path):
                index += 2
                continue
        cleaned.append(argument)
        index += 1
    return cleaned


def _rust_cdylib_filename(platform=None):
    plat = sys.platform if platform is None else platform
    if plat.startswith("linux"):
        return f"lib{_RUST_CRATE_LIB}.so"
    if plat == "darwin":
        return f"lib{_RUST_CRATE_LIB}.dylib"
    if plat.startswith("win"):
        return f"{_RUST_CRATE_LIB}.dll"
    return f"lib{_RUST_CRATE_LIB}.so"


def _portable_rust_env(base_env=None, *, platform=None, python_executable=None):
    """Prepare a portable Cargo environment without Conda rpaths or newer sysroots."""
    env = dict(os.environ if base_env is None else base_env)
    plat = sys.platform if platform is None else platform
    env["PYO3_PYTHON"] = python_executable or sys.executable

    if plat.startswith("linux"):
        linker_override = env.get("BIOSAUR2_RUST_LINKER")
        if linker_override:
            env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER"] = linker_override
        else:
            current_linker = env.get("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER", "")
            if "conda" in current_linker.lower():
                for candidate in ("/usr/bin/gcc", "/usr/bin/cc"):
                    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                        env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER"] = candidate
                        break

        existing = env.get("RUSTFLAGS", "").split()
        additions = [
            ("-C", "link-arg=-static-libgcc"),
            ("-C", "link-arg=-Wl,--as-needed"),
        ]
        joined = " ".join(existing)
        for flag, value in additions:
            if value not in joined:
                existing.extend([flag, value])
        env["RUSTFLAGS"] = " ".join(existing).strip()

    return env


class PortableBuildExt(build_ext):
    """Avoid embedding a build machine's Python library path and build Rust kernels."""

    def initialize_options(self):
        super().initialize_options()
        self._rust_output_path = None

    def _build_rust_extension(self):
        if os.environ.get("BIOSAUR2_DISABLE_RUST", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            return None
        if not _RUST_MANIFEST.is_file():
            return None

        require_rust = os.environ.get("BIOSAUR2_REQUIRE_RUST", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        cargo = shutil.which("cargo")
        if cargo is None:
            message = (
                "Cargo not found; skipping optional Rust native extension "
                "(falling back to Cython/Python kernels)."
            )
            if require_rust:
                raise RuntimeError(message)
            self.announce(message, level=3)
            return None

        env = _portable_rust_env()
        target_dir = Path(self.build_temp).resolve() / "rust-target"
        target_dir.mkdir(parents=True, exist_ok=True)
        env["CARGO_TARGET_DIR"] = str(target_dir)

        base_cmd = [
            cargo,
            "build",
            "--release",
            "--manifest-path",
            str(_RUST_MANIFEST),
        ]
        offline_only = os.environ.get("CARGO_NET_OFFLINE", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        attempts = [base_cmd + ["--offline"]] if offline_only else [
            base_cmd + ["--offline"],
            base_cmd,
        ]
        last_error = None
        built = False
        for cmd in attempts:
            result = subprocess.run(cmd, env=env, check=False)
            if result.returncode == 0:
                built = True
                break
            last_error = result.returncode
        if not built:
            message = f"Cargo build failed with exit code {last_error}"
            if require_rust:
                raise RuntimeError(message)
            self.announce(
                message + "; falling back to Cython/Python kernels.",
                level=3,
            )
            return None

        artifact = target_dir / "release" / _rust_cdylib_filename()
        if not artifact.is_file():
            raise RuntimeError(f"Expected Rust extension artifact not found: {artifact}")

        dest_path = Path(self.get_ext_fullpath(_RUST_MODULE_NAME))
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(artifact, dest_path)
        self._rust_output_path = str(dest_path)
        return self._rust_output_path

    def build_extensions(self):
        if sys.platform.startswith("linux"):
            self.compiler.linker_so = strip_absolute_runtime_paths(
                self.compiler.linker_so
            )
        super().build_extensions()
        self._build_rust_extension()

    def copy_extensions_to_source(self):
        super().copy_extensions_to_source()
        if not self._rust_output_path:
            return
        src = Path(self._rust_output_path)
        if not src.is_file():
            return
        build_py = self.get_finalized_command("build_py")
        package_dir = Path(build_py.get_package_dir("biosaur2"))
        dest = package_dir / src.name
        if src.resolve() != dest.resolve():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)

    def get_outputs(self):
        outputs = list(super().get_outputs())
        if self._rust_output_path and self._rust_output_path not in outputs:
            outputs.append(self._rust_output_path)
        return outputs
