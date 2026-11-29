#!/bin/sh
# Run the Rust tests and doctests against PYTHON (default: python3, or python
# where there is no python3, as on Windows).
# PyO3 extension modules omit libpython linkage; Linux test executables need
# it. On Windows PyO3 always links pythonXY.dll, which only has to be found
# when the tests run (Git Bash or MSYS2 sh).
set -eu
cd "$(dirname "$0")/.."
if [ -z "${PYTHON:-}" ]; then
    if command -v python3 >/dev/null 2>&1; then PYTHON=python3; else PYTHON=python; fi
fi
export PYO3_PYTHON="${PYO3_PYTHON:-$PYTHON}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target/rust-tests}"
platform=$("$PYTHON" -c 'import sys; print(sys.platform)' | tr -d '\r')
if [ "$platform" = win32 ]; then
    # pythonXY.dll is in the base installation, also for a virtual environment.
    python_home=$("$PYTHON" -c 'import sys; print(sys.base_prefix)' | tr -d '\r')
    if command -v cygpath >/dev/null 2>&1; then python_home=$(cygpath -u "$python_home"); fi
    PATH="$python_home:$PATH" cargo test --locked "$@"
    exit
fi
python_libdir=$("$PYTHON" -c '
import pathlib, sys, sysconfig
name = sysconfig.get_config_var("LDLIBRARY")
paths = [pathlib.Path(sys.base_prefix) / "lib", pathlib.Path(sysconfig.get_config_var("LIBDIR"))]
print(next(p for p in paths if (p / name).is_file()))
')
python_libname=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LDLIBRARY").removeprefix("lib").removesuffix(".so"))')
RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-L native=$python_libdir -l $python_libname -C link-arg=-Wl,-rpath,$python_libdir" \
    cargo test --locked "$@"
