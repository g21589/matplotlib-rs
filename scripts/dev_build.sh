#!/bin/sh
# Build the extension in release mode and place it next to the Python sources
# so that `PYTHONPATH=python` picks it up (no virtualenv needed).
# PYTHON selects the interpreter to build for (default: python3, or python
# where there is no python3, as on Windows).
# Works on Linux, macOS and Windows (Git Bash or MSYS2 sh).
set -e
cd "$(dirname "$0")/.."
if [ -z "${PYTHON:-}" ]; then
    if command -v python3 >/dev/null 2>&1; then PYTHON=python3; else PYTHON=python; fi
fi
PYO3_PYTHON=${PYO3_PYTHON:-$PYTHON} cargo build --release "$@"
# cargo's cdylib file name and the interpreter's extension module suffix,
# e.g. lib_mplrs.so -> _mplrs.cpython-314-x86_64-linux-gnu.so and
# _mplrs.dll -> _mplrs.cp314-win_amd64.pyd.
set -- $("$PYTHON" -c "
import sys, sysconfig
lib = {'win32': '_mplrs.dll', 'darwin': 'lib_mplrs.dylib'}.get(sys.platform, 'lib_mplrs.so')
print(lib, sysconfig.get_config_var('EXT_SUFFIX'))
" | tr -d '\r')
cp "target/release/$1" "python/matplotlib_rs/_mplrs$2"
