#!/usr/bin/env bash
# Same test entry point locally and on GitHub Actions. Every test runs, and the
# script fails at the end, naming each test that failed.
# Runs on Linux, and on Windows in Git Bash (with Windows paths for Python).
set -euo pipefail
cd "$(dirname "$0")/.."
case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) root=$(pwd -W) sep=';' ;;
    *) root=$PWD sep=':' ;;
esac
export PYTHONPATH="$root/python${PYTHONPATH:+$sep$PYTHONPATH}"
export MPLBACKEND=Agg
mkdir -p tests/output/ci
python scripts/check_version.py
failed=()
for test in tests/unit/test_*.py tests/lowlevel/diff_*.py tests/model/first_plot.py; do
    python -u "$test" 2>&1 | tee "tests/output/ci/$(basename "$test" .py).log" || failed+=("$test")
done
# Embedded images are encoded by the Rust core (not Pillow): SVG/PDF files are
# compared with their images decoded, everything else byte for byte.
COMPARE_DECODE_IMAGES=1 COMPARE_VECTOR=svg,pdf,eps COMPARE_STABLE_EPS=1 COMPARE_OUT="$root/tests/output/ci/compare" \
    python -u tests/compare/compare.py \
    2>&1 | tee tests/output/ci/compare.log || failed+=(tests/compare/compare.py)
if [ ${#failed[@]} -gt 0 ]; then
    printf 'FAILED: %s\n' "${failed[@]}" >&2
    exit 1
fi
