"""Time the README quick start in fresh interpreters, including deferred work."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

# Do not import a benchmarking library, NumPy or plotting code in the worker
# before starting the timer. Importing json itself would preload dependencies.
START = """
import sys
from time import perf_counter_ns as now
assert 'matplotlib_rs' not in sys.modules and 'numpy' not in sys.modules
start = now()
import matplotlib_rs as mpl
imported = now()
mpl.install()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
assert matplotlib is mpl and plt.get_backend().lower() == "agg"
ready = now()
"""
# The same steps with Matplotlib itself (--matplotlib).
MATPLOTLIB_START = """
import sys
from time import perf_counter_ns as now
assert 'matplotlib' not in sys.modules and 'numpy' not in sys.modules
start = now()
import matplotlib as mpl
imported = now()
mpl.use("Agg")
import matplotlib.pyplot as plt
assert 'matplotlib_rs' not in sys.modules and plt.get_backend().lower() == "agg"
ready = now()
"""
WORKER = """
if '--native-canvas' in sys.argv:
    renderer = mpl._mplrs.RendererAgg(640, 480, 100)
    renderer.clear()
    initialized = now()
else:
    initialized = ready
native_loaded = 'matplotlib_rs._mplrs' in sys.modules
numpy_loaded = 'numpy' in sys.modules
fig, ax = plt.subplots()
created = now()
ax.plot([1, 2, 3], [1, 4, 9])
fig.canvas.draw()
drawn = now()
import hashlib
import json
import numpy
pixels = hashlib.sha256(fig.canvas.buffer_rgba()).hexdigest()
plt.close(fig)
print(json.dumps(dict(import_ms=(imported-start)/1e6,
                      startup_ms=(ready-start)/1e6,
                      first_subplots_ms=(created-initialized)/1e6,
                      plot_draw_ms=(drawn-created)/1e6,
                      total_ms=(drawn-start)/1e6,
                      python=sys.version.split()[0], numpy=numpy.__version__,
                      native_loaded=native_loaded, numpy_loaded=numpy_loaded, pixels=pixels,
                      **({'native_canvas_ms': (initialized-start)/1e6} if initialized != ready else {}))))
"""


def measure(source, no_bytecode, native_canvas):
    """Time one fresh interpreter: *source* is a directory holding
    matplotlib_rs, or None for the installed Matplotlib."""
    env = dict(os.environ, MPLBACKEND="Agg")
    if source is None:
        env.pop("PYTHONPATH", None)
    else:
        env["PYTHONPATH"] = str(source.resolve())
    with tempfile.TemporaryDirectory() as tmp:
        if no_bytecode:
            env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPYCACHEPREFIX=tmp)
        # Avoid importing an accidental local checkout from the current directory.
        cmd = [sys.executable, "-c", (START if source else MATPLOTLIB_START) + WORKER]
        if native_canvas:
            cmd.append("--native-canvas")
        output = subprocess.check_output(cmd, cwd=tmp, env=env, text=True)
    return json.loads(output)


def summarize(rows):
    result = {}
    for name in rows[0]:
        values = sorted(r[name] for r in rows)
        if name.endswith("_ms"):
            result[name] = dict(median=round(statistics.median(values), 6),
                                p95=values[math.ceil(len(values) * .95) - 1],
                                max=values[-1])
        else:
            assert values[0] == values[-1], f"inconsistent {name}"
            result[name] = values[0]
    result["startups_over_10_ms"] = sum(row["startup_ms"] > 10 for row in rows)
    if "native_canvas_ms" in result:
        result["native_canvases_over_10_ms"] = sum(row["native_canvas_ms"] > 10 for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2] / "python")
    parser.add_argument("--baseline", type=Path, help="another built Python source directory")
    parser.add_argument("--matplotlib", action="store_true",
                        help="also time the installed Matplotlib (the startup limit is not "
                             "applied to it)")
    parser.add_argument("--no-bytecode", action="store_true", help="ignore .pyc files, including stdlib")
    parser.add_argument("--native-canvas", action="store_true",
                        help="also create and clear a 640 x 480 native Agg buffer before plotting")
    parser.add_argument("--limit-ms", type=float, help="fail if any startup exceeds this time")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.matplotlib and args.native_canvas:
        parser.error("--native-canvas does not apply to Matplotlib")
    sources = {"current": args.source}
    if args.baseline:
        sources["baseline"] = args.baseline
    for source in sources.values():
        if not (source / "matplotlib_rs/__init__.py").is_file():
            parser.error(f"{source} must contain matplotlib_rs")
    if args.matplotlib:
        sources["matplotlib"] = None
    rows = {name: [] for name in sources}
    for i in range(args.rounds):
        for name in (reversed(sources) if i % 2 else sources):
            rows[name].append(measure(sources[name], args.no_bytecode, args.native_canvas))
    results = {name: summarize(samples) for name, samples in rows.items()}
    if args.baseline:
        assert results["current"]["pixels"] == results["baseline"]["pixels"], "RGBA mismatch"
    if args.matplotlib:
        results["matplotlib"]["same_pixels_as_current"] = (
            results["matplotlib"]["pixels"] == results["current"]["pixels"])
    report = dict(rounds=args.rounds, no_bytecode=args.no_bytecode, **results)
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    metric = "native_canvas_ms" if args.native_canvas else "startup_ms"
    if args.limit_ms is not None and results["current"][metric]["max"] > args.limit_ms:
        raise SystemExit(f"slowest startup exceeds {args.limit_ms} ms")


if __name__ == "__main__":
    main()
