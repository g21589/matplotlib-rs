"""Compare the installed matplotlib-rs and Matplotlib wheels on Linux.

Run from the repository root with both wheels installed. Each sample gets
its own isolated interpreter. Never put the checkout's python/ on sys.path.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import tempfile
import time

# -I excludes even this script's directory.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import basic_charts as charts

SCRIPTS = HERE.parent / "compare" / "cases"
SEED = 20261031


def peak_kib():
    # Read the process high-water mark before any image copies or verification.
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("VmHWM unavailable")


def digest(width, height, rgba):
    h = hashlib.sha256(f"{width}x{height}:".encode())
    h.update(rgba)
    return h.hexdigest()


def worker(suite, case, impl):
    start = time.perf_counter()
    if impl == "rs":
        import matplotlib_rs
        matplotlib_rs.install()

    if suite != "scripts":
        import matplotlib
        from matplotlib.pyplot import subplots
        import numpy as np

        charts.np = np
        matplotlib.rc_file(charts.ROOT / "tests/mplrc/matplotlibrc")
        rng = np.random.default_rng(SEED)
        subplot_kw = {}
        if suite == "large":
            n, make_plot = charts.CASES[case]
            plot = make_plot(rng, n)
        else:
            import plot_types
            make_plot = plot_types.CASES[case]
            if make_plot in plot_types.SPACE:
                subplot_kw["projection"] = "3d"
            plot = make_plot(rng)
        start = time.perf_counter()
        fig, ax = subplots(figsize=(8, 6), dpi=100, subplot_kw=subplot_kw)
        plot(ax)
        fig.canvas.draw()
        elapsed = time.perf_counter() - start
        peak = peak_kib()
        images = {"canvas": digest(*fig.canvas.get_width_height(), fig.canvas.buffer_rgba())}
    else:
        runpy.run_path(str(SCRIPTS / f"{case}.py"), run_name="__main__")
        elapsed = time.perf_counter() - start
        peak = peak_kib()
        from PIL import Image
        images = {}
        for path in sorted(Path.cwd().glob("*.png")):
            with Image.open(path) as im:
                images[path.name] = digest(*im.size, im.convert("RGBA").tobytes())
        if not images:
            raise RuntimeError(f"{case} produced no PNGs")
    print(json.dumps(dict(ms=round(elapsed * 1000, 4), peak_kib=peak, images=images)))


def sample(suite, case, impl, env, root):
    with tempfile.TemporaryDirectory(dir=root) as cwd:
        cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--worker", suite, case, impl]
        try:
            p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return {"error": "worker timed out after 600 seconds"}
        if p.returncode:
            print(f"{case} ({impl}): {p.stderr}", file=sys.stderr)
            message = p.stderr.strip().splitlines() or [f"exit status {p.returncode}"]
            return {"error": message[-1]}
        return json.loads(p.stdout.splitlines()[-1])


def measure(suite, case, rounds, env, root):
    samples = {"mpl": [], "rs": []}
    hashes = {"mpl": {}, "rs": {}}
    for i in range(rounds):
        for impl in (("mpl", "rs") if i % 2 == 0 else ("rs", "mpl")):
            row = sample(suite, case, impl, env, root)
            samples[impl].append(row)
            if "error" in row:
                continue
            images = row.pop("images")
            if hashes[impl] and images != hashes[impl]:
                raise RuntimeError(f"Inconsistent pixels across rounds: {case} ({impl})")
            hashes[impl] = images
    if any("error" in row for runs in samples.values() for row in runs):
        return dict(samples=samples, identical=None, images=hashes)
    # Store identical digests only once, and retain both sides on differences.
    same = hashes["mpl"] == hashes["rs"]
    return dict(samples=samples, identical=same, images=hashes["mpl"] if same else hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--suite", choices=["large", "scripts", "extra"],
                        help="run only one suite (default: all three)")
    parser.add_argument("--cases", nargs="+", help="run only these case names")
    parser.add_argument("--output", type=Path, default=charts.ROOT / "tests/output/comparison.json")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if not sys.platform.startswith("linux") or args.rounds < 1:
        parser.error("requires Linux and at least one round")
    import plot_types
    suites = {"large": charts.CASES, "scripts": sorted(p.stem for p in SCRIPTS.glob("*.py")),
              "extra": plot_types.CASES}
    if args.suite:
        suites = {args.suite: suites[args.suite]}
    if args.cases:
        missing = set(args.cases).difference(*suites.values())
        if missing:
            parser.error("unknown cases: " + ", ".join(sorted(missing)))
        suites = {s: [n for n in names if n in args.cases] for s, names in suites.items()}
    settings = dict(MPLBACKEND="Agg", MPLRS_THREADS="2", MPLRS_REDRAW_CACHE="0",
                    OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    model = next((s.partition(":")[2].strip() for s in cpuinfo if s.startswith("model name")),
                 platform.machine())
    report = dict(python=platform.python_version(), machine=platform.machine(), cpu=model,
                  packages={k: version(k) for k in ("matplotlib", "matplotlib-rs", "numpy", "Pillow")},
                  settings=settings, seed=SEED, rounds=args.rounds, **{s: {} for s in suites})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as root:
        env = dict(os.environ, **settings, MPLCONFIGDIR=str(Path(root).resolve()),
                   MATPLOTLIBRC=str(charts.ROOT / "tests/mplrc"))
        # Populate font caches and bytecode before collecting results.
        for impl in ("mpl", "rs"):
            warmup = sample("scripts", "line_basic", impl, env, root)
            if "error" in warmup:
                raise RuntimeError(f"warmup failed for {impl}: {warmup['error']}")
        for suite, names in suites.items():
            for case in names:
                result = measure(suite, case, args.rounds, env, root)
                report[suite][case] = result
                status = {True: "OK", False: "DIFF", None: "ERROR"}[result["identical"]]
                print(suite, case, status, flush=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
    return int(any(not r["identical"] for s in suites for r in report[s].values()))


if __name__ == "__main__":
    sys.exit(main())
