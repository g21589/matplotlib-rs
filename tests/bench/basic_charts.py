"""Large-data benchmark of common basic charts on Matplotlib and matplotlib-rs.

Run from the project root (Matplotlib 3.11.2 and the release extension
installed): python tests/bench/basic_charts.py [--cases line scatter ...]

Every case runs in fresh subprocesses, alternating which implementation
starts.  Data generation is excluded from the timings.  For each case the
worker measures

- ``setup``: imports including NumPy and the subplots function, and test rc file,
- ``build``: the plotting calls (figure creation included),
- ``draw``: the first ``canvas.draw()``,
- ``setup_build_draw``: all three phases, including deferred imports,
- ``redraw``: a second ``canvas.draw()`` of the unchanged figure,
- ``save``: ``savefig()`` to PNG (another draw, compression and writing).

The RGBA canvases of matplotlib-rs must be identical to Matplotlib's; the
script exits with status 1 when a case differs or fails.  With
``--impls mpl base rs --base-source DIR`` a previous matplotlib-rs (its
``python`` directory with a built extension) is measured too; the printed
ratios are the times of each implementation divided by those of ``rs``.
Use ``--redraw-cache`` to reuse unchanged Agg frames for ``rs`` only.
Reading and comparing the first, redrawn and saved pixels is untimed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PHASES = ("setup", "build", "draw", "build_and_draw", "setup_build_draw", "redraw", "save")


# --- cases: case(rng, n) generates the data and returns plot(ax) ----------

def _walk(rng, n):
    return {"x": np.arange(n, dtype=float), "y": np.cumsum(rng.normal(size=n))}


CASES = {}


def case(n):
    def register(fn):
        CASES[fn.__name__] = (n, fn)
        return fn
    return register


@case(1_000_000)
def line(rng, n):
    d = _walk(rng, n)
    return lambda ax: ax.plot(d["x"], d["y"], lw=0.8)


@case(20)
def lines_many(rng, n):
    # n lines of 100,000 points each
    ds = [_walk(rng, 100_000) for _ in range(n)]

    def plot(ax):
        for i, d in enumerate(ds):
            ax.plot(d["x"], d["y"] + 30 * i, lw=0.6)
    return plot


@case(200_000)
def line_markers(rng, n):
    d = _walk(rng, n)
    return lambda ax: ax.plot(d["x"], d["y"], "o-", ms=2, lw=0.5)


@case(1_000_000)
def line_dashed(rng, n):
    d = _walk(rng, n)
    return lambda ax: ax.plot(d["x"], d["y"], "--", lw=0.8)


@case(200_000)
def scatter(rng, n):
    x, y = rng.normal(size=(2, n))
    s, c = rng.uniform(1, 30, n), rng.uniform(size=n)
    return lambda ax: ax.scatter(x, y, s=s, c=c, alpha=0.5)


@case(1_000_000)
def scatter_uniform(rng, n):
    x, y = rng.normal(size=(2, n))
    return lambda ax: ax.scatter(x, y, s=1, c="tab:blue")


@case(20_000)
def bar(rng, n):
    h = rng.uniform(1, 10, n)
    return lambda ax: ax.bar(np.arange(n), h, width=0.8)


@case(20_000)
def barh(rng, n):
    w = rng.uniform(1, 10, n)
    return lambda ax: ax.barh(np.arange(n), w, height=0.8, color="tab:green",
                              edgecolor="k", linewidth=0.2)


@case(10_000_000)
def hist(rng, n):
    x = rng.normal(size=n)
    return lambda ax: ax.hist(x, bins=200)


@case(2_000_000)
def hist_many_bins(rng, n):
    x = rng.normal(size=n)
    return lambda ax: ax.hist(x, bins=10_000)


@case(2_000_000)
def hist_step(rng, n):
    x = rng.normal(size=(3, n)).T * [1, 1.5, 2]
    return lambda ax: ax.hist(x, bins=2_000, histtype="step")


@case(2_000_000)
def hist2d(rng, n):
    x, y = rng.normal(size=(2, n))
    return lambda ax: ax.hist2d(x, y, bins=500)


@case(1_000_000)
def hexbin(rng, n):
    x, y = rng.normal(size=(2, n))
    return lambda ax: ax.hexbin(x, y, gridsize=150)


@case(500)
def pie(rng, n):
    x = rng.uniform(1, 2, n)
    return lambda ax: ax.pie(x)


@case(4000)
def imshow(rng, n):
    z = rng.normal(size=(n, n))
    return lambda ax: ax.imshow(z)


@case(1000)
def pcolormesh(rng, n):
    z = rng.normal(size=(n, n))
    return lambda ax: ax.pcolormesh(z)


@case(1_000_000)
def fill_between(rng, n):
    d = _walk(rng, n)
    return lambda ax: ax.fill_between(d["x"], d["y"], d["y"] + 5, alpha=0.5)


@case(1_000_000)
def step(rng, n):
    d = _walk(rng, n)
    return lambda ax: ax.step(d["x"], d["y"], lw=0.8)


@case(20_000)
def errorbar(rng, n):
    d = _walk(rng, n)
    e = rng.uniform(0.5, 2, n)
    return lambda ax: ax.errorbar(d["x"], d["y"], yerr=e, fmt="o", ms=1, capsize=1, lw=0.4)


@case(20_000)
def stem(rng, n):
    y = rng.normal(size=n)
    return lambda ax: ax.stem(np.arange(n), y)


@case(200_000)
def stackplot(rng, n):
    ys = np.abs(rng.normal(size=(8, n))).cumsum(axis=1)
    return lambda ax: ax.stackplot(np.arange(n), ys)


@case(1000)
def contourf(rng, n):
    x = np.linspace(-3, 3, n)
    X, Y = np.meshgrid(x, x)
    Z = np.sin(X * 3) * np.cos(Y * 2) + 0.1 * rng.normal(size=X.shape)
    return lambda ax: ax.contourf(X, Y, Z, levels=20)


@case(1000)
def boxplot(rng, n):
    x = rng.normal(size=(200, n))
    return lambda ax: ax.boxplot(x)


@case(300)
def violinplot(rng, n):
    x = rng.normal(size=(2000, n))
    return lambda ax: ax.violinplot(x)


# --- worker ----------------------------------------------------------------

def worker(args):
    global np
    start = time.perf_counter()
    if args.impl in ("rs", "base"):
        sys.path.insert(0, str(args.python_source.resolve()))
        import matplotlib_rs
        matplotlib_rs.install()
    import matplotlib
    matplotlib.use("Agg")
    # Request the actual plotting function to include deferred imports
    # in setup and keep build comparable between eager and lazy packages.
    from matplotlib.pyplot import subplots
    import numpy as np
    matplotlib.rc_file(ROOT / "tests/mplrc/matplotlibrc")
    setup = time.perf_counter() - start

    n0, fn = CASES[args.case]
    n = max(1, int(n0 * args.scale))
    plot = fn(np.random.default_rng(args.seed), n)  # data, not timed
    t0 = time.perf_counter()
    fig, ax = subplots(figsize=(8, 6), dpi=100)
    plot(ax)
    if args.redraw_cache and args.impl == "rs":
        fig.canvas.set_redraw_cache(True)
    t1 = time.perf_counter()
    fig.canvas.draw()
    t2 = time.perf_counter()
    first = np.asarray(fig.canvas.buffer_rgba()).copy()
    start_redraw = time.perf_counter()
    fig.canvas.draw()
    t3 = time.perf_counter()
    if not np.array_equal(first, np.asarray(fig.canvas.buffer_rgba())):
        raise RuntimeError("redraw differs from first frame")
    start_save = time.perf_counter()
    out = Path(args.output) / f"{args.case}-{args.impl}.png"
    fig.savefig(out)
    t4 = time.perf_counter()
    buf = np.asarray(fig.canvas.buffer_rgba())
    if not np.array_equal(first, buf):
        raise RuntimeError("saved canvas differs from first frame")
    np.save(Path(args.output) / f"{args.case}-{args.impl}.npy", buf)
    timings = {"setup": setup, "build": t1 - t0, "draw": t2 - t1, "build_and_draw": t2 - t0,
               "setup_build_draw": setup + (t2 - t0),
               "redraw": t3 - start_redraw, "save": t4 - start_save}
    print(json.dumps({"n": n, "timings": timings,
                      "canvas": hashlib.sha256(buf.tobytes()).hexdigest()}))


def run_worker(impl, case, args):
    python = args.mpl_python if impl == "mpl" else args.rs_python
    source = args.base_source if impl == "base" else args.python_source
    cmd = [str(python), __file__, "--impl", impl, "--case", case, "--output", str(args.output),
           "--scale", str(args.scale), "--seed", str(args.seed),
           "--python-source", str(source)]
    if args.redraw_cache:
        cmd.append("--redraw-cache")
    env = dict(os.environ, MPLBACKEND="Agg", MPLRS_REDRAW_CACHE="0")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=args.timeout)
    if p.returncode:
        return None, (p.stderr.strip().splitlines() or ["failed"])[-1]
    return json.loads(p.stdout.strip().splitlines()[-1]), None


def compare(case, out, impl, reference):
    """Pixel differences of *impl*'s canvas from the reference, or None."""
    import numpy as np
    a = np.load(out / f"{case}-{reference}.npy")
    b = np.load(out / f"{case}-{impl}.npy")
    if a.shape != b.shape:
        return f"shape {a.shape} != {b.shape}"
    d = np.any(a != b, axis=2)
    if d.any():
        return f"{int(d.sum())} px differ (max {int(np.abs(a.astype(int) - b.astype(int)).max())})"
    return None


def environment(args):
    import platform
    import numpy
    info = {"redraw_cache": args.redraw_cache, "min_redraw_speedup": args.min_redraw_speedup,
            "python": platform.python_version(), "numpy": numpy.__version__,
            "machine": platform.machine(), "cpus": os.cpu_count(),
            "scale": args.scale, "seed": args.seed, "rounds": args.rounds}
    try:
        info["cpu"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                           if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    for key, path in (("commit", ROOT), ("base_commit", args.base_source)):
        if path is None:
            continue
        p = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True)
        if p.returncode == 0:
            info[key] = p.stdout.strip()
    p = subprocess.run([str(args.mpl_python), "-c", "import matplotlib; print(matplotlib.__version__)"],
                       capture_output=True, text=True)
    info["matplotlib"] = p.stdout.strip()
    return info


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    cases = args.cases or list(CASES)
    results = {"environment": environment(args), "cases": {}}
    failed = 0
    impls = [i for i in ("mpl", "base", "rs") if i in args.impls]
    if "base" in impls and args.base_source is None:
        raise SystemExit("--impls base needs --base-source")
    if args.min_redraw_speedup is not None and not {"base", "rs"} <= set(impls):
        raise SystemExit("--min-redraw-speedup needs --impls base rs")
    for case in cases:
        runs = {impl: [] for impl in impls}
        error = None
        for r in range(args.rounds):
            order = impls if r % 2 == 0 else impls[::-1]
            for impl in order:
                res, err = run_worker(impl, case, args)
                if err:
                    error = f"{impl}: {err}"
                    break
                runs[impl].append(res)
            if error:
                break
        if error:
            print(f"{case:18s} ERROR {error}", flush=True)
            failed += 1
            results["cases"][case] = {"error": error}
            continue
        med = {impl: {ph: statistics.median(r["timings"][ph] for r in runs[impl]) for ph in PHASES}
               for impl in impls}
        reference = impls[0]
        diffs = {impl: compare(case, args.output, impl, reference) for impl in impls[1:]}
        for impl in impls[1:]:
            if not diffs[impl] and any(a["canvas"] != b["canvas"]
                                       for a, b in zip(runs[reference], runs[impl])):
                diffs[impl] = "canvas differed in an earlier round"
        slow = (args.min_redraw_speedup is not None and
                med["base"]["redraw"] < args.min_redraw_speedup * med["rs"]["redraw"])
        failed += slow or any(d is not None for d in diffs.values())
        results["cases"][case] = {
            "n": runs[impls[0]][0]["n"], "median": med, "diff": diffs,
            "canvas": {impl: sorted({r["canvas"] for r in runs[impl]}) for impl in impls},
            "runs": {impl: [r["timings"] for r in runs[impl]] for impl in impls}}
        cells = []
        for ph in PHASES:
            vals = [med[impl][ph] for impl in impls]
            cell = "/".join(f"{v:.6f}" if ph == "redraw" else f"{v:7.3f}" for v in vals)
            if "rs" in impls and len(impls) > 1:
                cell += " (" + " ".join(f"{med[i][ph] / med['rs'][ph]:6.1f}x"
                                        for i in impls if i != "rs") + ")"
            cells.append(f"{ph} {cell}")
        bad = {i: d for i, d in diffs.items() if d}
        status = "DIFF" if bad else "SLOW" if slow else "OK  "
        print(f"{case:18s} {status} " + "  ".join(cells)
              + (f"  {bad}" if bad else ""), flush=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=1))
    return 1 if failed else 0


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-redraw-speedup", type=float,
                   help="fail if any median base/rs redraw ratio is below this value")
    p.add_argument("--redraw-cache", action="store_true",
                   help="opt in to unchanged-frame reuse for rs only")
    p.add_argument("--cases", nargs="*", choices=list(CASES))
    p.add_argument("--impls", nargs="*", default=["mpl", "rs"], choices=["mpl", "base", "rs"],
                   help="mpl: Matplotlib; rs: matplotlib_rs from --python-source; "
                        "base: matplotlib_rs from --base-source (e.g. a previous release)")
    p.add_argument("--scale", type=float, default=1.0, help="multiply every data size")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261031)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--output", type=Path, default=ROOT / "tests/output/basic-charts")
    p.add_argument("--python-source", type=Path, default=ROOT / "python")
    p.add_argument("--base-source", type=Path)
    p.add_argument("--mpl-python", type=Path, default=Path(sys.executable))
    p.add_argument("--rs-python", type=Path, default=Path(sys.executable))
    p.add_argument("--impl", choices=("mpl", "base", "rs"), help=argparse.SUPPRESS)
    p.add_argument("--case", help=argparse.SUPPRESS)
    return p.parse_args(argv)


if __name__ == "__main__":
    a = arguments()
    if a.impl:
        worker(a)
    else:
        sys.exit(main(a))
