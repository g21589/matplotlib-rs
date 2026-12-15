"""Lines of plot created when read, and legends at their best place over
artists not created yet, on Matplotlib and matplotlib-rs.

Run from the project root (Matplotlib 3.11.2 and the release extension
installed):

    python tests/bench/lazy_lines.py [--output DIR] [--rounds 5] [--base-source DIR]

Workloads (an 8 x 6 inch figure at 100 dpi):

- ``plot``: ``ax.plot(Y)``, 2,000 random walks of 100 points;
- ``plot_color``: the same in one color (``color="k"``);
- ``plot_legend``: 500 of these walks, a labelled line and a legend at the
  default ``loc="best"`` (which searches among all the lines);
- ``bar_legend``: 20,000 labelled bars and a legend at ``loc="best"``;
- ``grouped_legend``: three calls of 5,000 bars and a legend at ``loc="best"``;
- ``boxplot_legend``: 1,000 boxes, a labelled line and a legend at
  ``loc="best"``.

A worker measures ``build`` (figure and plotting calls), the first
``canvas.draw()`` (``draw``) and both (``total``), and counts the artists of
the Axes that exist as Python objects.  The printed times are the medians
over ``--rounds`` fresh processes per implementation, started in alternating
order: ``mpl`` (Matplotlib), ``rs`` (matplotlib_rs), ``eager`` (matplotlib_rs
with ``MPLRS_LAZY=0``) and, with ``--base-source DIR``, ``base`` (another
matplotlib_rs: its ``python`` directory with a built extension).

The RGBA canvases must be identical to Matplotlib's; the script exits with
status 1 when they are not.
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
WORKLOADS = ("plot", "plot_color", "plot_legend", "bar_legend", "grouped_legend",
             "boxplot_legend")


def worker(args):
    if args.impl != "mpl":
        sys.path.insert(0, str(args.python_source.resolve()))
        import matplotlib_rs
        matplotlib_rs.install()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    matplotlib.rc_file(ROOT / "tests/mplrc/matplotlibrc")

    rng = np.random.default_rng(20261215)
    walks = rng.normal(size=(100, 2000)).cumsum(axis=0)
    heights = rng.uniform(1, 2, 20000)
    samples = rng.normal(size=(100, 1000))

    def plot(ax):
        ax.plot(walks, lw=0.5)

    def plot_color(ax):
        ax.plot(walks, color="k", lw=0.5)

    def plot_legend(ax):
        ax.plot(walks[:, :500], lw=0.5)
        ax.plot([0, 99], [-20, 20], "k", label="trend")
        ax.legend()

    def bar_legend(ax):
        ax.bar(np.arange(20000), heights, label="bars")
        ax.legend()

    def grouped_legend(ax):
        x = np.arange(5000)
        for i in range(3):
            ax.bar(x + i * 0.25, heights[:5000] + i, width=0.25, label=f"group {i}")
        ax.legend()

    def boxplot_legend(ax):
        ax.boxplot(samples)
        ax.plot([1, 1000], [-3, 3], label="trend")
        ax.legend()

    t = time.perf_counter()
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    locals()[args.workload](ax)
    t1 = time.perf_counter()
    fig.canvas.draw()
    t2 = time.perf_counter()
    if args.impl != "mpl":
        from matplotlib_rs.axes._base_rs import _existing_children
        existing = len(list(_existing_children(ax)))
    else:
        existing = len(ax._children)
    buf = np.asarray(fig.canvas.buffer_rgba())
    print(json.dumps({"build": t1 - t, "draw": t2 - t1, "total": t2 - t, "existing": existing,
                      "children": len(ax._children),
                      "canvas": hashlib.sha256(buf.tobytes()).hexdigest()}))


def run_worker(impl, workload, args):
    source = args.base_source if impl == "base" else args.python_source
    cmd = [sys.executable, __file__, "--impl", impl, "--workload", workload,
           "--python-source", str(source)]
    env = dict(os.environ, MPLBACKEND="Agg")
    if impl == "eager":
        env["MPLRS_LAZY"] = "0"
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode:
        raise SystemExit(f"{impl} {workload}: {(p.stderr.strip().splitlines() or ['failed'])[-1]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main(args):
    impls = ["mpl", "rs", "eager"] + (["base"] if args.base_source else [])
    workloads = args.workloads or WORKLOADS
    results = {w: {impl: [] for impl in impls} for w in workloads}
    for r in range(args.rounds):
        for w in workloads:
            for impl in (impls if r % 2 == 0 else impls[::-1]):
                results[w][impl].append(run_worker(impl, w, args))
    summary, failed = {}, False
    print(f"{'total (build + draw)':20}" + "".join(f"{impl:>10}" for impl in impls)
          + "   artists (rs/eager)   canvases")
    for w in workloads:
        row = {impl: {key: statistics.median(run[key] for run in runs)
                      for key in ("build", "draw", "total")}
               for impl, runs in results[w].items()}
        existing = {impl: runs[-1]["existing"] for impl, runs in results[w].items()}
        children = {impl: runs[-1]["children"] for impl, runs in results[w].items()}
        canvases = {impl: {run["canvas"] for run in runs} for impl, runs in results[w].items()}
        same = all(c == canvases["mpl"] for c in canvases.values()) and len(canvases["mpl"]) == 1
        failed |= not same
        summary[w] = {"median_seconds": row, "existing_artists": existing,
                      "children": children, "identical_to_matplotlib": same}
        print(f"{w:20}" + "".join(f"{row[i]['total']:9.3f}s" for i in impls)
              + f"   {existing['rs']:>7}/{existing['eager']:<7}"
              + ("      identical" if same else "      DIFFERENT"))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "results.json").write_text(json.dumps(
            {"rounds": args.rounds, "summary": summary, "runs": results}, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--impl", choices=("mpl", "rs", "eager", "base"), help=argparse.SUPPRESS)
    parser.add_argument("--workload", choices=WORKLOADS, help=argparse.SUPPRESS)
    parser.add_argument("--workloads", nargs="*", choices=WORKLOADS)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python-source", type=Path, default=ROOT / "python")
    parser.add_argument("--base-source", type=Path)
    arguments = parser.parse_args()
    sys.exit(worker(arguments) if arguments.impl else main(arguments))
