"""Bar labels, and layouts of artists created when read in figures whose
Axes clip box differs from the Axes box by rounding, on Matplotlib and
matplotlib-rs.

Run from the project root (Matplotlib 3.11.2 and the release extension
installed):

    python tests/bench/labels_layout.py [--output DIR] [--rounds 5] [--base-source DIR]

Workloads:

- ``bar_label``: 2,000 bars and ``ax.bar_label(bars, fmt="%.1f", fontsize=4)``
  (an 8 x 6 inch figure at 100 dpi);
- ``bar_label_center``: the same with ``label_type="center"``;
- ``tight_plot``: ``ax.plot(Y)`` of 2,000 random walks of 100 points and
  ``fig.tight_layout()`` in a 6.31 x 7.87 inch figure at 100 dpi, where the
  clip box of the Axes' artists is one rounding inside the Axes box;
- ``tight_bars``: 20,000 bars and ``fig.tight_layout()`` in the same figure;
- ``constrained_boxplot``: 1,000 boxes with the constrained layout in the
  same figure.

A worker measures ``build`` (figure, plotting calls and ``tight_layout``),
the first ``canvas.draw()`` (``draw``) and both (``total``), and counts the
artists of the Axes that exist as Python objects.  The printed times are the
medians over ``--rounds`` fresh processes per implementation, started in
alternating order: ``mpl`` (Matplotlib), ``rs`` (matplotlib_rs) and, with
``--base-source DIR``, ``base`` (another matplotlib_rs: its ``python``
directory with a built extension).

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
WORKLOADS = ("bar_label", "bar_label_center", "tight_plot", "tight_bars", "constrained_boxplot")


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
    heights = rng.normal(5, 3, 20000)
    walks = rng.normal(size=(100, 2000)).cumsum(axis=0)
    samples = rng.normal(size=(100, 1000))

    def bar_label():
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        ax.bar_label(ax.bar(np.arange(2000), heights[:2000]), fmt="%.1f", fontsize=4)
        return fig, ax

    def bar_label_center():
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        ax.bar_label(ax.bar(np.arange(2000), heights[:2000]), label_type="center", fontsize=4)
        return fig, ax

    def tight_plot():
        fig, ax = plt.subplots(figsize=(6.31, 7.87), dpi=100)
        ax.plot(walks, lw=0.5)
        fig.tight_layout()
        return fig, ax

    def tight_bars():
        fig, ax = plt.subplots(figsize=(6.31, 7.87), dpi=100)
        ax.bar(np.arange(20000), heights)
        fig.tight_layout()
        return fig, ax

    def constrained_boxplot():
        fig, ax = plt.subplots(figsize=(6.31, 7.87), dpi=100, layout="constrained")
        ax.boxplot(samples)
        return fig, ax

    t = time.perf_counter()
    fig, ax = locals()[args.workload]()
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
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode:
        raise SystemExit(f"{impl} {workload}: {(p.stderr.strip().splitlines() or ['failed'])[-1]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main(args):
    impls = ["mpl", "rs"] + (["base"] if args.base_source else [])
    workloads = args.workloads or WORKLOADS
    results = {w: {impl: [] for impl in impls} for w in workloads}
    for r in range(args.rounds):
        for w in workloads:
            for impl in (impls if r % 2 == 0 else impls[::-1]):
                results[w][impl].append(run_worker(impl, w, args))
    summary, failed = {}, False
    print(f"{'total (build + draw)':22}" + "".join(f"{impl:>10}" for impl in impls)
          + "   artists (rs/mpl)   canvases")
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
        print(f"{w:22}" + "".join(f"{row[i]['total']:9.3f}s" for i in impls)
              + f"   {existing['rs']:>7}/{existing['mpl']:<7}"
              + ("    identical" if same else "    DIFFERENT"))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "results.json").write_text(json.dumps(
            {"rounds": args.rounds, "summary": summary, "runs": results}, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--impl", choices=("mpl", "rs", "base"), help=argparse.SUPPRESS)
    parser.add_argument("--workload", choices=WORKLOADS, help=argparse.SUPPRESS)
    parser.add_argument("--workloads", nargs="*", choices=WORKLOADS)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python-source", type=Path, default=ROOT / "python")
    parser.add_argument("--base-source", type=Path)
    arguments = parser.parse_args()
    sys.exit(worker(arguments) if arguments.impl else main(arguments))
