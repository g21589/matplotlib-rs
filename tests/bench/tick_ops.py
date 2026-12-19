"""Single tick reads on Matplotlib and matplotlib-rs.

Run from the project root (Matplotlib 3.11.2 and the release extension
installed):

    python tests/bench/tick_ops.py [--output DIR] [--rounds 3] [--base-source DIR]

Each operation is timed in 7 batches.  A batch makes a new figure with one
Axes and a line (8 major x ticks), draws it, calls the operation once and
then times 500 to 2,000 more calls.  A worker gives, for each operation,
the median over the batches of the mean time of a call.  The operations
ending in "of each tick" read all the major x ticks, held since the draw.

The printed times are the medians over ``--rounds`` fresh processes per
implementation, started in alternating order: ``mpl`` (Matplotlib), ``rs``
(matplotlib_rs) and, with ``--base-source DIR``, ``base`` (another
matplotlib_rs: its ``python`` directory with a built extension).
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BATCHES = 7

# name: (calls per batch, whether the ticks are held, operation(ax, ticks))
OPERATIONS = {
    "xaxis.get_ticks_position()": (2000, False, lambda ax, ticks: ax.xaxis.get_ticks_position()),
    "xaxis.majorTicks": (2000, False, lambda ax, ticks: ax.xaxis.majorTicks),
    "xaxis.minorTicks": (2000, False, lambda ax, ticks: ax.xaxis.minorTicks),
    "xaxis.get_major_ticks(5)": (1000, False, lambda ax, ticks: ax.xaxis.get_major_ticks(5)),
    "xaxis.get_tick_padding()": (2000, False, lambda ax, ticks: ax.xaxis.get_tick_padding()),
    "xaxis.get_major_ticks()": (1000, False, lambda ax, ticks: ax.xaxis.get_major_ticks()),
    "xaxis.get_ticklabels()": (1000, False, lambda ax, ticks: ax.xaxis.get_ticklabels()),
    "xaxis.get_gridlines()": (1000, False, lambda ax, ticks: ax.xaxis.get_gridlines()),
    "xaxis.get_majorticklines()": (1000, False, lambda ax, ticks: ax.xaxis.get_majorticklines()),
    "xaxis.get_ticklocs()": (1000, False, lambda ax, ticks: ax.xaxis.get_ticklocs()),
    "ax.get_xticks()": (1000, False, lambda ax, ticks: ax.get_xticks()),
    "tick1line.get_xdata() of each tick": (500, True, lambda ax, ticks: [t.tick1line.get_xdata() for t in ticks]),
    "gridline.get_xdata() of each tick": (500, True, lambda ax, ticks: [t.gridline.get_xdata() for t in ticks]),
    "tick1line.get_visible() of each tick": (500, True, lambda ax, ticks: [t.tick1line.get_visible() for t in ticks]),
    "tick1line.get_color() of each tick": (500, True, lambda ax, ticks: [t.tick1line.get_color() for t in ticks]),
    "label1.get_text() of each tick": (500, True, lambda ax, ticks: [t.label1.get_text() for t in ticks]),
    "label1.get_position() of each tick": (500, True, lambda ax, ticks: [t.label1.get_position() for t in ticks]),
    "get_loc() of each tick": (500, True, lambda ax, ticks: [t.get_loc() for t in ticks]),
    "get_pad() of each tick": (500, True, lambda ax, ticks: [t.get_pad() for t in ticks]),
    "get_tickdir() of each tick": (500, True, lambda ax, ticks: [t.get_tickdir() for t in ticks]),
}


def worker(args):
    if args.impl != "mpl":
        sys.path.insert(0, str(args.python_source.resolve()))
        import matplotlib_rs
        matplotlib_rs.install()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rc_file(ROOT / "tests/mplrc/matplotlibrc")
    seconds = {}
    for name, (calls, held, operation) in OPERATIONS.items():
        means = []
        for _ in range(BATCHES):
            fig, ax = plt.subplots()
            ax.plot([0, 10], [0, 1])
            fig.canvas.draw()
            ticks = ax.xaxis.get_major_ticks() if held else None
            operation(ax, ticks)
            t = time.perf_counter()
            for _ in range(calls):
                operation(ax, ticks)
            means.append((time.perf_counter() - t) / calls)
            plt.close(fig)
        seconds[name] = statistics.median(means)
    print(json.dumps(seconds))


def run_worker(impl, args):
    source = args.base_source if impl == "base" else args.python_source
    cmd = [sys.executable, __file__, "--impl", impl, "--python-source", str(source)]
    env = dict(os.environ, MPLBACKEND="Agg")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode:
        raise SystemExit(f"{impl}: {(p.stderr.strip().splitlines() or ['failed'])[-1]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main(args):
    impls = ["mpl", "rs"] + (["base"] if args.base_source else [])
    runs = {impl: [] for impl in impls}
    for r in range(args.rounds):
        for impl in (impls if r % 2 == 0 else impls[::-1]):
            runs[impl].append(run_worker(impl, args))
    medians = {impl: {name: statistics.median(run[name] for run in runs[impl]) for name in OPERATIONS}
               for impl in impls}
    print(f"{'microseconds':38}" + "".join(f"{impl:>10}" for impl in impls))
    for name in OPERATIONS:
        print(f"{name:38}" + "".join(f"{medians[impl][name] * 1e6:10.3f}" for impl in impls))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "results.json").write_text(json.dumps(
            {"rounds": args.rounds, "median_seconds": medians, "runs": runs}, indent=1))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--impl", choices=("mpl", "rs", "base"), help=argparse.SUPPRESS)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python-source", type=Path, default=ROOT / "python")
    parser.add_argument("--base-source", type=Path)
    arguments = parser.parse_args()
    sys.exit(worker(arguments) if arguments.impl else main(arguments))
