"""Reading ticks, and the layouts and draws that read them, on Matplotlib
and matplotlib-rs.

Run from the project root (Matplotlib 3.11.2 and the release extension
installed):

    python tests/bench/tick_reads.py [--output DIR] [--rounds 5] [--base-source DIR]

Workloads:

- ``many_ticks``: a 30 x 4 inch figure with 5,400 labelled x ticks
  (``set_xticks`` with labels); the work is ``tight_layout()`` and a
  ``savefig(bbox_inches="tight")`` to PNG;
- ``grid_layout``: 4 x 4 Axes with a line, a title and axis labels each; the
  work is ``tight_layout()``;
- ``tick_reads``: one Axes with a line; the work is 2,000 rounds of
  ``get_ticks_position()`` of both axes, ``majorTicks``,
  ``get_major_ticks(5)`` and ``get_tick_padding()``, before the first draw;
- ``held_ticks``: one Axes with the major ticks of both axes held; the work
  is 20 moves of the x limits, each followed by a draw and a read of the
  held tick labels;
- ``tick_parts``: one drawn Axes with the major x ticks held; the work is
  500 rounds of reading each tick's location, pad, direction, tick line and
  grid line data and label text;
- ``changed_reads``: one Axes with a line and 3 major x ticks held; the work
  is 2,000 rounds of a change of the line width (none of the ticks) and a
  read of ``get_ticks_position()`` and of the tick line data of the held
  ticks, before the first draw.

A worker measures ``build`` (the figure and the plotting calls), ``work``,
the ``draw`` after it and ``total``.  The printed times are the medians over
``--rounds`` fresh processes per implementation, started in alternating
order: ``mpl`` (Matplotlib), ``rs`` (matplotlib_rs) and, with
``--base-source DIR``, ``base`` (another matplotlib_rs: its ``python``
directory with a built extension).

The RGBA canvases of ``rs`` and what its ticks read (in ``held_ticks``,
``tick_parts`` and ``changed_reads``) must be identical to Matplotlib's; the
script exits with status 1 when they are not.  Whether ``base`` is identical
is only reported.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
WORKLOADS = ("many_ticks", "grid_layout", "tick_reads", "held_ticks", "tick_parts",
             "changed_reads")
PHASES = ("build", "work", "draw", "total")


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
    read = []

    def many_ticks():
        n = 5400
        fig, ax = plt.subplots(figsize=(30, 4), dpi=100)
        x = np.arange(n)
        ax.plot(x, np.sin(x / 50))
        ax.set_xticks(x, [f"L{i}" for i in range(n)], rotation=90, fontsize=2)

        def work():
            fig.tight_layout()
            fig.savefig(io.BytesIO(), format="png", bbox_inches="tight")
        return fig, work

    def grid_layout():
        fig, axs = plt.subplots(4, 4, figsize=(8, 6), dpi=100)
        for i, ax in enumerate(axs.flat):
            ax.plot([0, 1], [0, 10 ** i])
            ax.set_title(f"Axes {i}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
        return fig, fig.tight_layout

    def tick_reads():
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        ax.plot([0, 10], [0, 1])

        def work():
            for _ in range(2000):
                ax.xaxis.get_ticks_position()
                ax.yaxis.get_ticks_position()
                ax.xaxis.majorTicks
                ax.xaxis.get_major_ticks(5)
                ax.yaxis.get_tick_padding()
        return fig, work

    def held_ticks():
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        ax.plot(np.arange(100), np.sin(np.arange(100) / 10))
        ticks = ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks()

        def work():
            for i in range(20):
                ax.set_xlim(i, 30 + 2 * i)
                fig.canvas.draw()
                read.append([t.label1.get_text() for t in ticks])
        return fig, work

    def tick_parts():
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        ax.plot([0, 10], [0, 1])
        fig.canvas.draw()
        ticks = ax.xaxis.get_major_ticks()

        def work():
            for _ in range(500):
                parts = [(t.get_loc(), t.get_pad(), t.get_tickdir(), t.tick1line.get_xdata(),
                          t.gridline.get_xdata(), t.label1.get_text()) for t in ticks]
            # (as numbers: the types of these sometimes differ from Matplotlib's)
            read.append([[float(loc), float(pad), tickdir, [float(v) for v in tick],
                          [float(v) for v in grid], text]
                         for loc, pad, tickdir, tick, grid, text in parts])
        return fig, work

    def changed_reads():
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        (line,) = ax.plot([0, 10], [0, 1])
        ticks = ax.xaxis.get_major_ticks(3)

        def work():
            for i in range(2000):
                line.set_linewidth(1 + i % 2)
                position = ax.xaxis.get_ticks_position()
                data = [t.tick1line.get_xdata() for t in ticks]
            read.append([position, [[float(v) for v in d] for d in data]])
        return fig, work

    t = time.perf_counter()
    fig, work = locals()[args.workload]()
    t1 = time.perf_counter()
    work()
    t2 = time.perf_counter()
    fig.canvas.draw()
    t3 = time.perf_counter()
    buf = np.asarray(fig.canvas.buffer_rgba())
    print(json.dumps({"build": t1 - t, "work": t2 - t1, "draw": t3 - t2, "total": t3 - t,
                      "canvas": hashlib.sha256(buf.tobytes()).hexdigest(),
                      "read": hashlib.sha256(json.dumps(read).encode()).hexdigest()}))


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
    print(f"{'ms: total / work':18}" + "".join(f"{impl:>20}" for impl in impls) + "   canvases and reads")
    for w in workloads:
        row = {impl: {key: statistics.median(run[key] for run in runs) for key in PHASES}
               for impl, runs in results[w].items()}
        outputs = {impl: {(run["canvas"], run["read"]) for run in runs}
                   for impl, runs in results[w].items()}
        identical = {impl: outputs[impl] == outputs["mpl"] and len(outputs["mpl"]) == 1
                     for impl in impls if impl != "mpl"}
        failed |= not identical["rs"]
        summary[w] = {"median_seconds": row, "identical_to_matplotlib": identical}
        print(f"{w:18}" + "".join(f"{row[i]['total'] * 1e3:10.1f} /{row[i]['work'] * 1e3:7.1f}  "
                                   for i in impls)
              + "   " + ", ".join(f"{impl} {'identical' if same else 'DIFFERENT'}"
                                  for impl, same in identical.items()))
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
