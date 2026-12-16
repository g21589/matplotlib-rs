"""Titles placed over twins, child Axes and aligned Axes, and
non-antialiased text, on Matplotlib and matplotlib-rs.

Run from the project root (Matplotlib 3.11.2 and the release extension
installed):

    python tests/bench/titles_text.py [--output DIR] [--rounds 5] [--base-source DIR]

Workloads (8 x 6 inch figures at 100 dpi):

- ``twin_titles``: 3 x 3 Axes, each with a line, a ``twinx`` with a line,
  a ``twiny`` whose limits give it an offset text, and left, center and
  right titles;
- ``aligned_titles``: 3 x 3 Axes with titles and ``fig.align_titles()``,
  ticks on top in every other Axes and a ``secondary_xaxis`` with a label
  in the others, and an inset in the middle one;
- ``colorbar_titles``: 2 x 2 images, each with an extended colorbar that
  has a title;
- ``mono_text``: 400 texts with ``antialiased=False`` (sizes 4 to 30
  points, rotated in half of them);
- ``aa_text``: the same texts antialiased, for reference.

A worker measures ``build`` (the figure and the plotting calls), the first
``canvas.draw()`` (``draw``), both (``total``) and the median of ten more
draws (``redraw``).  The printed times are the medians over ``--rounds``
fresh processes per implementation, started in alternating order: ``mpl``
(Matplotlib), ``rs`` (matplotlib_rs) and, with ``--base-source DIR``,
``base`` (another matplotlib_rs: its ``python`` directory with a built
extension).

The RGBA canvases of ``rs`` must be identical to Matplotlib's; the script
exits with status 1 when they are not.  Whether ``base`` is identical is
only reported.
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
WORKLOADS = ("twin_titles", "aligned_titles", "colorbar_titles", "mono_text", "aa_text")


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

    rng = np.random.default_rng(20261216)
    image = rng.random((20, 20))
    texts = [(rng.random(), rng.random(), float(rng.uniform(4, 30)),
              float(rng.uniform(-90, 90)) if i % 2 else 0.0) for i in range(400)]

    def twin_titles():
        fig, axs = plt.subplots(3, 3, figsize=(8, 6), dpi=100)
        for i, ax in enumerate(axs.flat):
            ax.plot([0, 1], [0, 1e6 * (i + 1)])
            ax.twinx().plot([0, 1], [2e7, 0])
            ax.twiny().set_xlim(0, 3e6)
            ax.set_title("Left", loc="left")
            ax.set_title(f"Axes {i}")
            ax.set_title("Right", loc="right")
        return fig

    def aligned_titles():
        fig, axs = plt.subplots(3, 3, figsize=(8, 6), dpi=100)
        for i, ax in enumerate(axs.flat):
            ax.plot([0, 1], [0, i + 1])
            if i % 2:
                ax.xaxis.tick_top()
            else:
                ax.secondary_xaxis("top").set_xlabel("top")
            ax.set_title(f"Axes {i}", loc=("left", "center", "right")[i % 3])
        axs[1, 1].inset_axes([0.55, 0.6, 0.4, 0.5]).plot([0, 1], [1, 0])
        fig.align_titles()
        return fig

    def colorbar_titles():
        fig, axs = plt.subplots(2, 2, figsize=(8, 6), dpi=100)
        for i, ax in enumerate(axs.flat):
            cb = fig.colorbar(ax.imshow(image), ax=ax, extend=("max", "both", "min", "neither")[i],
                              orientation="horizontal" if i == 3 else "vertical")
            cb.ax.set_title("colorbar")
            ax.set_title(f"image {i}")
        return fig

    def text(antialiased):
        fig = plt.figure(figsize=(8, 6), dpi=100)
        for i, (x, y, size, rotation) in enumerate(texts):
            fig.text(x, y, f"text {i} gjpqy", size=size, rotation=rotation, antialiased=antialiased)
        return fig

    def mono_text():
        return text(False)

    def aa_text():
        return text(True)

    t = time.perf_counter()
    fig = locals()[args.workload]()
    t1 = time.perf_counter()
    fig.canvas.draw()
    t2 = time.perf_counter()
    redraws = []
    for _ in range(10):
        t3 = time.perf_counter()
        fig.canvas.draw()
        redraws.append(time.perf_counter() - t3)
    buf = np.asarray(fig.canvas.buffer_rgba())
    print(json.dumps({"build": t1 - t, "draw": t2 - t1, "total": t2 - t,
                      "redraw": statistics.median(redraws),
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
    print(f"{'ms: total / redraw':18}" + "".join(f"{impl:>18}" for impl in impls) + "   canvases")
    for w in workloads:
        row = {impl: {key: statistics.median(run[key] for run in runs)
                      for key in ("build", "draw", "total", "redraw")}
               for impl, runs in results[w].items()}
        canvases = {impl: {run["canvas"] for run in runs} for impl, runs in results[w].items()}
        identical = {impl: canvases[impl] == canvases["mpl"] and len(canvases["mpl"]) == 1
                     for impl in impls if impl != "mpl"}
        failed |= not identical["rs"]
        summary[w] = {"median_seconds": row, "identical_to_matplotlib": identical}
        print(f"{w:18}" + "".join(f"{row[i]['total'] * 1e3:9.1f} /{row[i]['redraw'] * 1e3:6.1f}  "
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
