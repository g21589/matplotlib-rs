"""Compare precomputed grouped boxes with one rotated label per box.

Run from the repository root with a release build. --base-source can point to
the python directory of an older matplotlib-rs checkout with its own extension.
Use --mpl to include the upstream Matplotlib bxp + tick_params baseline.
Each worker warms up with one complete plot, then builds a new figure each
round. Compare RGBA on every draw, outside the timed portions.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("set_xticks", "tick_params", "grouped_bxp")


def worker(args):
    if args.worker == "mpl":
        import matplotlib as mpl
        mpl.use("Agg")
        import matplotlib.pyplot as plt
    else:
        sys.path.insert(0, str(ROOT / "python" if args.worker == "grouped_bxp" else args.base_source))
        import matplotlib_rs as mpl
        import matplotlib_rs.pyplot as plt
    import numpy as np

    mpl.rc_file(ROOT / "tests/mplrc/matplotlibrc")
    n = args.groups * args.boxes
    rng = np.random.default_rng(42)
    rows = [dict(group=i // args.boxes, label=f"Box {i+1:05d}", min=x-2.5, q1=x-.7,
                 q2=x, q3=x+.7, max=x+2.5, mean=x+.15, std=1.)
            for i, x in enumerate(rng.normal(0, 2, n))]
    colors = {i: f"C{i % 10}" for i in range(args.groups)}

    def per_group(ax):
        auto = args.worker != "set_xticks"
        positions = np.arange(n) + 1. + .5 * (np.arange(n) // args.boxes)
        for i in range(0, n, args.boxes):
            group = slice(i, i + args.boxes)
            stats = [dict(q1=s["q1"], med=s["q2"], q3=s["q3"], whislo=s["min"],
                          whishi=s["max"], mean=s["mean"], label=s["label"])
                     for s in rows[group]]
            ax.bxp(stats, positions=positions[group], widths=.65, patch_artist=True,
                   showfliers=False, showmeans=True, manage_ticks=auto,
                   boxprops={"facecolor": colors[i // args.boxes]},
                   medianprops={"color": "#202020"},
                   meanprops={"marker": "o", "markersize": 4,
                              "markerfacecolor": "white", "markeredgecolor": "#202020"})
        if auto:
            ax.tick_params(axis="x", labelrotation=90)
        else:
            ax.set_xticks(positions, [s["label"] for s in rows], rotation=90)
            ax.set_xlim(.5, positions[-1] + .5)

    def plot():
        start = perf_counter()
        fig, ax = plt.subplots(figsize=(36, 8), dpi=100)
        fig.subplots_adjust(bottom=.23)
        if args.worker == "grouped_bxp":
            ax.grouped_bxp(rows, colors=colors)
        else:
            per_group(ax)
        built = perf_counter()
        fig.canvas.draw()
        drawn = perf_counter()
        digest = hashlib.sha256(fig.canvas.buffer_rgba()).hexdigest()
        start2 = perf_counter()
        fig.canvas.draw()
        redrawn = perf_counter()
        assert digest == hashlib.sha256(fig.canvas.buffer_rgba()).hexdigest()
        assert len(ax.patches) == n and len(ax.lines) == 6 * n and len(ax.get_xticks()) == n
        plt.close(fig)
        return dict(build=built-start, draw=drawn-built, total=drawn-start,
                    redraw=redrawn-start2, rgba=digest)

    warm = plot()
    runs = []
    for _ in range(args.rounds):
        gc.collect()
        runs.append(plot())
        assert warm["rgba"] == runs[-1]["rgba"]
    print(json.dumps(runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=30)
    parser.add_argument("--boxes", type=int, default=180, help="boxes per group")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--base-source", type=Path, default=ROOT / "python")
    parser.add_argument("--mpl", action="store_true")
    parser.add_argument("--worker", choices=(*VARIANTS, "mpl"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.groups, args.boxes, args.rounds) < 1:
        parser.error("groups, boxes and rounds must be positive")
    if args.worker:
        return worker(args)
    summary = {}
    hashes = set()
    variants = ("mpl", *VARIANTS) if args.mpl else VARIANTS
    for variant in variants:
        cmd = [sys.executable, __file__, *sys.argv[1:], "--worker", variant]
        rows = json.loads(subprocess.check_output(cmd, text=True))
        hashes.update(row["rgba"] for row in rows)
        times = {k: median(row[k] for row in rows) for k in ("build", "draw", "total", "redraw")}
        summary[variant] = times
        print(f"{variant:12s}", *(f"{k} {v*1000:.1f} ms" for k, v in times.items()), flush=True)
    if len(hashes) != 1:
        raise SystemExit("RGBA canvases differ")
    print("Identical RGBA:", hashes.pop())
    for variant in variants[:-1]:
        print(f"Speedup vs {variant}: ",
              *(f"{k} {summary[variant][k] / summary['grouped_bxp'][k]:.2f}x"
                for k in ("total", "draw", "redraw")))


if __name__ == "__main__":
    main()
