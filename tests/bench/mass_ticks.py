"""Time drawing axes with very many ticks, very many boxes and an empty figure.

    python tests/bench/mass_ticks.py --base-source /path/to/other/python [--rounds 5] [--mpl] [CASE ...]

Each case runs in a fresh process per round, the versions taking turns.
Prints, for each case and version, the median time of the first draw and of
a draw again (nothing changed), and a hash of the canvas (equal hashes:
equal pixels).  ``--mpl`` times Matplotlib too.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve()


def ticks(plt, np, n, grid=True, scale="linear"):
    fig, ax = plt.subplots(figsize=(36, 12), dpi=100)
    ax.set_xscale(scale)
    ax.plot([1, n], [0, 1])
    ax.set_xticks(np.arange(1, n + 1))
    ax.grid(grid)
    return fig


def boxes(plt, np, n, ticks=False):
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(36, 12), dpi=100)
    ax.boxplot([rng.normal(size=20) for _ in range(n)], patch_artist=True)
    if ticks:
        ax.grid(True)
    else:
        ax.set_xticks([])
    return fig


def ordinary(plt, np):
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    x = np.linspace(0, 10, 500)
    axs[0, 0].plot(x, np.sin(x), label="s")
    axs[0, 0].legend()
    axs[0, 1].scatter(x, np.cos(x))
    axs[1, 0].bar(range(10), range(10))
    axs[1, 1].hist(np.random.default_rng(1).normal(size=1000), 30)
    return fig


CASES = {
    "100 ticks": lambda *a: ticks(*a, 100),
    "1000 ticks": lambda *a: ticks(*a, 1000),
    "10000 ticks": lambda *a: ticks(*a, 10000),
    "10000 ticks, no grid": lambda *a: ticks(*a, 10000, False),
    "2000 ticks, log": lambda *a: ticks(*a, 2000, True, "log"),
    "5400 boxes": lambda *a: boxes(*a, 5400),
    "50000 boxes": lambda *a: boxes(*a, 50000),
    "5400 boxes, ticks, grid": lambda *a: boxes(*a, 5400, True),
    "ordinary 2x2": ordinary,
    "empty figure": lambda plt, np: plt.figure(figsize=(36, 12), dpi=100),
}


def measure(source, name):
    if source != "mpl":
        sys.path.insert(0, source)
        import matplotlib_rs
        matplotlib_rs.install()
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig = CASES[name](plt, np)
    times = []
    # (Matplotlib takes seconds for each draw of the large cases)
    while len(times) < 4 or (len(times) < 26 and sum(times) < 2000):
        t = time.perf_counter()
        fig.canvas.draw()
        times.append(1e3 * (time.perf_counter() - t))
    print(json.dumps({"first": times[0], "again": statistics.median(times[1:]),
                      "canvas": hashlib.sha256(fig.canvas.buffer_rgba()).hexdigest()[:12]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    parser.add_argument("--base-source", help="python directory of the version to compare with")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--mpl", action="store_true")
    parser.add_argument("--measure", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        return measure(*args.measure)
    versions = {"new": str(HERE.parents[2] / "python")}
    if args.base_source:
        versions = {"base": str(Path(args.base_source).resolve()), **versions}
    if args.mpl:
        versions = {"mpl": "mpl", **versions}
    print(f"{'case':26}{'version':9}{'first ms':>10}{'again ms':>10}  canvas")
    for name in args.cases or CASES:
        runs = {v: [] for v in versions}
        for i in range(args.rounds):
            for v in list(versions)[::1 if i % 2 else -1]:
                out = subprocess.run([sys.executable, str(HERE), "--measure", versions[v], name],
                                     check=True, stdout=subprocess.PIPE, text=True).stdout
                runs[v].append(json.loads(out.splitlines()[-1]))
        for v, r in runs.items():
            first, again = (statistics.median(x[k] for x in r) for k in ("first", "again"))
            print(f"{name:26}{v:9}{first:10.1f}{again:10.1f}  {' '.join(sorted({x['canvas'] for x in r}))}", flush=True)


if __name__ == "__main__":
    main()
