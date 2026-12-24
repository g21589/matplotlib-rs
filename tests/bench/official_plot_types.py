"""Time the scripts of Matplotlib's official "plot types" gallery.

Each script runs in a process of its own that has imported everything and run
it once.  A run is timed from its first line to the finished PNG of its figure
(at the resolution of the official style), in two parts: the data that the
script computes with NumPy before it makes the figure, and the plotting.

    python tests/bench/official_plot_types.py matplotlib-3.11.2/galleries/plot_types

takes the scripts from Matplotlib's source distribution.  ``--impl
matplotlib`` times Matplotlib itself, and ``--output`` also saves the PNG files
and the times.
"""
import argparse
import ast
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def run(impl, script, repeat, png):
    """Print the times (data, plotting) of *repeat* runs of *script* in ms."""
    if impl == "matplotlib_rs":
        import matplotlib_rs
        matplotlib_rs.install()
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.show = lambda: None
    # (one script draws other points in each run)
    default_rng = np.random.default_rng
    np.random.default_rng = lambda seed=19680801: default_rng(seed)

    # The data ends where the script makes its figure.
    body = ast.parse(script.read_text(encoding="utf-8")).body
    makes_figure = next(i for i, node in enumerate(body) if ".subplots(" in ast.unparse(node))
    data, plotting = (compile(ast.Module(nodes, []), str(script), "exec")
                      for nodes in (body[:makes_figure], body[makes_figure:]))
    os.chdir(script.parent)
    defaults = dict(matplotlib.rcParams)
    times = []
    for _ in range(repeat + 1):
        matplotlib.rcParams.update(defaults)
        np.random.seed(19680801)
        names = {"__name__": "__main__"}
        file = io.BytesIO()
        start = time.perf_counter()
        exec(data, names)
        middle = time.perf_counter()
        exec(plotting, names)
        plt.savefig(file, format="png")
        end = time.perf_counter()
        plt.close("all")
        times.append(((middle - start) * 1e3, (end - middle) * 1e3))
    if png is not None:
        png.write_bytes(file.getvalue())
    print(json.dumps(times[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gallery", type=Path, help="the directory galleries/plot_types")
    parser.add_argument("--impl", choices=["matplotlib_rs", "matplotlib"],
                        default="matplotlib_rs")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--output", type=Path, help="a directory for the PNG files and times")
    parser.add_argument("--script", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.script is not None:
        png = args.output and (args.output / args.script.stem).with_suffix(".png")
        run(args.impl, args.script.resolve(), args.repeat, png)
        return

    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        args.output = args.output.resolve()
    results = {}
    print(f"{'milliseconds':32}{'data':>8}{'plotting':>10}{'total':>8}")
    for script in sorted(args.gallery.glob("*/*.py")):
        command = [sys.executable, __file__, str(args.gallery), "--impl", args.impl,
                   "--repeat", str(args.repeat), "--script", str(script)]
        if args.output is not None:
            command += ["--output", str(args.output)]
        times = json.loads(subprocess.run(
            command, check=True, capture_output=True, text=True).stdout.splitlines()[-1])
        name = f"{script.parent.name}/{script.stem}"
        data, plotting = (statistics.median(column) for column in zip(*times))
        total = statistics.median(sum(row) for row in times)
        results[name] = {"data": round(data, 3), "plotting": round(plotting, 3),
                         "total": round(total, 3)}
        print(f"{name:32}{data:8.2f}{plotting:10.2f}{total:8.2f}", flush=True)
    if args.output is not None:
        (args.output / f"{args.impl}.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
