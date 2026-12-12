"""Exercise long-lived caches, repeated draws and figure lifetimes in one process.

Use a fresh process for each scenario. RSS includes native allocations and
the Python allocator's retained arenas. Object counts are after a full GC.
"""
import argparse
import gc
import io
import json
import os
from pathlib import Path
import sys
import tracemalloc
import weakref


def rss_mib():
    try:
        with open("/proc/self/status") as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 2)
    except OSError:
        pass  # No current RSS available on this platform.


def snapshot(count):
    gc.collect()
    result = dict(count=count, rss_mib=rss_mib(), tracked=len(gc.get_objects()),
                  garbage=len(gc.garbage))
    if tracemalloc.is_tracing():
        result["python_mib"] = round(tracemalloc.get_traced_memory()[0] / 2**20, 3)
    return result


def alias_load(batches, batch_size):
    """Repeated installs must not accumulate finders or module aliases."""
    import matplotlib_rs as mpl

    initial_path = sys.meta_path.copy()

    def cycle():
        mpl.install()
        mpl.install()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if matplotlib is not mpl or plt.get_backend().lower() != "agg":
            raise SystemExit("incorrect import alias or backend")
        mpl.uninstall()
        if sys.meta_path != initial_path or any(
                name == "matplotlib" or name.startswith("matplotlib.") for name in sys.modules):
            raise SystemExit("import hook or alias survived uninstall")

    cycle()
    for count in range(0, batches * batch_size + 1, batch_size):
        if count:
            for _ in range(batch_size):
                cycle()
        yield dict(snapshot(count), modules=len(sys.modules), finders=len(sys.meta_path))


def cache_load(batches, batch_size):
    import matplotlib_rs as mpl
    from matplotlib_rs.backends.backend_agg import RendererAgg
    from matplotlib_rs.font_manager import FontProperties
    from matplotlib_rs import _foreign, colors
    import numpy as np

    renderer = RendererAgg(100, 100, 80)
    fp = FontProperties()
    renderer.get_text_width_height_descent("X", fp, False)
    values = np.array([1., 20.])
    yield snapshot(0)
    for start in range(0, batches * batch_size, batch_size):
        for i in range(start, start + batch_size):
            size = 10 + i * .0001
            renderer.get_text_width_height_descent(f"varied{i}", fp, False)
            renderer.get_text_width_height_descent("X", FontProperties(size=size), False)
            _foreign._fontprops((["sans-serif"], "normal", "normal", 400,
                                 "normal", size, None, "dejavusans"))
            colors.to_rgba((i / (batches * batch_size), 0, .6))
            mpl._rs_scale_transform("log", (1.01 + i * .001, 1), values)
        yield dict(snapshot(start + batch_size), colors=len(colors._colors_full_map.cache),
                   fontprops=len(_foreign._FONTPROPS), scales=len(mpl._rs_scale_transforms))


def plot_load(batches, batch_size, update):
    import matplotlib_rs as mpl
    mpl.install()
    import matplotlib.pyplot as plt
    import numpy as np

    def create(i):
        fig, ax = plt.subplots(figsize=(4, 3))
        x = np.arange(100_000)
        line, = ax.plot(x, np.sin(x * .0001))
        points = ax.scatter(x[::20], np.cos(x[::20] * .0001), s=1)
        if i % 3 == 0:
            ax.legend(["line", "scatter"])
        if i % 5 == 0:
            fig.savefig(io.BytesIO(), format="png")
        fig.canvas.draw()
        if update:
            return fig, line, x
        refs = [weakref.ref(obj) for obj in
                (fig, ax, fig.canvas, fig.canvas.get_renderer(), line, points, x,
                 line.get_xydata(), points.get_offsets())]
        plt.close(fig)
        return refs

    if update:
        fig, line, x = create(0)
    else:
        create(0)
    yield snapshot(0)
    for start in range(0, batches * batch_size, batch_size):
        references = []
        for i in range(start, start + batch_size):
            if update:
                references.extend((weakref.ref(line.get_ydata()), weakref.ref(line.get_xydata())))
                line.set_ydata(np.sin(x * .0001 + i / 100))
                line.axes.set_title(f"Frame {i}")
                fig.canvas.draw()
            else:
                references.extend(create(i))
        sample = snapshot(start + batch_size)
        sample["checked"] = len(references)
        sample["alive"] = sum(ref() is not None for ref in references)
        sample["open"] = len(plt.get_fignums())
        yield sample
    if update:
        refs = [weakref.ref(obj) for obj in (fig, fig.canvas, line, x, line.get_xydata())]
        plt.close(fig)
        del fig, line, x
        gc.collect()
        if any(ref() is not None for ref in refs):
            raise SystemExit("surviving references after closing updated plot")
    if plt.get_fignums():
        raise SystemExit("unclosed figures")


def cycle_load(batches, batch_size):
    """Count closed figures retained by each kind of native artist reference."""
    import matplotlib_rs.pyplot as plt
    from matplotlib_rs.patches import Circle
    from matplotlib_rs.transforms import Affine2D

    def draw(clip):
        fig, ax = plt.subplots(figsize=(2, 2))
        line, = ax.plot([0, 1], [.5, .5])
        if clip:
            patch = Circle((.5, .5), .2)
            ax.add_patch(patch)
            line.set_clip_path(patch)
        else:
            transform = Affine2D()
            transform.figure = fig
            line.set_transform(transform + ax.transData)
        fig.canvas.draw()
        plt.close(fig)
        return weakref.ref(fig)

    yield snapshot(0)
    for start in range(0, batches * batch_size, batch_size):
        clips = [draw(True) for _ in range(batch_size)]
        transforms = [draw(False) for _ in range(batch_size)]
        sample = snapshot(start + batch_size)
        sample["clip_alive"] = sum(ref() is not None for ref in clips)
        sample["transform_alive"] = sum(ref() is not None for ref in transforms)
        sample["alive"] = sample["clip_alive"] + sample["transform_alive"]
        sample["checked"] = len(clips) + len(transforms)
        yield sample


def chart_load(batches, batch_size):
    """Exercise the full-size benchmarks in one long-running interpreter."""
    import basic_charts as charts
    import matplotlib_rs as mpl
    mpl.install()
    import matplotlib.pyplot as plt
    import numpy as np

    charts.np = np  # Same setup and data as basic_charts.worker.
    mpl.rc_file(charts.ROOT / "tests/mplrc/matplotlibrc")

    def draw(n, fn):
        plot = fn(np.random.default_rng(20261031), n)
        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        plot(ax)
        fig.canvas.draw()
        fig.canvas.draw()
        fig.savefig(io.BytesIO(), format="png")
        refs = [weakref.ref(obj) for obj in
                (fig, ax, fig.canvas, fig.canvas.get_renderer(), *ax.get_children())]
        plt.close(fig)
        return refs

    count = 0
    yield snapshot(count)
    for _ in range(batches):
        for name, (n, fn) in charts.CASES.items():
            refs = [ref for _ in range(batch_size) for ref in draw(n, fn)]
            count += batch_size
            yield dict(snapshot(count), chart=name, checked=len(refs),
                       alive=sum(ref() is not None for ref in refs))
    if plt.get_fignums():
        raise SystemExit("unclosed figures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["aliases", "caches", "charts", "close", "update", "cycles"])
    parser.add_argument("--batches", type=int, help="default 10, or one complete pass for charts")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--tracemalloc", action="store_true", help="slow, track Python allocations")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batches is None:
        args.batches = 1 if args.case == "charts" else 10
    if args.batch_size is None:
        args.batch_size = {"aliases": 1000, "caches": 3000, "charts": 1, "close": 20,
                           "update": 100, "cycles": 10}[args.case]
    if args.batch_size < 1 or args.batches < 1:
        parser.error("counts must be positive")
    if args.case == "aliases":
        samples = alias_load(args.batches, args.batch_size)
    elif args.case == "caches":
        samples = cache_load(args.batches, args.batch_size)
    elif args.case == "charts":
        samples = chart_load(args.batches, args.batch_size)
    elif args.case == "cycles":
        samples = cycle_load(args.batches, args.batch_size)
    else:
        samples = plot_load(args.batches, args.batch_size, args.case == "update")
    results = []
    for sample in samples:
        if args.tracemalloc and not results:
            tracemalloc.start()
        print(sample, flush=True)
        results.append(sample)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = dict(case=args.case, python=sys.version.split()[0],
                      redraw_cache=os.environ.get("MPLRS_REDRAW_CACHE") == "1",
                      tracemalloc=args.tracemalloc, samples=results)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if any(r.get("alive") or r.get("garbage") for r in results):
        raise SystemExit("surviving figure references or uncollectable objects")


if __name__ == "__main__":
    main()
