"""Render the 37 plot types from chart_comparison.py with the installed wheel."""
import argparse
import json
from pathlib import Path
from statistics import median

# One representative per entry in the Matplotlib 3.11.2 plot types index.
GROUPS = {
    "Basic": ("line", "scatter", "bar", "stem", "fill_between", "stackplot", "stairs"),
    "Statistics": ("hist", "boxplot", "errorbar", "violinplot", "eventplot", "hist2d",
                   "hexbin", "pie", "ecdf"),
    "Arrays": ("imshow", "pcolormesh", "contour", "contourf", "barbs", "quiver", "streamplot"),
    "Triangulation": ("tricontour", "tricontourf", "tripcolor", "triplot"),
    "3D": ("bar3d", "fill_between3d", "plot3d", "quiver3d", "scatter3d", "stem3d",
           "plot_surface", "plot_trisurf", "voxels", "plot_wireframe"),
}


def metrics(result):
    rows = result["samples"]
    mpl, rs = (median(r["ms"] for r in rows[i]) for i in ("mpl", "rs"))
    base, peak = (median(r["peak_kib"] for r in rows[i]) / 1024 for i in ("mpl", "rs"))
    return mpl, rs, base, peak, mpl / rs, 100 * (1 - peak / base)


def render(report, path):
    import matplotlib_rs as mpl
    mpl.use("Agg")
    import matplotlib_rs.pyplot as plt

    records = {**report["large"], **report["extra"]}
    rows = []
    for group, names in GROUPS.items():
        for name in names:
            if not records[name]["identical"]:
                raise ValueError(f"{name} produced different pixels")
            speed, saved = metrics(records[name])[-2:]
            rows.append((group, name, speed, saved))

    ink, gray, grid = "#0b1c41", "#526582", "#dde6ec"
    good, bad = "#007872", "#c3421a"
    fig = plt.figure(figsize=(12, 16), facecolor="white")
    fig.text(.035, .964, "First render by plot type", fontsize=23, weight="bold", color=ink)
    pkg = report["packages"]
    caption = (f"matplotlib-rs {pkg['matplotlib-rs']} vs Matplotlib {pkg['matplotlib']}    ·    "
               f"800 × 600 Agg    ·    Median of {report['rounds']} runs")
    fig.text(.036, .938, caption, fontsize=13, color=gray)

    # Each row shares one y coordinate across the labels and both axes.
    def column(left, width, title):
        ax = fig.add_axes((left, .052, width, .825))
        ax.set_ylim(len(rows) - .5, -.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=8, colors=gray, labelsize=11)
        fig.text(left, .908, title, size=14, color=ink, weight="bold")
        for i in range(1, len(rows)):
            if rows[i][0] != rows[i - 1][0]:
                ax.axhline(i - .5, color=grid, lw=1)
        return ax

    label = column(.036, .265, "Chart")
    label.set_xticks([])
    speed_ax = column(.315, .242, "Speedup   /   log scale")
    speed_ax.set_xscale("log")
    speed_ax.set_xticks([1, 2, 10, 100, 500], ["1×", "2×", "10×", "100×", "500×"])
    speed_ax.minorticks_off()
    memory_ax = column(.68, .20, "Peak RSS saved")
    memory_ax.set_xticks([-25, 0, 25, 50, 75], ["−25%", "0", "25%", "50%", "75%"])

    for ax, ref, index in [(speed_ax, 1, 2), (memory_ax, 0, 3)]:
        ax.grid(axis="x", color=grid, lw=.8)
        ax.axvline(ref, color="#8193a5", lw=1.2)
        values = [row[index] for row in rows]
        colors = [good if v >= ref else bad for v in values]
        ax.hlines(range(len(rows)), ref, values, color=colors, lw=2.7)
        ax.scatter(values, range(len(rows)), color=colors, s=40, zorder=3)
        for i, v in enumerate(values):
            text = f"{v:.2f}×" if index == 2 else f"{v:.1f}%"
            ax.text(1.045, i, text, transform=ax.get_yaxis_transform(),
                    va="center", color=colors[i], size=12, weight="bold")

    for i, (group, name, _, _) in enumerate(rows):
        if not i or rows[i - 1][0] != group:
            label.text(0, i, group, color=gray, size=10, va="center")
        label.text(.41, i, "plot" if name == "line" else name, va="center",
                   size=12, color=ink, family="DejaVu Sans Mono")
    fig.text(.036, .019, "Below 1× means slower. Negative savings mean more memory. "
             "Peak RSS includes imports and input data.", color=gray, size=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    render(json.loads(args.report.read_text()), args.image)
