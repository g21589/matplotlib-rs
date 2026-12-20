"""Verify an installed wheel in a clean environment with NumPy as its only dependency."""
import argparse
import importlib.metadata
import importlib.util
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert importlib.metadata.version("matplotlib-rs") == args.version
    installed = {d.metadata["Name"].lower() for d in importlib.metadata.distributions()}
    extra = installed - {"matplotlib-rs", "numpy", "pip", "setuptools", "wheel"}
    assert not extra, f"Use a clean venv with only the wheel and NumPy installed, not {extra}"
    for name in ("matplotlib", "PIL", "kiwisolver", "contourpy", "fontTools", "cycler",
                 "pyparsing", "dateutil", "packaging"):
        assert importlib.util.find_spec(name) is None, f"{name} is installed"
    import matplotlib_rs
    matplotlib_rs.install()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
    axes[0].plot([1, 2, 3], [1, 4, 9], label=r"$y=x^2$")
    axes[0].legend()
    boxes = axes[1].boxplot(rng.normal(size=(100, 24)), patch_artist=True, notch=True,
                            showmeans=True)
    assert len(boxes["boxes"]) == 24
    boxes["boxes"][0].set_facecolor("red")
    boxes["medians"][0].set_linewidth(2)
    axes[2].contourf(rng.random((10, 10)).cumsum(0), levels=5)
    axes[2].tricontour(rng.random(30), rng.random(30), rng.random(30), colors="k")
    for extension in ("png", "svg", "pdf", "eps", "jpg", "tif", "webp", "gif", "avif"):
        dest = args.output / f"smoke.{extension}"
        fig.savefig(dest)
        assert dest.stat().st_size > 100
    image = plt.imread(args.output / "smoke.png")
    assert image.shape == (300, 1000, 4), image.shape
    assert image[..., :3].min() < 1, "blank image"
    for extension in ("jpg", "tif", "webp", "gif"):  # (AVIF files are written only)
        other = plt.imread(args.output / f"smoke.{extension}")
        assert other.shape[:2] == (300, 1000) and other.dtype == np.uint8, other.shape
    plt.close(fig)
    fig, ax = plt.subplots()
    rows = [dict(group=key, label=label, min=1, q1=2, q2=3, q3=4, max=5,
                 mean=3.2, std=1) for key, label in (("A", "A1"), ("B", "B1"), ("A", "A2"))]
    grouped = ax.grouped_bxp(rows, colors={"A": "teal", "B": "orange"})
    fig.canvas.draw()
    ticks = ax.get_xticklabels()
    assert [tick.get_text() for tick in ticks] == ["A1", "A2", "B1"]
    assert all(tick.get_rotation() == 90 for tick in ticks)
    fills = [box.get_facecolor() for box in grouped["boxes"]]
    assert fills[0] == fills[1] != fills[2]
    plt.close(fig)
    from matplotlib_rs.bxp_report import render

    report = render(dict(whislo=[1], q1=[2], med=[3], q3=[4], whishi=[5],
                         lower_spec=0, upper_spec=6), {"value": [3, 4, 2]})
    assert set(report) == {"chart_without_spec", "chart_with_spec"}
    assert all(data.startswith(b"\x89PNG") for data in report.values())
    assert report["chart_with_spec"] != report["chart_without_spec"]
    third = {m.split(".")[0] for m in sys.modules} - set(sys.stdlib_module_names)
    third -= {"numpy", "matplotlib_rs", "matplotlib", "__main__", "cython_runtime"}
    assert not {m for m in third if not m.startswith("_")}, third
    print(f"Installed wheel {args.version} with NumPy only: mutable and grouped boxplots, constrained "
          f"layout, contours and PNG/SVG/PDF/EPS/JPEG/TIFF/WebP/GIF/AVIF passed")


if __name__ == "__main__":
    main()
