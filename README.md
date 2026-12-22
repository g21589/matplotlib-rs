<h1 align="center">
  <img src="https://raw.githubusercontent.com/g21589/matplotlib-rs/HEAD/docs/brand/wordmark.svg" width="420" alt="matplotlib-rs">
</h1>

<p align="center">
  Matplotlib’s Python API with a Rust rendering core.<br>
  <a href="https://pypi.org/project/matplotlib-rs/">PyPI</a> ·
  <a href="https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/comparison.md">Benchmarks</a> ·
  <a href="https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/guide.md">Guide</a> ·
  <a href="https://github.com/g21589/matplotlib-rs/releases">Releases</a> ·
  <a href="https://github.com/g21589/matplotlib-rs/blob/HEAD/README.zh-TW.md">繁體中文</a>
</p>

## Run an existing script

Keep your `pyplot` calls and figure code. Install matplotlib-rs and run your script in a fresh Python process.

```bash
python -m pip install matplotlib-rs
python -m matplotlib_rs plot.py
```

Requires **Python 3.10+**. The only runtime dependency is **NumPy 1.25+**. Prebuilt wheels cover CPython 3.10–3.15 on Linux (glibc 2.28+) and Windows, both x86-64.

To switch inside a script, call `install()` before importing `matplotlib` or `mpl_toolkits`.

```python
import matplotlib_rs
matplotlib_rs.install()

import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot([1, 4, 2, 6], "o-", color="#087e83")
fig.savefig("plot.png", dpi=150)
plt.close(fig)
```

For new code, you can use `import matplotlib_rs.pyplot as plt` directly.

Starting with 0.1.4, you can turn columns of precomputed statistics into
[two dense boxplot PNGs](https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/guide.md#dense-boxplot-reports)
with and without specification limits.

## Speed and memory

We compared **matplotlib-rs 0.1.4** with **Matplotlib 3.11.2** across all 37 plot types in Matplotlib’s index. All 37 canvases matched pixel for pixel. First renders were faster for 31 types, and 30 used less peak memory. The six slower types were `plot_trisurf`, `plot_surface`, `fill_between3d`, `tripcolor`, `plot_wireframe` and `quiver3d`. In a [15-round rerun][slower], `plot_surface` stayed clearly slower (0.85×), no other 3D type was more than 9% slower, and `tripcolor` was faster.

Across plot types, the median speedup was **1.40×** and the median peak memory saving was **8.6%**.

| Chart | Speedup | Peak RSS |
| --- | ---: | ---: |
| Bar · 20,000 bars | **348.06×** | 71.9% less |
| 2D histogram · 2M points | **4.12×** | 38.5% less |
| Scatter · 200k varying sizes and colors | **2.15×** | 14.0% more |
| Scatter · 1M uniform points | **2.83×** | 18.8% less |
| Line · 1M points | **1.65×** | 7.1% more |
| 3D bar · 400 bars | **1.11×** | 4.6% more |
| 3D surface · 80 × 80 grid | **0.87×** | 2.5% less |

For 20,000 bars, first render time fell from **11.70 s to 33.6 ms** and peak memory from **277.3 to 77.9 MiB**. The Rust renderer can draw bars directly from arrays and create individual Python objects on demand.

A ratio below 1× means slower. Each result is the median of five fresh processes on a Linux VM with four vCPUs. Time covers figure creation through the first 800 × 600 Agg draw, excluding imports and data generation. Peak RSS includes both.

<details>
<summary>Compare speed and peak memory across 37 plot types</summary>

![Speedup and peak RSS saved for each plot type](https://raw.githubusercontent.com/g21589/matplotlib-rs/HEAD/docs/benchmarks/comparison.png)

</details>

[Full results for 37 plot types, 8 variants and 75 scripts][bench] · [Raw measurements][data]

## Compatibility

Tests focus on non-interactive rendering with `text.hinting: no_hinting`. Default Matplotlib hinting can change text and layout. In 0.1.3, these differences are limited to fonts that FreeType autohints, such as STIX, and in CFF fonts. In [75 separate scripts][bench], 0.1.4 matched Matplotlib in every one.

See the [guide][guide] for optional dependencies, image formats, grouped boxplots, configuration and development.

Independent of the Matplotlib project. Distributed under [PSF-2.0][license] with [third-party notices][notices].

[bench]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/comparison.md
[slower]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/comparison.md#still-slower
[data]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/comparison.json
[guide]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/guide.md
[license]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_MATPLOTLIB
[notices]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/guide.md#license
