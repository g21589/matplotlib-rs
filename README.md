# matplotlib-rs

**Matplotlib with a Rust rendering core.** Your existing Matplotlib code runs unchanged and produces the same pixels, usually much faster. NumPy is the only dependency.

[![PyPI](https://img.shields.io/pypi/v/matplotlib-rs?label=PyPI)][pypi]
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)][pypi]
[![CI](https://github.com/g21589/matplotlib-rs/actions/workflows/ci.yml/badge.svg)][ci]
[![License: PSF-2.0](https://img.shields.io/badge/license-PSF--2.0-green)][license]

English · [繁體中文][readme-zh]

matplotlib-rs rewrites Matplotlib's rendering pipeline in Rust and keeps the Matplotlib 3.11 Python API on top of it. The Rust code covers Agg rasterization, font loading and text layout, the figure/axes/artist model, image resampling and image file codecs. Scripts written for Matplotlib run as-is, and across the project's test suite their output matches Matplotlib 3.11.2 pixel for pixel.

```python
import matplotlib_rs
matplotlib_rs.install()           # from now on, `import matplotlib` loads matplotlib-rs

import matplotlib.pyplot as plt   # your existing code, unchanged
```

[Installation](#installation) · [Quick start](#quick-start) · [Performance](#performance) · [Compatibility](#compatibility) · [Configuration](#configuration) · [Verification](#verification) · [Development](#development)

## Highlights

- **New in [0.1.2][rn-012].** Large [bar charts and histograms][bench-lazy-bars] and [multi-line plots][bench-lazy-lines] now create individual Python objects on demand. Automatic legend placement works directly with the underlying arrays.
- **[0.1.1][rn-011].** Pie charts with many wedges and violin plots with many violins build and draw 2.3–2.6× faster, and line-type and mesh charts build up to 1.4× faster ([benchmarks][bench-011]).
- **[0.1.0][rn-010].** [Faster imports and bounded caches](#startup-and-memory), fixes for retained figures, and [optional reuse of unchanged Agg frames](#reusing-static-agg-frames).
- **[Grouped boxplots](#grouped-boxplots-from-summary-statistics).** Draw boxes from summary statistics with a shared fill per group and a vertical label for every box.
- **Drop-in replacement.** It implements the Matplotlib 3.11 API, both `pyplot` and the object-oriented interface. A single call makes `import matplotlib` and `import mpl_toolkits` load matplotlib-rs. You can also run an unmodified script with `python -m matplotlib_rs script.py`.
- **Identical output.** In every test case, PNG output is pixel-identical to Matplotlib 3.11.2, and SVG, PDF and EPS output matches the reference content.
- **Fast.** A bar chart with 20,000 bars is built and drawn about 300× faster than with Matplotlib. A typical 2 × 2 figure with legends saves 7.7× faster, and 50,000 boxplots draw over 300× faster. Rasterization, colormapping, resampling, histograms, contours and PNG compression all run on multiple threads.
- **Only NumPy.** You don't need Pillow, kiwisolver or ContourPy. Image files are read and written in Rust. The Rust ports of kiwi and of ContourPy's default algorithm, and the bundled qhull, reproduce the original results bit for bit.
- **Checked before every release.** A release goes out only after the full CI suite passes, every wheel works in a clean environment that has only NumPy, and a performance check passes.

## Installation

```bash
python -m pip install --upgrade matplotlib-rs
```

| Platform | Support |
| --- | --- |
| Linux x86_64 (glibc ≥ 2.28), CPython 3.10–3.15 | Prebuilt wheels, tested in CI and in every release |
| Windows x86_64, CPython 3.10–3.15 | Prebuilt wheels, tested in CI (3.11, 3.14 and 3.15) and in every release |
| Other platforms and Python versions | Builds from the source distribution, but hasn't been tested yet |

The only runtime dependency is **NumPy ≥ 1.25**. In a fresh environment, installing adds only `matplotlib-rs` and `numpy`.

Two features need optional packages, which you can add with `pip install "matplotlib-rs[full]"`:

| Feature | Package |
| --- | --- |
| Type 42 font embedding (`pdf.fonttype` or `ps.fonttype` set to `42`) | fontTools |
| The `serial`, `threaded` and `mpl2005` contour algorithms (`mpl2014`, the default, is built in) | ContourPy |

If one of these packages is missing, the feature raises an `ImportError` that explains what to install. Features that rely on external programs, such as usetex, GUI backends and movie writers, still need those programs.

**Building from source** needs a stable Rust toolchain and a C compiler (gcc or clang on Linux, MSVC on Windows). pip uses maturin to compile the Rust extension and the bundled qhull:

```bash
git clone --branch v0.1.2 https://github.com/g21589/matplotlib-rs.git
cd matplotlib-rs
python -m pip install .
```

PyPI and [GitHub Releases][releases] carry the same tested files. Each GitHub release also includes the source distribution, the raw benchmark records and a `SHA256SUMS` file.

## Quick start

```python
import matplotlib_rs

# Call this before anything imports matplotlib or mpl_toolkits.
matplotlib_rs.install()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot([1, 2, 3], [1, 4, 9], marker="o", label="y = x²")
ax.set(xlabel="x", ylabel="y", title="matplotlib-rs")
ax.legend()
fig.savefig("example.png", dpi=150)
plt.close(fig)
```

There are three ways to use matplotlib-rs:

| Approach | When to use it |
| --- | --- |
| `matplotlib_rs.install()` and then `import matplotlib` | Existing code and third-party libraries that import `matplotlib` |
| `python -m matplotlib_rs script.py [args]` or `python -m matplotlib_rs -m package.module` | Running unmodified scripts or modules |
| `import matplotlib_rs.pyplot as plt` | New code that names matplotlib-rs directly |

- Use only one implementation in each Python process. `install()` raises `RuntimeError` if `matplotlib` has already been imported.
- After `install()`, `from cycler import cycler` and `import dateutil` load the bundled copies if those packages aren't installed.
- `importlib.metadata.version("matplotlib-rs")` returns the package version. `matplotlib_rs.__version__` returns `3.11.2`, the Matplotlib API version that matplotlib-rs implements, so version checks in existing code keep working.

### Grouped boxplots from summary statistics

Use `Axes.grouped_bxp` in matplotlib-rs 0.0.9 or later when you already have
one row of statistics per box. Pass all groups in a single call. Groups follow
their first appearance, and rows within a group keep their input order.

```python
import matplotlib_rs.pyplot as plt

rows = [
    dict(group="A", label="A-01", min=1, q1=3, q2=4, q3=6, max=8, mean=4.3, std=2),
    dict(group="A", label="A-02", min=2, q1=4, q2=6, q3=7, max=9, mean=5.8, std=2),
    dict(group="B", label="B-01", min=3, q1=5, q2=7, q3=8, max=9, mean=6.5, std=1.5),
    dict(group="B", label="B-02", min=4, q1=6, q2=8, q3=9, max=11, mean=7.6, std=2),
]
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
artists = ax.grouped_bxp(rows, colors={"A": "#58B5AE", "B": "#F6AF60"}, gap=1)
fig.savefig("grouped.png", dpi=150)
plt.close(fig)
```

![Two teal boxes in group A and two orange boxes in group B with vertical labels](https://raw.githubusercontent.com/g21589/matplotlib-rs/v0.0.9/docs/grouped-bxp.png)

- The box spans `q1` to `q3`. The dark line marks `q2` (median), the white dot marks `mean`, and whiskers reach `min` and `max`. Pass `showmeans=False` to omit the dot and the `mean` field. Extra fields such as `std` are ignored.
- Omit `colors` to use the Axes color cycle, or supply a color for each group key. `gap` adds space between groups (default 0.5) and `widths` sets the box width (default 0.65). Adjacent centers within a group are one unit apart.
- Each `label` becomes an x tick rotated 90°. To read dense plots, increase the figure width or call `ax.set_xlim(0.5, 50.5)` before saving. Use `ax.tick_params(axis="x", labelsize=8)` to style all labels together.
- The result has the same artist lists as `bxp`, in plotting order. Set group colors in the call for the fastest draw. Individual boxes remain editable through `artists["boxes"]`.

In a [5,400-box benchmark][bench-grouped] with 900 groups and one label per
box, building and drawing the figure took 182 ms. The earlier per-group
`bxp` loop took 1,911 ms with `tick_params` or 3,315 ms with `set_xticks`.
With 30 groups the corresponding speedups were 2.45× and 10.31×.
These are local medians of five runs against commit `8605cec` with identical RGBA pixels.

## Performance

These timings compare matplotlib-rs (December 2026, after 0.1.2) with Matplotlib 3.11.2. Every run checks that the two canvases are pixel-identical. Chart timings include creating the figure and drawing it for the first time.

| Workload | Matplotlib 3.11.2 | matplotlib-rs | Speedup |
| --- | ---: | ---: | ---: |
| 2 × 2 figure, four legends at `loc="best"`, `tight_layout`, save as PNG | 152.6 ms | **19.8 ms** | 7.7× |
| Bar chart, 20,000 bars | 7.294 s | **0.024 s** | 305× |
| Histogram, 2,000,000 values in 10,000 bins | 3.628 s | **0.032 s** | 114× |
| Boxplot, 1,000 boxes × 200 values | 2.962 s | **0.047 s** | 63× |
| `hist2d`, 2,000,000 points | 0.328 s | **0.063 s** | 5.2× |
| Pie, 500 wedges | 0.221 s | **0.044 s** | 5.1× |
| Histogram, 10,000,000 values | 0.209 s | **0.043 s** | 4.9× |
| Scatter, 200,000 points with per-point size and color | 1.773 s | **0.462 s** | 3.8× |
| `imshow`, 4000 × 4000 image | 0.659 s | **0.187 s** | 3.5× |
| `contourf`, 1000 × 1000 grid | 0.928 s | **0.342 s** | 2.7× |
| Line, 1,000,000 points | 0.115 s | **0.073 s** | 1.6× |

Each value is the median of five fresh processes on a 4-vCPU Intel Xeon VM at 2.30 GHz, running Linux x86_64, CPython 3.13 and NumPy 2.3.5. Your results will depend on your hardware and workload.

The biggest gains come where Matplotlib creates one Python object per element, such as bars, histogram bins and boxes, and from multi-threaded image, colormap, contour and path-collection work. Where Matplotlib already does the work in C++, for example simplifying long lines, the gain is smallest.

**Large boxplots.** A single `boxplot` call with 50,000 boxes takes 158.5 s to build and draw in Matplotlib and 0.53 s in matplotlib-rs, 301× faster. Peak memory falls from 4,123 MiB to 211 MiB. matplotlib-rs creates the `Line2D` and `PathPatch` artists only when your code reads them, and they behave like ordinary artists. These figures come from 0.0.6, as the median of five runs; Matplotlib was run once.

**Many lines and legends.** `ax.plot(Y)` with 32 or more columns of up to 1,000 points no longer creates one `Line2D` per column. The Rust core draws the lines from the arrays, and matplotlib-rs creates the `Line2D` objects when your code reads them. With 2,000 lines, building and drawing the figure takes 0.161 s, against 0.586 s in Matplotlib. A legend at `loc="best"`, the default, now finds its place from the arrays of bars, boxplots and lines that haven't been created yet: 20,000 bars with a legend take 0.098 s, against 8.595 s in Matplotlib.

**Collections, fills, labels and layouts.** Each thread that draws a collection reuses its stroke generator and curve buffers, so the threads no longer wait for the allocator. A scatter plot of 200,000 points with per-point sizes and colors draws in 0.446 s, against 1.757 s in Matplotlib. Pies, `fill_between` and `stackplot` build faster: a pie of 500 wedges takes 0.038 s to build, against 0.214 s. `bar_label` copies its labels from the first one. Lazy bars, boxplot artists and lines now stay lazy at figure sizes where rounding makes their clip box differ slightly from the Axes box. Tight and constrained layouts create only the artists that could change the layout: at such a size, 20,000 bars with `tight_layout` take 0.116 s to build and draw, against 10.093 s in Matplotlib and 2.762 s in 0.1.2.

**PNG encoding.** matplotlib-rs encodes every PNG in Rust on multiple threads, using the same zlib level 6 that Matplotlib gets from Pillow. The resulting file doesn't depend on the number of threads. For nine typical figures, from 640 × 480 to 2400 × 1800:

| Encoder | Total time | Total size |
| --- | ---: | ---: |
| Matplotlib (Pillow, zlib level 6) | 724.7 ms | 3,150 kB |
| matplotlib-rs, default (zlib level 6) | **75.2 ms (9.6×)** | **3,061 kB** |
| matplotlib-rs, `pil_kwargs={"compress_level": 1}` | 23.1 ms (31×) | 4,931 kB |

The reports below give the methodology, per-round data, raw JSON and limitations. They are currently written in Traditional Chinese.

- [The table above, with all 24 chart types (December 2026)][bench-readme]
- [24 chart types with large data][bench-basic]
- [Collections, pies, violins, fills, bar labels and lazy artists in layouts][bench-fills-labels]
- [Lazy plot lines and the best place of legends][bench-lazy-lines]
- [Lazy bars, hexbin binning and the density estimate of violin plots][bench-lazy-bars]
- [Worker threads, shared vertices and legend layout (0.0.7)][bench-threads]
- [Lazy boxplots and parallel drawing (0.0.6)][bench-lazy]
- [PNG encoding][bench-png]

To reproduce the benchmarks, install the reference Matplotlib from `requirements-ci.txt` and build the extension (see [Development](#development)), then run:

```bash
python tests/bench/grouped_bxp.py --groups 900 --boxes 6
python tests/bench/basic_charts.py --rounds 5
python tests/bench/lazy_lines.py --rounds 5
python tests/bench/legends.py --rounds 5
python tests/bench/boxplot_lazy.py --boxes 5400 50000 --rounds 5 --mpl
python tests/bench/png_save.py
```

### Startup and memory

The package initializes the Rust extension on import. After `install()`, the
Matplotlib aliases and built-in file backend selection work without importing
NumPy. Reading `rcParams` or using a plotting function loads the associated
configuration and plotting modules on demand.

In a development benchmark with 50 fresh CPython 3.12 processes on Linux,
importing the package, installing aliases, selecting Agg, importing pyplot
and checking the backend took **1.72 ms** at the median and 4.96 ms at the slowest. Including the first three-point plot
and draw took 243 ms at the median. Set `MPLBACKEND` and configuration paths
before importing. For long-running jobs, close finished figures with
`plt.close(fig)`. See the [startup and memory tests][bench-startup]
for timings, cache limits and checks for retained figures.

### Reusing static Agg frames

For repeated draws of unchanged figures, set `MPLRS_REDRAW_CACHE=1` before
starting Python to enable reuse for all Agg canvases, or opt in per figure.
The renderer keeps its existing pixels without making an extra image copy.

```python
fig.canvas.set_redraw_cache(True)
fig.canvas.draw()  # First render
fig.canvas.draw()  # Reuse the frame
```

Artist setters that mark the figure stale, resizing, DPI changes and writes
to the renderer invalidate the frame. After in-place array edits or changes
to rcParams or external state, set `fig.stale = True` before drawing.
Saving, active layout engines and draw-event listeners bypass reuse.
Leave the cache off (the default) for artists with per-draw side effects.
Use `fig.canvas.set_redraw_cache(False)` to disable it.

See the [large-data benchmarks][bench-redraw] for separate
first-render and unchanged-redraw timings. Line, polygon, mesh and segment
optimizations apply automatically on eligible Agg draws.

## Compatibility

### What's covered

The project's test suite checks the following features against Matplotlib:

| Area | Features |
| --- | --- |
| Basic charts | line, scatter, bar/barh, hist/hist2d, hexbin, pie, boxplot, violin, stem, step, stackplot |
| Fields and images | imshow, pcolormesh, contour, triangulations, quiver, streamplot, image resampling |
| Coordinates and layout | log, logit, dates, polar, 3D, subplots, subfigures, mosaic, tight and constrained layout, insets, secondary axes, twin axes |
| Text and styling | annotations, arrows, fonts, mathtext, text bounding boxes, legends, tables, styles, hatching, spines, ticks |
| Rendering and output | clip paths, blitting, animated artists, rasterization, PNG, SVG, PDF and EPS, transparent backgrounds, tight bounding boxes |

This table shows what the tests cover. It doesn't mean that every Matplotlib API, parameter or backend is supported.

### Replaced dependencies

matplotlib-rs provides everything Matplotlib normally installs alongside it:

| Matplotlib dependency | How matplotlib-rs replaces it |
| --- | --- |
| cycler, pyparsing, python-dateutil (with six) | Bundled unmodified in `matplotlib_rs._vendor`. An installed cycler takes precedence. |
| kiwisolver (constrained layout) | Rust port of the kiwi 1.5 solver, with the same order of operations. Layouts are deterministic. |
| ContourPy (contours) | Rust port of the default `mpl2014` algorithm, with bit-identical vertices |
| qhull (Delaunay triangulation) | Compiles in qhull 8.0.2, the version Matplotlib uses, so triangles come out in the same order |
| Pillow (image files, images embedded in PDF and SVG, `PillowWriter`) | Image reading and writing is done in Rust (see [Image file formats](#image-file-formats)) |
| fontTools, packaging | fontTools is needed only for Type 42 fonts. Version parsing is built in. |

matplotlib-rs never imports Pillow for its own work, even if it's installed. You can still pass PIL images to functions such as `imshow`. Because `import matplotlib` imports `PIL.Image` and `PIL.PngImagePlugin`, scripts written for Matplotlib may read them as attributes of `PIL` after only `import PIL`. After `install()`, matplotlib-rs imports those modules the first time a script reads them.

### Image file formats

`savefig`, `imsave`, `imread`, `PillowWriter` and the images embedded in SVG, PDF and PGF files all go through the Rust core. The defaults match what Matplotlib produces through Pillow.

| Format | Writing | Reading (`imread`) |
| --- | --- | --- |
| PNG | Parallel compression at zlib level 6. Options: `compress_level`, `optimize`, `compress_type`, `pnginfo`, `icc_profile`, `exif` | Bit-identical to Matplotlib (float32 values from 0 to 1) |
| JPEG | Quality 75, 4:2:0 subsampling and JFIF dpi; large images are encoded in parallel segments. Options: `quality`, `subsampling`, `optimize`, `progressive`, `icc_profile`, `exif` | Values within ±8 of libjpeg-turbo, and usually identical. CMYK is converted as Pillow does. |
| TIFF | Uncompressed, like Pillow. `compression` can be LZW, Deflate or PackBits | Grayscale (8- and 16-bit), RGB(A), grayscale with alpha, 1-bit and CMYK images, read as Pillow reads them |
| WebP | Bundled libwebp 1.6.0, lossy quality 80, method 4. **Files are byte-identical to Pillow's.** | libwebp, same as Pillow |
| GIF | A separate palette for each frame. Exact for up to 256 colors, otherwise median cut | First frame as RGBA, same as Pillow |
| AVIF | rav1e, quality 75, speed 6 | Not supported |

`PillowWriter` (`writer="pillow"`) writes GIF, APNG (`.png`) and animated WebP. If you pass a `pil_kwargs` option that isn't supported, you get a `ValueError` that lists the options that are.

Encode and decode times compared with Pillow 13.0.0, in milliseconds (median of 7 runs on 4 vCPUs):

| Image | Format | Pillow write | matplotlib-rs write | Pillow read | matplotlib-rs read |
| --- | --- | ---: | ---: | ---: | ---: |
| 800 × 600 | JPEG | 2.8 | 3.1 | 2.0 | 1.4 |
| 800 × 600 | TIFF | 1.4 | 0.5 | 0.8 | 0.2 |
| 800 × 600 | WebP | 29.3 | 30.3 | 5.3 | 3.9 |
| 800 × 600 | GIF | 7.3 | 9.4 | 1.9 | 2.9 |
| 2400 × 1800 | JPEG | 28.7 | 16.5 | 18.4 | 11.9 |
| 2400 × 1800 | TIFF | 9.8 | 8.0 | 14.7 | 5.3 |
| 2400 × 1800 | WebP | 213.2 | 235.3 | 46.7 | 24.3 |
| 2400 × 1800 | GIF | 66.6 | 85.5 | 11.4 | 17.8 |

### Known limitations

- **Validated scope.** Testing covers non-interactive rendering with Agg and the vector backends on Linux x86_64 and Windows x86_64. GUI backends, interactive use, external TeX and movie tools, and other platforms (such as macOS) haven't been tested yet.
- **Official gallery.** In the last full run (December 2026), 532 of the 549 gallery scripts that Matplotlib runs in the test environment (96.9%) saved PNG files identical to Matplotlib's, and no script failed with an error. Of the other 17:
  - 12 are identical when their random data is seeded.
  - 3 also differ between two Matplotlib runs: they draw a measured time, object addresses or a layout that varies from run to run.
  - 2 call `rcdefaults()` or `style.use('default')`, which turn on text hinting (see **Text hinting** below).

  The 32 other scripts fail under Matplotlib itself in the test environment, which lacks LaTeX, GUI toolkits and some packages and data files. The [0.0.1 validation report][release-001] describes the first full run.
- **Fonts with embedded bitmaps.** Many Windows fonts (such as Calibri and Courier New) and CJK fonts contain bitmaps for some pixel sizes. At those sizes FreeType loads bitmap glyphs, and Matplotlib 3.11.2 loses that text in Agg output, because it moves each glyph with a transform that FreeType applies to outlines only. matplotlib-rs draws the outlines there. The `FT2Font` API (`set_size`, `load_glyph`, `set_text`, `_layout`) uses the bitmaps as FreeType does.
- **Embedded images.** Images embedded in SVG and PDF files are compressed by matplotlib-rs rather than Pillow. Their bytes differ from Matplotlib's files, but they decode to the same pixels.
- **Image codecs.** AVIF and palette TIFF files can't be read. JPEG and AVIF use different codecs from Pillow, so their output isn't guaranteed to be identical. For images with more than 256 colors, GIF palettes differ from Pillow's, and file sizes differ by 1–25%.
- **Pie charts and violin plots** gain less than bar charts: they build and draw about 5× and 3× faster than in Matplotlib. Pie charts still create one Python object per wedge. Violin plots spend about half their time in the density estimate, whose exponentials and sums come from NumPy so that the results are bit-identical.
- **Pickling.** Artists and figures can't be pickled or deep-copied yet, nor can the transforms and tickers of an Axes: their state lives partly in the Rust core, and `pickle.dumps(fig)` raises `TypeError`. Colormaps, norms, `rcParams`, and transforms, paths and tickers that belong to no figure pickle as in Matplotlib.
- **Module names.** After `install()`, `import matplotlib` gives matplotlib-rs's modules, whose classes keep their own module names. A default repr therefore reads `<matplotlib_rs.ticker.AutoLocator object at ...>` rather than `<matplotlib.ticker.AutoLocator object at ...>`, and so does text that prints it (one gallery figure does).
- **Idle worker threads.** After the first parallel draw, a process keeps `MPLRS_THREADS - 1` idle worker threads. Forked child processes start their own.
- **Renderers lent to artists drawn by Python.** As in Matplotlib, figures, renderers and fonts can be used and released in any thread. The one exception is the renderer that a figure draw passes to the artists that Python draws during it, which only the drawing thread can use: from another thread, it raises a `RuntimeError`.
- **Lazy artists in layouts.** Tight and constrained layouts create the lazy bars, boxplot artists and lines of `plot` only when they could change the layout: in an Axes whose patch is hidden (such as the twin of `twinx`) when floating-point rounding puts their clip box slightly outside the Axes box, and when a side of the clip box is zero. `get_default_bbox_extra_artists()` creates them when their clip box differs from the Axes box, because it returns them. The output is the same; only the speedup is lost.
- **Text hinting.** matplotlib-rs draws glyph outlines without hinting, as `text.hinting: no_hinting` does (the comparisons use it). With Matplotlib's default `text.hinting: default` (FreeType's native hinting) and the other hinting modes, Matplotlib's glyphs have slightly different shapes and advances, so text can differ by a pixel or so, and with it whatever is placed by the size of text, such as tight layouts.
- **Titles over several offset texts.** An Axes' title goes above the top x-axis of its twins, its child Axes and the Axes that `fig.align_titles()` aligns it with, as in Matplotlib. When the y-axis offset texts of more than one of these Axes overlap the title, Matplotlib uses the one it meets last in a set of Axes, whose order depends on the Axes' memory addresses, so unrelated objects created earlier in the program can change it. matplotlib-rs iterates the same kind of set over its own Axes objects, so there the title can sit at the height of another offset text than in Matplotlib.

## Configuration

| Environment variable | Default | Effect |
| --- | --- | --- |
| `MPLRS_THREADS` | Number of available cores, up to 8 | Sets the number of threads for parallel work: path collections, large batches of lines and patches, image resampling, colormapping, histograms, contours and PNG compression. `1` turns threading off. Output is the same for any thread count. |
| `MPLRS_REDRAW_CACHE` | unset | `1` enables [frame reuse for static Agg figures](#reusing-static-agg-frames). |
| `MPLRS_LAZY` | `1` | `0` creates all boxplot artists immediately in `boxplot` and `bxp`, all bars immediately in `bar`, `barh` and `hist`, and all lines immediately in `plot` (calls with 32 or more lines). |
| `MPLRS_KIWI` | unset | `kiwisolver` uses the installed kiwisolver instead of the built-in solver. |
| `MPLRS_CONTOUR` | unset | `contourpy` uses the installed ContourPy for the `mpl2014` algorithm. |
| `MPLRS_QHULL` | unset | `rust` uses the Rust Delaunay triangulation. It produces the same triangles, possibly in a different order. |

Matplotlib's own settings, such as `MPLBACKEND`, `MPLCONFIGDIR`, `matplotlibrc` and style sheets, work as usual.

## How it works

```
your code
   │   import matplotlib  ──►  matplotlib_rs  (Python layer: the Matplotlib 3.11 API)
   ▼
_mplrs  (Rust core, connected to Python with PyO3 and rust-numpy)
   ├── mpl/       figure, axes and artist model, legends, mathtext, kiwi solver, mpl2014 contours
   ├── agg/       port of Anti-Grain Geometry 2.4 (rasterizer, scanlines, strokes)
   ├── font/      TrueType/OpenType/CFF loading and glyph rasterization, text layout
   ├── backend/   Agg renderer, path converters, image resampling, image codecs, PNG encoder
   └── pool.rs    worker threads that start once and are reused for parallel loops
extern/qhull      qhull 8.0.2, compiled into the extension
```

The Python package is adapted from Matplotlib 3.11, so public classes, signatures, rcParams and behavior follow Matplotlib. Drawing, layout and file output run in the Rust core.

## Verification

Every comparison uses **Matplotlib 3.11.2** as the reference, with the Agg backend and a fixed [`matplotlibrc`][mplrc]. A PNG passes only if every RGBA pixel is identical. SVG, PDF and EPS files are compared by content, with timestamps and the SVG hash salt fixed. The only line ignored is the output filename line in PostScript files. Raster images embedded in SVG and PDF files are compared after decoding.

| Check | Result |
| --- | --- |
| Plotting cases ([`tests/compare`][compare]), on every CI run | 61/61 identical in PNG, SVG, PDF and EPS |
| Large-data chart benchmark | 24/24 chart types pixel-identical |
| Python 3.10 with only NumPy installed, compared with Matplotlib on Python 3.12 | All 61 plotting cases identical. The minimum supported NumPy, 1.25.2, is tested too. |
| Low-level renderer and font tests against Matplotlib's C++ Agg and FreeType | Renderer, path collections, TrueType and CFF glyphs (antialiased and monochrome) and the `ft2font` API are identical |
| Embedded bitmap strikes (`EBLC`/`EBDT`) against FreeType | `FT2Font` sizes, glyph metrics and paths, `set_text` extents and `_layout` are identical for fonts in every index and image format, compound glyphs included |
| kiwi port compared with kiwisolver | 6 constrained layouts are bit-identical when kiwisolver's variables lie in memory in creation order (usual with glibc) and within 1e-12 otherwise, and 400 random systems agree within 1e-9 |
| `mpl2014` port compared with ContourPy | 3,600 line and fill results from 200 random fields are bit-identical |
| Bundled qhull compared with Matplotlib's `_qhull` | 150 point sets give identical triangles and neighbor arrays |
| Image resampling compared with Matplotlib's `_image.resample` | All 7,880 cases are bit-identical |
| Official Matplotlib gallery (December 2026) | 532 of 549 scripts pixel-identical, and 544 with their random data seeded. No runtime errors |

The [CI/CD documentation][ci-doc] describes how these checks run. The [0.0.1 validation report][release-001] covers the original full validation, including the gallery run and the remaining differences.

## Development

You need a stable Rust toolchain, a C compiler and Python 3.11–3.15. matplotlib-rs itself supports Python 3.10, but the reference Matplotlib 3.11.2 used by the tests needs 3.11 or later. `requirements-ci.txt` pins the reference packages and build tools. On Windows, run the scripts in Git Bash, with MSVC (Visual Studio Build Tools) as the C compiler, and activate the environment with `source .venv/Scripts/activate`:

```bash
git clone https://github.com/g21589/matplotlib-rs.git
cd matplotlib-rs
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-ci.txt

sh scripts/dev_build.sh --locked   # build the extension into python/matplotlib_rs
sh scripts/test_rust.sh            # Rust unit tests
bash scripts/ci_test.sh            # the full CI suite: unit, low-level and image comparisons
```

To use the development build directly, set `PYTHONPATH="$PWD/python"`. Test logs and images are written to `tests/output/`. To build distributions:

```bash
maturin build --release --locked --out dist   # wheel
maturin sdist --out dist                      # source distribution
```

| Path | Contents |
| --- | --- |
| `python/matplotlib_rs/` | Python package with the Matplotlib-compatible API |
| `src/` | Rust core |
| `extern/qhull/` | Bundled qhull sources |
| `tests/compare/` | Cases rendered by both implementations and compared in four formats |
| `tests/unit/`, `tests/lowlevel/`, `tests/model/` | Unit tests and low-level comparison tests |
| `tests/bench/` | Benchmarks |
| `tests/gallery/` | Runner for the official Matplotlib gallery |
| `scripts/`, `tools/` | Build, test, release and vendoring helpers |
| `docs/` | Release notes, benchmark reports, CI/CD documentation |

## Releases

Pushing a `vX.Y.Z` tag starts the release workflow:

1. It checks that the tag and the versions in `pyproject.toml`, `Cargo.toml` and `Cargo.lock` match, and that release notes exist for that version.
2. It runs the full CI suite and builds manylinux_2_28 x86_64 and Windows x86_64 wheels for CPython 3.10–3.15, plus a source distribution.
3. It installs each wheel in a clean environment that has only NumPy and renders sample figures in PNG, SVG, PDF and EPS.
4. It benchmarks 5,400 boxplots against `v0.0.1` on the same runner. The release requires identical pixels and a median build time at least 10× faster.
5. It publishes the GitHub release with `SHA256SUMS`. PyPI then receives the same verified files through Trusted Publishing.

See the [CI/CD documentation][ci-doc] for details.

| Version | Highlights |
| --- | --- |
| [0.1.2][rn-012] | Faster bar charts, histograms, multi-line plots and automatic legend placement |
| [0.1.1][rn-011] | Faster pie charts, violin plots and data limits |
| [0.1.0][rn-010] | Faster startup, large-data rendering optimizations, opt-in static redraws and memory fixes |
| [0.0.9][rn-009] | Grouped boxplots from summary statistics, faster tick layout and glyph rendering |
| [0.0.8][rn-008] | Windows wheels, CPython 3.14 and 3.15, and improved FreeType compatibility |
| [0.0.7][rn-007] | Reusable worker threads, shared vertex buffers, faster legend placement and text layout |
| [0.0.6][rn-006] | Boxplot artists created only when read; parallel drawing of large artist batches |
| [0.0.5][rn-005] | All image file reading and writing moved to Rust, with no Pillow; parallel PNG encoder |
| [0.0.4][rn-004] | Large-data speedups for bar, hist, imshow, hist2d, contour, pcolormesh and more |
| [0.0.3][rn-003] | Python 3.10 support; NumPy as the only runtime dependency |
| [0.0.2][rn-002] | Faster creation of many boxplots; GitHub Actions CI/CD |
| [0.0.1][release-001] | First release, with a full validation report |

The distribution version is `0.1.2`. The public API and `matplotlib_rs.__version__` follow Matplotlib 3.11.2.

## License

matplotlib-rs is released under the [PSF-2.0 license][license]. It contains Python code and data derived from Matplotlib and keeps Matplotlib's license and copyright notices. Bundled third-party code keeps its own license:

| Component | License |
| --- | --- |
| cycler | [BSD][lic-cycler] |
| pyparsing | [MIT][lic-pyparsing] |
| python-dateutil | [Apache-2.0 / BSD][lic-dateutil] |
| six | [MIT][lic-six] |
| qhull | [Qhull][lic-qhull] |
| libwebp (through libwebp-sys) | [BSD-3-Clause with patent grant][lic-libwebp] |
| Rust port of the kiwi solver | [BSD][lic-kiwi] |
| Rust port of ContourPy's `mpl2014` algorithm | [BSD-3-Clause][lic-contourpy] |
| Rust port of Anti-Grain Geometry 2.4 | AGG license; the notice is kept in `src/agg` |
| jpeg-encoder (JPEG encoding) | Partly derived from Independent JPEG Group code (IJG license) |
| rav1e (AVIF encoding) | BSD-2-Clause with the AOMedia patent license |

matplotlib-rs is an independent project. It isn't affiliated with or endorsed by the Matplotlib development team.

[pypi]: https://pypi.org/project/matplotlib-rs/
[ci]: https://github.com/g21589/matplotlib-rs/actions/workflows/ci.yml
[releases]: https://github.com/g21589/matplotlib-rs/releases
[readme-zh]: https://github.com/g21589/matplotlib-rs/blob/HEAD/README.zh-TW.md
[license]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_MATPLOTLIB
[mplrc]: https://github.com/g21589/matplotlib-rs/blob/HEAD/tests/mplrc/matplotlibrc
[compare]: https://github.com/g21589/matplotlib-rs/tree/HEAD/tests/compare
[ci-doc]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/CI.md
[bench-readme]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/readme-2026-12.md
[bench-basic]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/basic-charts.md
[bench-threads]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/threads-legends-lines.md
[bench-lazy]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/boxplots-lazy.md
[bench-lazy-bars]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/lazy-bars.md
[bench-lazy-lines]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/lazy-lines-legend.md
[bench-fills-labels]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/scatter-pie-fill-labels.md
[bench-png]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/benchmarks/png-save.md
[release-001]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/releases/0.0.1.md
[rn-002]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/releases/0.0.2.md
[rn-003]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/releases/0.0.3.md
[rn-004]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/releases/0.0.4.md
[rn-005]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/releases/0.0.5.md
[rn-006]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/releases/0.0.6.md
[rn-007]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/releases/0.0.7.md
[rn-012]: https://github.com/g21589/matplotlib-rs/blob/v0.1.2/docs/releases/0.1.2.md
[rn-011]: https://github.com/g21589/matplotlib-rs/blob/v0.1.1/docs/releases/0.1.1.md
[bench-011]: https://github.com/g21589/matplotlib-rs/blob/v0.1.1/docs/benchmarks/basic-charts-0.1.1.md
[rn-010]: https://github.com/g21589/matplotlib-rs/blob/v0.1.0/docs/releases/0.1.0.md
[bench-startup]: https://github.com/g21589/matplotlib-rs/blob/v0.1.0/docs/benchmarks/startup.md
[bench-redraw]: https://github.com/g21589/matplotlib-rs/blob/v0.1.0/docs/benchmarks/large-redraw.md
[rn-009]: https://github.com/g21589/matplotlib-rs/blob/v0.0.9/docs/releases/0.0.9.md
[bench-grouped]: https://github.com/g21589/matplotlib-rs/blob/v0.0.9/tests/bench/README.md
[rn-008]: https://github.com/g21589/matplotlib-rs/blob/HEAD/docs/releases/0.0.8.md
[lic-cycler]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_CYCLER
[lic-pyparsing]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_PYPARSING
[lic-dateutil]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_DATEUTIL
[lic-six]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_SIX
[lic-qhull]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_QHULL
[lic-libwebp]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_LIBWEBP
[lic-kiwi]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_KIWISOLVER
[lic-contourpy]: https://github.com/g21589/matplotlib-rs/blob/HEAD/licenses/LICENSE_CONTOURPY
