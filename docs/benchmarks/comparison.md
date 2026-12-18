# Matplotlib 3.11.2 → matplotlib-rs 0.1.2

[Overview 圖解](comparison.png) · [Tables 數據](#plot-types) · [Variants 變體](#variants) · [Scripts 腳本](#scripts) · [Method 方法](#method) · [JSON](comparison.json)

We tested all 37 entries in the [Matplotlib plot types index](https://matplotlib.org/3.11.2/plot_types/index.html), eight more workloads from the repository and all 61 [comparison scripts](../../tests/compare/cases). The first two groups measure figure creation through the first draw. Script timings also include imports, data preparation and PNG output. The two timing scopes are summarized separately.

涵蓋 Matplotlib 官方圖表索引全部 37 個項目、專案另外 8 個案例，以及 61 支比對腳本。前兩組測量建圖至首次繪製，腳本另含匯入套件、產生資料與存檔。這份測試未涵蓋官方範例庫的每一支腳本或所有參數組合。

| Group | Identical RGBA | Faster | Median speedup | Lower peak RSS | Median saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plot types · 官方圖種 | 37/37 | 29/37 | 1.40× | 27/37 | 5.2% |
| Variants · 其他案例 | 8/8 | 8/8 | 3.33× | 4/8 | 2.2% |
| Scripts · 腳本 | 59/61 | 59/59 | 2.19× | 55/59 | 7.0% |

Group medians weight all pixel-identical cases equally, regardless of run time. Small differences may reflect run-to-run noise.

僅將逐像素一致的案例納入各組統計。每個案例的速度比與節省率各算一次，再取中位數。微小差異可能來自測量波動。

![Speedup on a log scale and percentage of peak RSS saved by plot type](comparison.png)

## Plot types

**Matplotlib → matplotlib-rs** in both numeric pairs. Speedup = Matplotlib time ÷ matplotlib-rs time. Below 1× means slower. Saved = 100 × (1 − matplotlib-rs peak RSS ÷ Matplotlib peak RSS). **Negative means more memory.** Ratios use unrounded medians.

兩欄箭頭都由原版指向 Rust 版。時間單位為毫秒，峰值常駐記憶體單位為 MiB。速度比小於 1× 代表較慢，**節省率為負代表更耗記憶體**。所有比率皆以未四捨五入的中位數計算。

### Basic · 基本圖

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `plot` | 1M | 135.3 → 92.7 | 1.46× | 132.7 → 147.6 | -11.3% |
| `scatter` | 200k, variable size & color | 2,580.8 → 1,153.7 | 2.24× | 106.6 → 126.3 | -18.5% |
| `bar` | 20k | 14,258.4 → 29.5 | 483.68× | 266.4 → 70.1 | 73.7% |
| `stem` | 20k | 379.1 → 50.6 | 7.49× | 78.3 → 68.5 | 12.5% |
| `fill_between` | 1M | 241.9 → 133.1 | 1.82× | 222.8 → 193.4 | 13.2% |
| `stackplot` | 8 × 200k | 398.0 → 166.5 | 2.39× | 175.5 → 166.4 | 5.2% |
| `stairs` | 50k | 2,321.3 → 235.0 | 9.88× | 149.1 → 170.8 | -14.5% |

### Statistics · 統計圖

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `hist` | 10M, 200 bins | 254.9 → 49.1 | 5.19× | 148.7 → 140.9 | 5.2% |
| `boxplot` | 1,000 × 200 | 5,322.4 → 86.3 | 61.64× | 174.3 → 76.2 | 56.3% |
| `errorbar` | 20k | 315.5 → 36.8 | 8.58× | 80.5 → 70.7 | 12.1% |
| `violinplot` | 300 × 2,000 | 1,466.6 → 684.1 | 2.14× | 81.8 → 75.2 | 8.0% |
| `eventplot` | 50 × 1,000 | 345.2 → 284.8 | 1.21× | 87.2 → 81.7 | 6.3% |
| `hist2d` | 2M, 500² bins | 399.1 → 99.7 | 4.00× | 180.2 → 108.8 | 39.6% |
| `hexbin` | 1M, grid 150 | 257.0 → 113.8 | 2.26× | 173.1 → 85.3 | 50.7% |
| `pie` | 500 | 370.8 → 177.6 | 2.09× | 79.0 → 67.9 | 14.0% |
| `ecdf` | 250k | 127.1 → 82.6 | 1.54× | 125.8 → 106.9 | 15.0% |

### Arrays · 陣列與向量場

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `imshow` | 4,000² | 459.6 → 253.3 | 1.81× | 1,091.5 → 383.4 | 64.9% |
| `pcolormesh` | 1,000² | 456.3 → 95.2 | 4.79× | 161.7 → 146.7 | 9.3% |
| `contour` | 500², levels=20 | 236.1 → 169.1 | 1.40× | 87.7 → 92.4 | -5.3% |
| `contourf` | 1,000², levels=20 | 1,173.0 → 628.5 | 1.87× | 186.5 → 256.4 | -37.5% |
| `barbs` | 50² | 113.5 → 98.9 | 1.15× | 73.0 → 69.1 | 5.4% |
| `quiver` | 100² | 112.8 → 85.6 | 1.32× | 77.8 → 75.3 | 3.2% |
| `streamplot` | 100², density=1.5 | 518.2 → 445.3 | 1.16× | 71.6 → 65.7 | 8.3% |

### Triangulation · 三角網格

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `tricontour` | 10k, levels=20 | 95.7 → 77.0 | 1.24× | 76.5 → 67.8 | 11.3% |
| `tricontourf` | 10k, levels=20 | 104.7 → 75.5 | 1.39× | 75.7 → 68.3 | 9.7% |
| `tripcolor` | 10k | 151.9 → 123.4 | 1.23× | 80.6 → 79.6 | 1.3% |
| `triplot` | 10k | 126.0 → 98.8 | 1.27× | 86.4 → 87.0 | -0.8% |

### 3D · 立體圖

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `bar3d` | 20 × 20 | 102.8 → 129.3 | 0.80× | 73.5 → 80.2 | -9.0% |
| `fill_between3d` | 2 × 1,000 | 78.0 → 96.3 | 0.81× | 71.9 → 70.2 | 2.3% |
| `plot3d` | 100k | 83.2 → 92.1 | 0.90× | 85.1 → 81.8 | 4.0% |
| `quiver3d` | 1,000 | 91.8 → 100.2 | 0.92× | 73.8 → 71.9 | 2.5% |
| `scatter3d` | 10k | 171.3 → 129.4 | 1.32× | 76.0 → 72.9 | 4.2% |
| `stem3d` | 1,000 | 84.8 → 100.0 | 0.85× | 76.9 → 82.8 | -7.7% |
| `plot_surface` | 80² | 105.1 → 119.8 | 0.88× | 74.9 → 78.1 | -4.2% |
| `plot_trisurf` | 2,000 | 90.2 → 132.6 | 0.68× | 74.4 → 76.2 | -2.5% |
| `voxels` | 12³ | 790.0 → 785.0 | 1.01× | 78.3 → 73.0 | 6.7% |
| `plot_wireframe` | 80² | 93.5 → 101.1 | 0.93× | 72.9 → 69.1 | 5.2% |

## Variants

These rows complete the [24 large-data benchmarks](../../tests/bench/basic_charts.py). The other 16 appear above. The [additional cases](../../tests/bench/plot_types.py) supply the remaining 21 plot types.

專案原有 24 個大量資料案例中，16 個列在上方，其餘 8 個列於此處。另補測 21 種圖表。

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `lines_many` | 20 × 100k | 330.1 → 250.5 | 1.32× | 179.3 → 219.9 | -22.6% |
| `line_markers` | 200k, o- | 190.8 → 52.9 | 3.61× | 82.5 → 83.0 | -0.6% |
| `line_dashed` | 1M, dashed | 131.1 → 68.4 | 1.92× | 132.2 → 146.6 | -10.9% |
| `scatter_uniform` | 1M, uniform | 533.0 → 134.2 | 3.97× | 137.6 → 112.5 | 18.2% |
| `barh` | 20k, outlined | 13,662.6 → 58.4 | 233.99× | 271.9 → 69.5 | 74.4% |
| `hist_many_bins` | 2M, 10k bins | 6,692.2 → 30.8 | 217.39× | 184.3 → 83.1 | 54.9% |
| `hist_step` | 3 × 2M, 2k bins | 344.9 → 113.0 | 3.05× | 158.9 → 151.0 | 5.0% |
| `step` | 1M | 193.8 → 125.1 | 1.55× | 185.4 → 208.8 | -12.6% |

## Scripts

The installed wheels matched on **59 of 61 scripts**. A script passes only if all its PNGs match after decoding. **DIFF** marks unequal output. These rows are shown for diagnosis and excluded from the script summary.

兩套已發行的 wheel 有 **59/61** 支腳本輸出完全相同。只要任一張 PNG 解碼後像素不同，整支腳本就標為 **DIFF**，保留量測值但不列入統計。

- **DIFF** · `text_mono` produced different pixels in all three PNGs with non-antialiased text. 單色文字的三張輸出圖都有像素差異。
- **ERROR** · `titles_twins` failed in matplotlib-rs while saving `titles_align.png`. The wheel raised a PyO3 panic when updating axes during drawing. Only Matplotlib completed this script. 對齊標題時發行版繪圖失敗，僅列原版結果，不計速度比與節省率。

These tests arrived [after 0.1.2](https://github.com/g21589/matplotlib-rs/commit/fe2e5f2) alongside changes to title placement and monochrome text. The [development report](titles-mono-text.md) covers that separate build. 這兩個案例與相關程式修正在 0.1.2 發行後才加入，開發版結果另列。


| Script | PNGs | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| [`annotate_arrows`](../../tests/compare/cases/annotate_arrows.py) | 1 | 488.4 → 211.9 | 2.30× | 68.3 → 63.7 | 6.7% |
| [`aspect_axis_off`](../../tests/compare/cases/aspect_axis_off.py) | 1 | 486.3 → 238.5 | 2.04× | 69.1 → 63.4 | 8.2% |
| [`bar_basic`](../../tests/compare/cases/bar_basic.py) | 1 | 456.3 → 206.4 | 2.21× | 68.9 → 63.6 | 7.6% |
| [`bar_hatch_labels`](../../tests/compare/cases/bar_hatch_labels.py) | 1 | 511.3 → 233.2 | 2.19× | 68.9 → 64.6 | 6.4% |
| [`barh_stacked`](../../tests/compare/cases/barh_stacked.py) | 1 | 466.4 → 209.1 | 2.23× | 68.5 → 62.5 | 8.9% |
| [`bbox_tight`](../../tests/compare/cases/bbox_tight.py) | 1 | 519.0 → 228.5 | 2.27× | 68.4 → 64.8 | 5.2% |
| [`blit_regions`](../../tests/compare/cases/blit_regions.py) | 3 | 540.1 → 224.7 | 2.40× | 69.8 → 65.7 | 5.9% |
| [`boxplot_basic`](../../tests/compare/cases/boxplot_basic.py) | 1 | 468.3 → 222.8 | 2.10× | 71.3 → 66.4 | 6.8% |
| [`boxplot_variants`](../../tests/compare/cases/boxplot_variants.py) | 5 | 1,336.9 → 584.1 | 2.29× | 88.5 → 84.3 | 4.8% |
| [`clip_paths`](../../tests/compare/cases/clip_paths.py) | 1 | 738.1 → 418.2 | 1.77× | 73.9 → 74.5 | -0.9% |
| [`contour_basic`](../../tests/compare/cases/contour_basic.py) | 1 | 500.1 → 226.0 | 2.21× | 69.9 → 64.7 | 7.5% |
| [`contour_labels`](../../tests/compare/cases/contour_labels.py) | 1 | 552.1 → 248.5 | 2.22× | 71.0 → 64.8 | 8.7% |
| [`dates_autofmt`](../../tests/compare/cases/dates_autofmt.py) | 1 | 461.5 → 221.6 | 2.08× | 71.6 → 65.8 | 8.2% |
| [`dates_basic`](../../tests/compare/cases/dates_basic.py) | 1 | 503.3 → 223.6 | 2.25× | 67.8 → 64.5 | 4.9% |
| [`errorbar_basic`](../../tests/compare/cases/errorbar_basic.py) | 1 | 437.5 → 220.9 | 1.98× | 69.2 → 63.8 | 7.9% |
| [`errorbar_fill_log`](../../tests/compare/cases/errorbar_fill_log.py) | 1 | 729.0 → 395.6 | 1.84× | 72.1 → 71.5 | 0.9% |
| [`fill_between`](../../tests/compare/cases/fill_between.py) | 1 | 445.7 → 207.3 | 2.15× | 68.4 → 63.5 | 7.1% |
| [`fonts_fallback`](../../tests/compare/cases/fonts_fallback.py) | 1 | 536.7 → 207.2 | 2.59× | 66.8 → 61.7 | 7.6% |
| [`fonts_otf`](../../tests/compare/cases/fonts_otf.py) | 1 | 748.7 → 499.4 | 1.50× | 71.5 → 75.5 | -5.6% |
| [`hexbin_hist2d`](../../tests/compare/cases/hexbin_hist2d.py) | 1 | 459.2 → 212.6 | 2.16× | 71.8 → 67.8 | 5.7% |
| [`hist_basic`](../../tests/compare/cases/hist_basic.py) | 1 | 483.9 → 218.1 | 2.22× | 70.9 → 66.0 | 6.9% |
| [`imshow_basic`](../../tests/compare/cases/imshow_basic.py) | 1 | 447.1 → 207.2 | 2.16× | 71.0 → 63.3 | 10.8% |
| [`imshow_large`](../../tests/compare/cases/imshow_large.py) | 2 | 2,094.1 → 1,018.7 | 2.06× | 197.8 → 168.1 | 15.0% |
| [`imshow_variants`](../../tests/compare/cases/imshow_variants.py) | 1 | 637.6 → 281.6 | 2.26× | 81.7 → 71.3 | 12.8% |
| [`inset_secondary`](../../tests/compare/cases/inset_secondary.py) | 2 | 721.4 → 401.2 | 1.80× | 72.4 → 73.8 | -1.9% |
| [`legend_basic`](../../tests/compare/cases/legend_basic.py) | 1 | 484.6 → 196.7 | 2.46× | 69.2 → 63.0 | 9.0% |
| [`line_basic`](../../tests/compare/cases/line_basic.py) | 1 | 474.2 → 192.5 | 2.46× | 68.8 → 63.2 | 8.1% |
| [`lines_styles`](../../tests/compare/cases/lines_styles.py) | 1 | 467.4 → 192.2 | 2.43× | 68.2 → 62.8 | 7.9% |
| [`log_scale`](../../tests/compare/cases/log_scale.py) | 1 | 713.4 → 373.6 | 1.91× | 72.2 → 70.1 | 3.0% |
| [`mesh_raster_links`](../../tests/compare/cases/mesh_raster_links.py) | 1 | 736.8 → 408.0 | 1.81× | 70.6 → 68.5 | 3.0% |
| [`mosaic_constrained`](../../tests/compare/cases/mosaic_constrained.py) | 1 | 690.8 → 355.5 | 1.94× | 71.4 → 67.8 | 5.1% |
| [`owned_text_bbox`](../../tests/compare/cases/owned_text_bbox.py) | 1 | 1,053.7 → 571.7 | 1.84× | 73.1 → 68.7 | 6.0% |
| [`pcolormesh_basic`](../../tests/compare/cases/pcolormesh_basic.py) | 1 | 513.8 → 200.0 | 2.57× | 69.5 → 64.2 | 7.6% |
| [`pie_basic`](../../tests/compare/cases/pie_basic.py) | 1 | 462.6 → 190.9 | 2.42× | 68.5 → 64.0 | 6.6% |
| [`plot3d_basic`](../../tests/compare/cases/plot3d_basic.py) | 1 | 554.3 → 301.7 | 1.84× | 71.2 → 69.2 | 2.8% |
| [`plot3d_more`](../../tests/compare/cases/plot3d_more.py) | 1 | 694.2 → 439.5 | 1.58× | 75.8 → 73.3 | 3.4% |
| [`polar_basic`](../../tests/compare/cases/polar_basic.py) | 1 | 510.5 → 270.3 | 1.89× | 69.3 → 65.5 | 5.6% |
| [`polar_more`](../../tests/compare/cases/polar_more.py) | 1 | 851.1 → 562.4 | 1.51× | 76.4 → 75.6 | 1.0% |
| [`pyplot_state`](../../tests/compare/cases/pyplot_state.py) | 2 | 636.5 → 242.0 | 2.63× | 71.1 → 64.1 | 9.8% |
| [`quiver_stream`](../../tests/compare/cases/quiver_stream.py) | 1 | 825.2 → 574.6 | 1.44× | 70.5 → 66.5 | 5.7% |
| [`savefig_options`](../../tests/compare/cases/savefig_options.py) | 4 | 563.3 → 232.4 | 2.42× | 68.3 → 64.3 | 5.8% |
| [`scatter_basic`](../../tests/compare/cases/scatter_basic.py) | 1 | 473.8 → 238.1 | 1.99× | 71.6 → 66.1 | 7.7% |
| [`scatter_cmap`](../../tests/compare/cases/scatter_cmap.py) | 1 | 510.9 → 228.6 | 2.23× | 71.1 → 66.6 | 6.3% |
| [`spans_lines`](../../tests/compare/cases/spans_lines.py) | 1 | 446.7 → 200.6 | 2.23× | 68.7 → 63.1 | 8.2% |
| [`spines_ticks`](../../tests/compare/cases/spines_ticks.py) | 1 | 573.0 → 198.4 | 2.89× | 70.7 → 63.5 | 10.3% |
| [`stack_step`](../../tests/compare/cases/stack_step.py) | 1 | 480.6 → 224.4 | 2.14× | 68.9 → 63.5 | 7.9% |
| [`styles`](../../tests/compare/cases/styles.py) | 5 | 728.1 → 323.0 | 2.25× | 71.7 → 66.0 | 8.0% |
| [`subfigures`](../../tests/compare/cases/subfigures.py) | 1 | 616.1 → 325.7 | 1.89× | 69.9 → 64.8 | 7.2% |
| [`subfigures_nested`](../../tests/compare/cases/subfigures_nested.py) | 2 | 942.5 → 527.1 | 1.79× | 75.6 → 70.1 | 7.3% |
| [`subplots_grid`](../../tests/compare/cases/subplots_grid.py) | 1 | 571.2 → 250.8 | 2.28× | 68.9 → 64.2 | 6.7% |
| [`table_basic`](../../tests/compare/cases/table_basic.py) | 1 | 429.8 → 199.3 | 2.16× | 68.7 → 63.9 | 6.9% |
| [`text_annot`](../../tests/compare/cases/text_annot.py) | 1 | 481.8 → 204.5 | 2.36× | 68.8 → 63.0 | 8.5% |
| [`text_mono`](../../tests/compare/cases/text_mono.py) | **DIFF** | 875.9 → 482.8 | 1.81× | 77.2 → 84.2 | -9.1% |
| [`text_styles`](../../tests/compare/cases/text_styles.py) | 1 | 678.2 → 409.8 | 1.65× | 69.9 → 74.9 | -7.2% |
| [`ticks_custom`](../../tests/compare/cases/ticks_custom.py) | 1 | 456.1 → 197.5 | 2.31× | 67.5 → 64.3 | 4.8% |
| [`tight_layout`](../../tests/compare/cases/tight_layout.py) | 1 | 796.7 → 381.4 | 2.09× | 70.7 → 65.8 | 7.0% |
| [`titles_twins`](../../tests/compare/cases/titles_twins.py) | **ERROR** | 2,724.1 → — | — | 90.4 → — | — |
| [`toolkits`](../../tests/compare/cases/toolkits.py) | 1 | 739.7 → 376.4 | 1.97× | 79.2 → 73.7 | 7.0% |
| [`tri_plots`](../../tests/compare/cases/tri_plots.py) | 1 | 540.5 → 232.1 | 2.33× | 74.2 → 68.4 | 7.8% |
| [`twinx_basic`](../../tests/compare/cases/twinx_basic.py) | 1 | 517.9 → 197.8 | 2.62× | 69.0 → 64.0 | 7.3% |
| [`violin_stem`](../../tests/compare/cases/violin_stem.py) | 1 | 552.5 → 238.5 | 2.32× | 72.7 → 67.7 | 7.0% |

## Method

- Linux x86-64, AMD EPYC 7763, three visible CPUs, two-core quota, 8 GiB memory limit. CPython 3.12.14, NumPy 2.3.5, Pillow 13.0.0. PyPI wheels for both libraries. The [case definitions](https://github.com/g21589/matplotlib-rs/tree/6c0edf9f9c12623430861967dca407df3577abed/tests) include tests added after the 0.1.2 release.
- Five fresh interpreter pairs per case, run sequentially with alternating order after a font-cache warmup. Agg, [no font hinting](../../tests/mplrc/matplotlibrc), two Rust threads, redraw cache off, one BLAS thread. Inter, Loma and Unifont were unavailable, so font cases used fallback fonts.
- Chart cases use a fixed seed (20261031) and an 800 × 600 canvas. The timer starts before `subplots` and stops after `canvas.draw()`. It excludes imports, input generation, saving and verification. The script timer starts before loading either library and includes all PNG writes. Neither timer includes interpreter launch.
- Peak RSS is Linux `VmHWM` from process start through the timed work. It includes the interpreter, imports, inputs, native allocations and any temporary peaks. It does not isolate renderer allocations. SHA-256 covers dimensions and RGBA bytes after timing and memory measurement. Each implementation must reproduce its own pixels across all five rounds.

### 測試方法

- 兩套件都使用 PyPI 發行版。每個案例先後執行兩套實作，各開 5 個全新行程，逐輪交換執行順序，事先預熱字型快取。測試用 Agg、關閉字型微調及重繪快取，Rust 用 2 條執行緒，BLAS 用 1 條。系統沒有 Inter、Loma 和 Unifont，相關腳本使用替代字型。
- 單一圖表以固定亂數種子產生資料，計時從 `subplots` 到首次 `canvas.draw()` 結束，畫布為 800 × 600。腳本計時從匯入繪圖套件前開始，到腳本寫完 PNG 並執行完畢。兩者都不含啟動 Python 行程。
- 峰值 RSS 採 Linux `VmHWM`，涵蓋行程啟動至計時結束的所有常駐記憶體高峰，包括匯入、輸入資料與原生配置。完成量測才以尺寸及 RGBA 像素計算 SHA-256。每套實作的五輪輸出也必須彼此一致。

### Reproduce · 重跑

From a Linux checkout with Python 3.12, run the [benchmark](../../tests/bench/chart_comparison.py) and [plot the results](../../tests/bench/plot_comparison.py). A pixel mismatch or failed case returns status 1 after the JSON is written. Use the published JSON to redraw this exact chart.

在 Linux 專案根目錄執行下列指令。遇到像素差異或案例失敗，量測程式會在寫完 JSON 後回傳退出碼 1。若要重畫本報告的圖，可將最後一行輸入檔改成 `docs/benchmarks/comparison.json`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ci.txt matplotlib-rs==0.1.2
python -I tests/bench/chart_comparison.py --rounds 5
python tests/bench/plot_comparison.py tests/output/comparison.json tests/output/comparison.png
```
