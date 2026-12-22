# Matplotlib 3.11.2 → matplotlib-rs 0.1.4

[Overview 圖解](comparison.png) · [Tables 數據](#plot-types) · [Variants 變體](#variants) · [Still slower 仍較慢](#still-slower) · [Scripts 腳本](#scripts) · [Method 方法](#method) · [JSON](comparison.json)

We tested all 37 entries in the [Matplotlib plot types index](https://matplotlib.org/3.11.2/plot_types/index.html), eight more workloads from the repository and all 75 [comparison scripts](../../tests/compare/cases). The first two groups measure figure creation through the first draw. Script timings also include imports, data preparation and PNG output. The two timing scopes are summarized separately.

涵蓋 Matplotlib 官方圖表索引全部 37 個項目、專案另外 8 個案例，以及 75 支比對腳本。前兩組測量建圖至首次繪製，腳本另含匯入套件、產生資料與存檔。這份測試未涵蓋官方範例庫的每一支腳本或所有參數組合。

| Group | Identical RGBA | Faster | Median speedup | Lower peak RSS | Median saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plot types · 官方圖種 | 37/37 | 31/37 | 1.40× | 30/37 | 8.6% |
| Variants · 其他案例 | 8/8 | 8/8 | 2.94× | 5/8 | 5.4% |
| Scripts · 腳本 | 75/75 | 75/75 | 2.42× | 70/75 | 8.4% |

Group medians weight all pixel-identical cases equally, regardless of run time. Small differences may reflect run-to-run noise.

僅將逐像素一致的案例納入各組統計。每個案例的速度比與節省率各算一次，再取中位數。微小差異可能來自測量波動。

The earlier 0.1.2 results came from a different machine, so do not read the change in absolute times as a version difference. [Still slower](#still-slower) compares 0.1.2 and 0.1.4 on the same machine.

先前的 0.1.2 數據來自另一台機器，不能把絕對時間的變化當成版本差異。同一台機器的版本對照見[仍較慢的圖種](#still-slower)。

![Speedup on a log scale and percentage of peak RSS saved by plot type](comparison.png)

## Plot types

**Matplotlib → matplotlib-rs** in both numeric pairs. Speedup = Matplotlib time ÷ matplotlib-rs time. Below 1× means slower. Saved = 100 × (1 − matplotlib-rs peak RSS ÷ Matplotlib peak RSS). **Negative means more memory.** Ratios use unrounded medians.

兩欄箭頭都由原版指向 Rust 版。時間單位為毫秒，峰值常駐記憶體單位為 MiB。速度比小於 1× 代表較慢，**節省率為負代表更耗記憶體**。所有比率皆以未四捨五入的中位數計算。

### Basic · 基本圖

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `plot` | 1M | 132.0 → 80.2 | 1.65× | 142.8 → 152.9 | -7.1% |
| `scatter` | 200k, variable size & color | 2,778.3 → 1,292.8 | 2.15× | 117.2 → 133.6 | -14.0% |
| `bar` | 20k | 11,700.4 → 33.6 | 348.06× | 277.3 → 77.9 | 71.9% |
| `stem` | 20k | 316.9 → 52.5 | 6.04× | 88.0 → 75.4 | 14.3% |
| `fill_between` | 1M | 283.4 → 169.9 | 1.67× | 230.8 → 181.5 | 21.4% |
| `stackplot` | 8 × 200k | 271.5 → 183.0 | 1.48× | 186.1 → 165.4 | 11.1% |
| `stairs` | 50k | 1,980.2 → 174.0 | 11.38× | 159.6 → 177.4 | -11.2% |

### Statistics · 統計圖

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `hist` | 10M, 200 bins | 242.4 → 75.7 | 3.20× | 159.6 → 149.0 | 6.6% |
| `boxplot` | 1,000 × 200 | 3,976.8 → 60.8 | 65.37× | 183.9 → 84.5 | 54.0% |
| `errorbar` | 20k | 261.7 → 41.4 | 6.32× | 90.4 → 78.6 | 13.1% |
| `violinplot` | 300 × 2,000 | 1,054.1 → 331.0 | 3.18× | 93.5 → 82.6 | 11.7% |
| `eventplot` | 50 × 1,000 | 241.4 → 221.6 | 1.09× | 97.0 → 89.2 | 8.1% |
| `hist2d` | 2M, 500² bins | 375.2 → 91.0 | 4.12× | 189.0 → 116.2 | 38.5% |
| `hexbin` | 1M, grid 150 | 230.1 → 97.1 | 2.37× | 183.1 → 91.9 | 49.8% |
| `pie` | 500 | 283.3 → 57.5 | 4.92× | 88.0 → 75.3 | 14.4% |
| `ecdf` | 250k | 121.8 → 103.7 | 1.17× | 134.2 → 112.8 | 15.9% |

### Arrays · 陣列與向量場

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `imshow` | 4,000² | 734.8 → 352.5 | 2.08× | 1,100.0 → 389.6 | 64.6% |
| `pcolormesh` | 1,000² | 353.8 → 134.4 | 2.63× | 169.5 → 145.8 | 14.0% |
| `contour` | 500², levels=20 | 211.0 → 169.3 | 1.25× | 97.9 → 100.1 | -2.3% |
| `contourf` | 1,000², levels=20 | 1,012.4 → 535.1 | 1.89× | 196.4 → 265.3 | -35.1% |
| `barbs` | 50² | 115.6 → 87.2 | 1.33× | 82.6 → 74.9 | 9.3% |
| `quiver` | 100² | 95.1 → 58.3 | 1.63× | 88.4 → 79.1 | 10.5% |
| `streamplot` | 100², density=1.5 | 345.5 → 333.7 | 1.04× | 82.3 → 75.1 | 8.8% |

### Triangulation · 三角網格

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `tricontour` | 10k, levels=20 | 92.0 → 83.2 | 1.11× | 85.8 → 75.1 | 12.5% |
| `tricontourf` | 10k, levels=20 | 86.1 → 76.1 | 1.13× | 85.8 → 75.5 | 12.0% |
| `tripcolor` | 10k | 133.0 → 144.5 | 0.92× | 90.0 → 82.2 | 8.6% |
| `triplot` | 10k | 130.5 → 92.9 | 1.40× | 96.6 → 93.1 | 3.6% |

### 3D · 立體圖

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `bar3d` | 20 × 20 | 94.5 → 85.3 | 1.11× | 82.8 → 86.6 | -4.6% |
| `fill_between3d` | 2 × 1,000 | 68.7 → 77.4 | 0.89× | 81.8 → 78.1 | 4.5% |
| `plot3d` | 100k | 102.0 → 88.2 | 1.16× | 95.8 → 90.2 | 5.9% |
| `quiver3d` | 1,000 | 78.8 → 81.7 | 0.96× | 83.2 → 79.2 | 4.9% |
| `scatter3d` | 10k | 146.5 → 132.9 | 1.10× | 85.3 → 81.1 | 4.8% |
| `stem3d` | 1,000 | 111.0 → 84.3 | 1.32× | 87.7 → 91.2 | -4.1% |
| `plot_surface` | 80² | 92.1 → 105.4 | 0.87× | 84.9 → 82.7 | 2.5% |
| `plot_trisurf` | 2,000 | 75.0 → 113.4 | 0.66× | 84.1 → 81.6 | 2.9% |
| `voxels` | 12³ | 762.7 → 680.4 | 1.12× | 88.0 → 81.1 | 7.9% |
| `plot_wireframe` | 80² | 78.7 → 81.6 | 0.96× | 83.1 → 76.9 | 7.4% |

## Variants

These rows complete the [24 large-data benchmarks](../../tests/bench/basic_charts.py). The other 16 appear above. The [additional cases](../../tests/bench/plot_types.py) supply the remaining 21 plot types.

專案原有 24 個大量資料案例中，16 個列在上方，其餘 8 個列於此處。另補測 21 種圖表。

| Chart | Input | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| `lines_many` | 20 × 100k | 368.3 → 261.8 | 1.41× | 189.7 → 226.1 | -19.2% |
| `line_markers` | 200k, o- | 195.6 → 50.5 | 3.88× | 92.6 → 88.7 | 4.2% |
| `line_dashed` | 1M, dashed | 134.8 → 80.4 | 1.68× | 142.8 → 152.3 | -6.7% |
| `scatter_uniform` | 1M, uniform | 501.4 → 177.0 | 2.83× | 146.4 → 118.8 | 18.8% |
| `barh` | 20k, outlined | 11,521.2 → 62.1 | 185.48× | 282.5 → 77.9 | 72.4% |
| `hist_many_bins` | 2M, 10k bins | 4,781.0 → 36.6 | 130.64× | 194.7 → 91.5 | 53.0% |
| `hist_step` | 3 × 2M, 2k bins | 259.5 → 85.4 | 3.04× | 167.1 → 156.1 | 6.6% |
| `step` | 1M | 220.5 → 150.8 | 1.46× | 195.8 → 214.2 | -9.4% |

## Still slower

Six plot types were slower than Matplotlib in the five-round run above: `plot_trisurf` (0.66×), `plot_surface` (0.87×), `fill_between3d` (0.89×), `tripcolor` (0.92×), `plot_wireframe` (0.96×) and `quiver3d` (0.96×). No variant or script was slower.

Many of these charts take under 150 ms and vary between runs. We therefore repeated all ten 3D types and five other close cases with 15 rounds, and ran the 3D types with 0.1.2 on the same machine. Rounds won counts the pairs in which matplotlib-rs was faster.

- **Clearly slower:** `plot_surface`, which won only 1 of 15 rounds.
- **Slightly slower in both runs:** `quiver3d`, `plot_wireframe`, `plot_trisurf` and `fill_between3d`, at 0.92–0.95× in the rerun.
- **Not confirmed:** `tripcolor` was faster in the rerun (1.14×). `streamplot`, `bar3d` and `voxels` were within 2% of Matplotlib in the rerun and faster in the main run.
- **Since 0.1.2:** the 3D types other than `plot_surface`, `scatter3d` and `voxels` rose from 0.70–0.81× to 0.92–1.05×. Those three changed less.

五輪測試中有 6 種圖表慢於原版，如上所列；8 個變體與 75 支腳本都沒有變慢。這些圖多半不到 150 毫秒，各輪波動較大，因此另以 15 輪重測全部 3D 圖與 5 種速度接近的圖，並在同一台機器用 0.1.2 重測 3D 圖。

- **明確較慢：** `plot_surface`，15 輪只有 1 輪較快。
- **兩次都略慢：** `quiver3d`、`plot_wireframe`、`plot_trisurf`、`fill_between3d`，重測為 0.92–0.95×。
- **未獲重測支持：** `tripcolor` 重測反而較快（1.14×）。`streamplot`、`bar3d`、`voxels` 重測與原版相差 2% 以內，主測試則較快。
- **與 0.1.2 相比：** 除 `plot_surface`、`scatter3d`、`voxels` 變化較小外，其餘 3D 圖從 0.70–0.81× 提升到 0.92–1.05×。

| Chart | 0.1.4, 5 rounds | 0.1.4 time, 15 rounds (ms) | 0.1.4, 15 rounds | Rounds won | 0.1.2, 15 rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| `plot_surface` | 0.87× | 88.2 → 104.1 | 0.85× | 1/15 | 0.82× |
| `quiver3d` | 0.96× | 78.2 → 85.1 | 0.92× | 4/15 | 0.72× |
| `plot_wireframe` | 0.96× | 76.3 → 81.7 | 0.93× | 7/15 | 0.73× |
| `plot_trisurf` | 0.66× | 81.7 → 86.0 | 0.95× | 5/15 | 0.70× |
| `fill_between3d` | 0.89× | 73.8 → 77.6 | 0.95× | 7/15 | 0.72× |
| `streamplot` | 1.04× | 354.7 → 360.2 | 0.98× | 8/15 | — |
| `bar3d` | 1.11× | 88.9 → 90.5 | 0.98× | 10/15 | 0.72× |
| `voxels` | 1.12× | 576.1 → 581.1 | 0.99× | 7/15 | 0.99× |
| `stem3d` | 1.32× | 82.3 → 81.9 | 1.00× | 8/15 | 0.79× |
| `plot3d` | 1.16× | 84.7 → 80.8 | 1.05× | 8/15 | 0.81× |
| `tripcolor` | 0.92× | 132.5 → 116.4 | 1.14× | 12/15 | — |
| `scatter3d` | 1.10× | 143.3 → 115.5 | 1.24× | 14/15 | 1.11× |
| `tricontour` | 1.11× | 95.6 → 75.8 | 1.26× | 12/15 | — |
| `eventplot` | 1.09× | 301.2 → 230.9 | 1.30× | 14/15 | — |
| `tricontourf` | 1.13× | 99.3 → 73.3 | 1.35× | 13/15 | — |

[Rerun JSON · 重測數據](comparison-rerun.json)

## Scripts

The installed wheels matched on **all 75 scripts**, 123 PNGs in total. A script passes only if all its PNGs match after decoding. The set has grown from 61 scripts since the 0.1.2 report. `text_mono` and `titles_twins`, which 0.1.2 failed, now match.

兩套已發行的 wheel 有 **75/75** 支腳本輸出完全相同，共 123 張 PNG。每張 PNG 解碼後像素都相同才算通過。腳本從 0.1.2 報告的 61 支增為 75 支，當時未通過的 `text_mono` 與 `titles_twins` 現已一致。

| Script | PNGs | Time (ms) | Speedup | Peak RSS (MiB) | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| [`align_labels`](../../tests/compare/cases/align_labels.py) | 3 | 1,155.2 → 549.2 | 2.10× | 89.7 → 83.0 | 7.5% |
| [`annotate_arrows`](../../tests/compare/cases/annotate_arrows.py) | 1 | 398.3 → 159.4 | 2.50× | 78.8 → 70.9 | 10.0% |
| [`aspect_axis_off`](../../tests/compare/cases/aspect_axis_off.py) | 1 | 464.8 → 152.8 | 3.04× | 79.0 → 69.5 | 12.1% |
| [`bar_basic`](../../tests/compare/cases/bar_basic.py) | 1 | 388.4 → 162.4 | 2.39× | 78.4 → 71.4 | 8.9% |
| [`bar_hatch_labels`](../../tests/compare/cases/bar_hatch_labels.py) | 1 | 382.0 → 161.9 | 2.36× | 78.8 → 72.0 | 8.7% |
| [`barh_stacked`](../../tests/compare/cases/barh_stacked.py) | 1 | 538.2 → 160.3 | 3.36× | 78.6 → 71.6 | 8.9% |
| [`bbox_tight`](../../tests/compare/cases/bbox_tight.py) | 1 | 421.6 → 228.3 | 1.85× | 79.6 → 73.9 | 7.1% |
| [`blit_regions`](../../tests/compare/cases/blit_regions.py) | 3 | 423.7 → 206.1 | 2.06× | 79.6 → 72.9 | 8.4% |
| [`boxplot_basic`](../../tests/compare/cases/boxplot_basic.py) | 1 | 402.2 → 157.5 | 2.55× | 80.9 → 73.7 | 9.0% |
| [`boxplot_variants`](../../tests/compare/cases/boxplot_variants.py) | 5 | 1,108.3 → 427.1 | 2.60× | 98.5 → 89.6 | 9.0% |
| [`clip_boxes`](../../tests/compare/cases/clip_boxes.py) | 3 | 733.3 → 271.9 | 2.70× | 82.3 → 76.6 | 7.0% |
| [`clip_paths`](../../tests/compare/cases/clip_paths.py) | 1 | 520.3 → 299.1 | 1.74× | 84.1 → 83.4 | 0.9% |
| [`contour_basic`](../../tests/compare/cases/contour_basic.py) | 1 | 426.4 → 159.8 | 2.67× | 80.0 → 73.2 | 8.4% |
| [`contour_labels`](../../tests/compare/cases/contour_labels.py) | 1 | 482.1 → 192.8 | 2.50× | 80.6 → 73.8 | 8.5% |
| [`custom_scale_norm`](../../tests/compare/cases/custom_scale_norm.py) | 1 | 479.5 → 176.7 | 2.71× | 81.7 → 75.0 | 8.2% |
| [`cycle_colors`](../../tests/compare/cases/cycle_colors.py) | 4 | 862.2 → 333.1 | 2.59× | 84.3 → 77.6 | 7.9% |
| [`dates_autofmt`](../../tests/compare/cases/dates_autofmt.py) | 1 | 402.3 → 205.7 | 1.96× | 81.1 → 74.5 | 8.2% |
| [`dates_basic`](../../tests/compare/cases/dates_basic.py) | 1 | 440.0 → 226.6 | 1.94× | 78.6 → 71.9 | 8.6% |
| [`errorbar_basic`](../../tests/compare/cases/errorbar_basic.py) | 1 | 416.2 → 172.1 | 2.42× | 78.6 → 71.4 | 9.1% |
| [`errorbar_fill_log`](../../tests/compare/cases/errorbar_fill_log.py) | 1 | 521.4 → 258.0 | 2.02× | 81.9 → 78.5 | 4.1% |
| [`figure_lists`](../../tests/compare/cases/figure_lists.py) | 3 | 475.4 → 167.0 | 2.85× | 79.2 → 72.1 | 9.0% |
| [`fill_between`](../../tests/compare/cases/fill_between.py) | 1 | 385.3 → 151.3 | 2.55× | 78.7 → 71.6 | 8.9% |
| [`fonts_fallback`](../../tests/compare/cases/fonts_fallback.py) | 1 | 377.7 → 150.1 | 2.52× | 78.5 → 70.5 | 10.2% |
| [`fonts_otf`](../../tests/compare/cases/fonts_otf.py) | 1 | 525.0 → 313.4 | 1.68× | 83.2 → 110.2 | -32.4% |
| [`hexbin_hist2d`](../../tests/compare/cases/hexbin_hist2d.py) | 1 | 418.0 → 179.9 | 2.32× | 81.8 → 75.3 | 8.0% |
| [`hist_basic`](../../tests/compare/cases/hist_basic.py) | 1 | 407.4 → 170.9 | 2.38× | 81.2 → 72.8 | 10.3% |
| [`image_composite`](../../tests/compare/cases/image_composite.py) | 7 | 1,206.7 → 529.5 | 2.28× | 107.2 → 94.0 | 12.3% |
| [`imshow_basic`](../../tests/compare/cases/imshow_basic.py) | 1 | 393.7 → 163.0 | 2.42× | 80.7 → 72.6 | 10.1% |
| [`imshow_large`](../../tests/compare/cases/imshow_large.py) | 2 | 2,107.6 → 989.8 | 2.13× | 208.4 → 179.6 | 13.8% |
| [`imshow_variants`](../../tests/compare/cases/imshow_variants.py) | 1 | 639.8 → 223.7 | 2.86× | 91.7 → 79.9 | 12.9% |
| [`inset_secondary`](../../tests/compare/cases/inset_secondary.py) | 2 | 559.7 → 294.1 | 1.90× | 83.6 → 80.6 | 3.6% |
| [`legend_basic`](../../tests/compare/cases/legend_basic.py) | 1 | 399.1 → 157.1 | 2.54× | 78.9 → 71.9 | 8.9% |
| [`legend_order`](../../tests/compare/cases/legend_order.py) | 1 | 684.4 → 272.2 | 2.51× | 81.6 → 75.9 | 7.0% |
| [`line_basic`](../../tests/compare/cases/line_basic.py) | 1 | 421.8 → 162.3 | 2.60× | 78.7 → 69.4 | 11.8% |
| [`lines_styles`](../../tests/compare/cases/lines_styles.py) | 1 | 443.3 → 157.3 | 2.82× | 78.2 → 68.7 | 12.1% |
| [`log_scale`](../../tests/compare/cases/log_scale.py) | 1 | 586.9 → 322.9 | 1.82× | 83.5 → 76.8 | 8.0% |
| [`mesh_raster_links`](../../tests/compare/cases/mesh_raster_links.py) | 1 | 785.0 → 286.6 | 2.74× | 81.7 → 77.0 | 5.7% |
| [`mosaic_constrained`](../../tests/compare/cases/mosaic_constrained.py) | 1 | 563.9 → 330.0 | 1.71× | 82.2 → 76.6 | 6.7% |
| [`owned_line_styles`](../../tests/compare/cases/owned_line_styles.py) | 1 | 1,536.5 → 274.3 | 5.60× | 82.5 → 75.6 | 8.3% |
| [`owned_path_effects`](../../tests/compare/cases/owned_path_effects.py) | 2 | 541.6 → 313.7 | 1.73× | 83.7 → 81.2 | 2.9% |
| [`owned_text_bbox`](../../tests/compare/cases/owned_text_bbox.py) | 1 | 874.9 → 451.5 | 1.94× | 83.4 → 78.6 | 5.8% |
| [`pcolormesh_basic`](../../tests/compare/cases/pcolormesh_basic.py) | 1 | 434.2 → 169.7 | 2.56× | 79.5 → 72.0 | 9.5% |
| [`pie_basic`](../../tests/compare/cases/pie_basic.py) | 1 | 368.4 → 190.0 | 1.94× | 77.2 → 70.5 | 8.7% |
| [`plot3d_basic`](../../tests/compare/cases/plot3d_basic.py) | 1 | 495.7 → 235.9 | 2.10× | 80.3 → 76.8 | 4.3% |
| [`plot3d_more`](../../tests/compare/cases/plot3d_more.py) | 1 | 588.1 → 400.2 | 1.47× | 85.0 → 81.8 | 3.8% |
| [`polar_basic`](../../tests/compare/cases/polar_basic.py) | 1 | 436.5 → 183.9 | 2.37× | 79.0 → 74.1 | 6.2% |
| [`polar_more`](../../tests/compare/cases/polar_more.py) | 1 | 751.8 → 429.3 | 1.75× | 86.5 → 84.0 | 2.9% |
| [`projection_axis_classes`](../../tests/compare/cases/projection_axis_classes.py) | 1 | 434.8 → 236.5 | 1.84× | 80.0 → 75.4 | 5.7% |
| [`pyplot_state`](../../tests/compare/cases/pyplot_state.py) | 2 | 539.5 → 157.7 | 3.42× | 79.5 → 71.8 | 9.8% |
| [`quiver_stream`](../../tests/compare/cases/quiver_stream.py) | 1 | 628.9 → 389.5 | 1.61× | 80.8 → 75.2 | 6.9% |
| [`rc_context_ticks`](../../tests/compare/cases/rc_context_ticks.py) | 2 | 485.6 → 194.3 | 2.50× | 81.0 → 74.9 | 7.4% |
| [`savefig_options`](../../tests/compare/cases/savefig_options.py) | 4 | 478.5 → 219.3 | 2.18× | 78.7 → 72.8 | 7.5% |
| [`scatter_basic`](../../tests/compare/cases/scatter_basic.py) | 1 | 461.3 → 175.0 | 2.64× | 81.1 → 72.8 | 10.2% |
| [`scatter_cmap`](../../tests/compare/cases/scatter_cmap.py) | 1 | 569.2 → 229.5 | 2.48× | 81.6 → 74.4 | 8.8% |
| [`spans_lines`](../../tests/compare/cases/spans_lines.py) | 1 | 443.7 → 173.7 | 2.55× | 78.7 → 71.6 | 9.1% |
| [`spines_ticks`](../../tests/compare/cases/spines_ticks.py) | 1 | 456.9 → 146.1 | 3.13× | 80.4 → 70.1 | 12.8% |
| [`stack_step`](../../tests/compare/cases/stack_step.py) | 1 | 397.4 → 160.9 | 2.47× | 79.0 → 70.8 | 10.5% |
| [`styles`](../../tests/compare/cases/styles.py) | 5 | 615.7 → 251.1 | 2.45× | 80.7 → 73.6 | 8.8% |
| [`subfigures`](../../tests/compare/cases/subfigures.py) | 1 | 556.0 → 248.0 | 2.24× | 79.9 → 74.2 | 7.2% |
| [`subfigures_nested`](../../tests/compare/cases/subfigures_nested.py) | 2 | 804.3 → 370.0 | 2.17× | 85.6 → 79.2 | 7.5% |
| [`subplots_grid`](../../tests/compare/cases/subplots_grid.py) | 1 | 456.7 → 161.1 | 2.83× | 80.0 → 70.3 | 12.1% |
| [`table_basic`](../../tests/compare/cases/table_basic.py) | 1 | 389.7 → 173.4 | 2.25× | 78.2 → 72.4 | 7.4% |
| [`text_annot`](../../tests/compare/cases/text_annot.py) | 1 | 414.0 → 166.2 | 2.49× | 78.8 → 70.7 | 10.2% |
| [`text_hinting`](../../tests/compare/cases/text_hinting.py) | 7 | 1,526.8 → 707.9 | 2.16× | 90.2 → 99.3 | -10.1% |
| [`text_mono`](../../tests/compare/cases/text_mono.py) | 3 | 627.4 → 306.1 | 2.05× | 87.2 → 91.5 | -4.8% |
| [`text_styles`](../../tests/compare/cases/text_styles.py) | 1 | 445.3 → 233.1 | 1.91× | 80.2 → 80.7 | -0.6% |
| [`tick_value_types`](../../tests/compare/cases/tick_value_types.py) | 1 | 589.2 → 198.9 | 2.96× | 82.1 → 76.3 | 7.0% |
| [`ticks_custom`](../../tests/compare/cases/ticks_custom.py) | 1 | 407.4 → 142.6 | 2.86× | 78.9 → 70.7 | 10.5% |
| [`tight_layout`](../../tests/compare/cases/tight_layout.py) | 1 | 594.4 → 256.6 | 2.32× | 80.7 → 74.9 | 7.2% |
| [`titles_twins`](../../tests/compare/cases/titles_twins.py) | 7 | 2,184.8 → 746.8 | 2.93× | 100.8 → 96.2 | 4.6% |
| [`toolkits`](../../tests/compare/cases/toolkits.py) | 1 | 793.8 → 333.9 | 2.38× | 88.9 → 83.3 | 6.3% |
| [`toolkits_parasites`](../../tests/compare/cases/toolkits_parasites.py) | 1 | 619.2 → 450.7 | 1.37× | 82.2 → 83.4 | -1.5% |
| [`tri_plots`](../../tests/compare/cases/tri_plots.py) | 1 | 462.7 → 173.9 | 2.66× | 83.8 → 75.9 | 9.4% |
| [`twinx_basic`](../../tests/compare/cases/twinx_basic.py) | 1 | 423.3 → 196.8 | 2.15× | 79.1 → 69.7 | 11.9% |
| [`violin_stem`](../../tests/compare/cases/violin_stem.py) | 1 | 489.4 → 176.9 | 2.77× | 83.4 → 76.1 | 8.8% |

## Method

- Measured 2026-12-22 on a cloud VM: Ubuntu 24.04.5 x86-64, Intel Xeon at 2.10 GHz (family 6, model 207), four vCPUs, no visible CPU quota, 16 GiB memory. CPython 3.12.3, NumPy 2.3.5, Pillow 13.0.0. PyPI wheels for both libraries. The [case definitions](https://github.com/g21589/matplotlib-rs/tree/976965f97e288bdc550027c67662def616ce98a4/tests) are those of the 0.1.4 source.
- Five fresh interpreter pairs per case, run sequentially with alternating order after a font-cache warmup. Agg, [no font hinting](../../tests/mplrc/matplotlibrc), two Rust threads, redraw cache off, one BLAS thread. Inter, Loma and Unifont were installed.
- Chart cases use a fixed seed (20261031) and an 800 × 600 canvas. The timer starts before `subplots` and stops after `canvas.draw()`. It excludes imports, input generation, saving and verification. The script timer starts before loading either library and includes all PNG writes. Neither timer includes interpreter launch.
- Peak RSS is Linux `VmHWM` from process start through the timed work. It includes the interpreter, imports, inputs, native allocations and any temporary peaks. It does not isolate renderer allocations. SHA-256 covers dimensions and RGBA bytes after timing and memory measurement. Each implementation must reproduce its own pixels across all five rounds.

### 測試方法

- 兩套件都使用 PyPI 發行版。每個案例先後執行兩套實作，各開 5 個全新行程，逐輪交換執行順序，事先預熱字型快取。測試用 Agg、關閉字型微調及重繪快取，Rust 用 2 條執行緒，BLAS 用 1 條。系統已安裝 Inter、Loma 和 Unifont。測試機為 4 個 vCPU、16 GiB 記憶體的雲端虛擬機。
- 單一圖表以固定亂數種子產生資料，計時從 `subplots` 到首次 `canvas.draw()` 結束，畫布為 800 × 600。腳本計時從匯入繪圖套件前開始，到腳本寫完 PNG 並執行完畢。兩者都不含啟動 Python 行程。
- 峰值 RSS 採 Linux `VmHWM`，涵蓋行程啟動至計時結束的所有常駐記憶體高峰，包括匯入、輸入資料與原生配置。完成量測才以尺寸及 RGBA 像素計算 SHA-256。每套實作的五輪輸出也必須彼此一致。

### Reproduce · 重跑

From a Linux checkout with Python 3.12, run the [benchmark](../../tests/bench/chart_comparison.py) and [plot the results](../../tests/bench/plot_comparison.py). A pixel mismatch or failed case returns status 1 after the JSON is written. Use the published JSON to redraw this exact chart.

在 Linux 專案根目錄執行下列指令。遇到像素差異或案例失敗，量測程式會在寫完 JSON 後回傳退出碼 1。若要重畫本報告的圖，可將最後一行輸入檔改成 `docs/benchmarks/comparison.json`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ci.txt matplotlib-rs==0.1.4
python -I tests/bench/chart_comparison.py --rounds 5
python tests/bench/plot_comparison.py tests/output/comparison.json tests/output/comparison.png
```

For the 15-round rerun, use the same environment. For the 0.1.2 column, repeat the command without the last five cases in a second environment with `matplotlib-rs==0.1.2`.

15 輪重測使用相同環境。0.1.2 欄位則在另一個安裝 `matplotlib-rs==0.1.2` 的環境執行，並去掉最後 5 個案例。

```bash
python -I tests/bench/chart_comparison.py --suite extra --rounds 15 --output tests/output/rerun.json \
    --cases bar3d fill_between3d plot3d quiver3d scatter3d stem3d plot_surface plot_trisurf voxels plot_wireframe \
    tripcolor tricontour tricontourf eventplot streamplot
```
