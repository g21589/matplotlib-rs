# 官方 37 種圖：從執行腳本到寫出 PNG

目標是 Matplotlib 官方圖種（plot types）的每支腳本都在 **0.01 秒**內從頭跑到寫出 PNG，且像素不變。

- **37 支中有 34 支在 10 毫秒內完成**，最慢的一支 8.8 毫秒。
- 另外 3 支（`contour`、`contourf`、`streamplot`）要 13～15 毫秒。其中約 6.6 毫秒是腳本自己用 NumPy 算資料，
  matplotlib-rs 的部分都在 8.7 毫秒以內。
- 37 張圖與 Matplotlib 3.11.2、與修改前的版本都**逐像素相同**。
- 全部合計 1343 毫秒（Matplotlib）→ 793（修改前）→ **257**。

## 測試方法

- [`tests/bench/official_plot_types.py`](../../tests/bench/official_plot_types.py) 執行 Matplotlib 3.11.2 原始碼中
  `galleries/plot_types` 的 37 支腳本，不改內容。每支腳本用一個新行程，先完整跑一次，再計時取中位數
  （matplotlib-rs 20 次，Matplotlib 10 次）。
- 計時從腳本第一行開始，到 `savefig` 把 PNG 寫進記憶體為止。解析度用官方樣式的設定（200 × 200 像素）。
- **不含啟動 Python 和匯入套件**。新行程光是啟動 Python 並匯入 NumPy 就約需 60 毫秒，
  套件本身的啟動時間見[啟動報告](startup.md)。
- 「資料」是腳本在建立圖表前自己做的計算，「繪圖」是其餘部分，包含建圖、繪製與 PNG 壓縮。
- 「修改前」是 commit `ceb018f`（PR 35 之前），三者在同一台機器上依序量測，期間沒有其他工作。
- 環境：CPython 3.13、NumPy 2.3.5、Linux x86_64、Intel Xeon、4 vCPU。
  同一台機器在不同時間的速度約有 ±12% 的變動。原始數據見 [`official-plot-types.json`](official-plot-types.json)。

## 超過 10 毫秒的 3 支腳本

| 腳本（毫秒） | 資料 | 繪圖 | 合計 |
| --- | ---: | ---: | ---: |
| `arrays/contour` | 6.6 | 6.6 | 13.3 |
| `arrays/contourf` | 6.6 | 6.7 | 13.4 |
| `arrays/streamplot` | 6.6 | 8.5 | 15.2 |

這三支腳本開頭都在 256 × 256 的網格上計算 `Z = (1 - X/2 + X**5 + Y**3) * np.exp(-X**2 - Y**2)`。
時間花在 NumPy 的次方與指數運算，換用哪個繪圖套件都一樣，matplotlib-rs 無法縮短。

## 結果

合計欄為毫秒。最右兩欄是修改後的資料與繪圖時間。

| 腳本 | Matplotlib 3.11.2 | 修改前 | 修改後 | 資料 | 繪圖 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3D/bar3d_simple` | 28.5 | 30.1 | 6.9 | 0.1 | 6.8 |
| `3D/fill_between3d_simple` | 31.5 | 31.4 | 8.6 | 0.1 | 8.4 |
| `3D/plot3d_simple` | 26.8 | 27.4 | 6.6 | 0.1 | 6.4 |
| `3D/quiver3d_simple` | 28.3 | 28.8 | 7.3 | 0.2 | 7.1 |
| `3D/scatter3d_simple` | 32.1 | 32.6 | 7.9 | 0.2 | 7.7 |
| `3D/stem3d` | 28.5 | 29.9 | 7.6 | 0.1 | 7.4 |
| `3D/surface3d_simple` | 37.7 | 35.8 | 8.1 | 0.2 | 7.9 |
| `3D/trisurf3d_simple` | 30.9 | 31.5 | 8.5 | 0.2 | 8.3 |
| `3D/voxels_simple` | 86.2 | 84.9 | 8.8 | 0.1 | 8.7 |
| `3D/wire3d_simple` | 27.9 | 28.8 | 7.4 | 0.3 | 7.1 |
| `arrays/barbs` | 23.4 | 7.5 | 5.0 | 0.2 | 4.9 |
| `arrays/contour` | 37.1 | 18.1 | **13.3** | 6.6 | 6.6 |
| `arrays/contourf` | 36.3 | 17.7 | **13.4** | 6.6 | 6.7 |
| `arrays/imshow` | 30.6 | 8.9 | 5.5 | 0.2 | 5.3 |
| `arrays/pcolormesh` | 27.6 | 7.7 | 5.6 | 0.4 | 5.2 |
| `arrays/quiver` | 27.4 | 7.1 | 4.8 | 0.2 | 4.6 |
| `arrays/streamplot` | 184.7 | 167.0 | **15.2** | 6.6 | 8.5 |
| `basic/bar` | 31.8 | 10.7 | 6.2 | 0.1 | 6.1 |
| `basic/fill_between` | 29.8 | 9.9 | 5.0 | 0.2 | 4.9 |
| `basic/plot` | 30.4 | 9.7 | 4.9 | 0.1 | 4.8 |
| `basic/scatter_plot` | 30.6 | 10.5 | 5.3 | 0.1 | 5.2 |
| `basic/stackplot` | 31.4 | 11.1 | 5.7 | 0.1 | 5.6 |
| `basic/stairs` | 29.2 | 8.6 | 4.4 | 0.1 | 4.2 |
| `basic/stem` | 29.5 | 10.0 | 5.2 | 0.1 | 5.1 |
| `stats/boxplot_plot` | 29.7 | 9.5 | 5.0 | 0.1 | 4.8 |
| `stats/ecdf` | 28.7 | 5.9 | 4.2 | 0.1 | 4.1 |
| `stats/errorbar_plot` | 30.4 | 10.0 | 5.2 | 0.1 | 5.1 |
| `stats/eventplot` | 31.1 | 10.3 | 5.6 | 0.1 | 5.5 |
| `stats/hexbin` | 32.0 | 8.4 | 5.4 | 0.3 | 5.1 |
| `stats/hist2d` | 29.0 | 7.4 | 5.6 | 0.3 | 5.3 |
| `stats/hist_plot` | 36.9 | 11.5 | 6.7 | 0.1 | 6.6 |
| `stats/pie` | 29.1 | 11.2 | 6.3 | 0.2 | 6.0 |
| `stats/violin` | 34.1 | 11.9 | 6.8 | 0.1 | 6.6 |
| `unstructured/tricontour` | 29.6 | 9.9 | 7.6 | 0.2 | 7.4 |
| `unstructured/tricontourf` | 28.7 | 9.6 | 7.4 | 0.2 | 7.2 |
| `unstructured/tripcolor` | 31.5 | 10.7 | 6.7 | 0.2 | 6.6 |
| `unstructured/triplot` | 33.5 | 11.2 | 6.8 | 0.2 | 6.6 |
| **合計** | **1343** | **793** | **257** | **26** | **231** |

## 改了什麼

- PNG 壓縮改用針對圖表影像的壓縮器。檔案內容的位元組會不同，解碼後的像素與中繼資料相同。
  這 37 個檔案合計比修改前大 7%，比 Matplotlib 小 7%。
- 刻度、文字與座標軸的建立略過重複的工作。
- 3D 圖一次投影、排序並繪製整組多邊形。`voxels` 不再逐一複製每個面。
- `streamplot` 的箭頭一次建立、一次繪製。
- 等高線的計算跳過沒有線經過的格子。1000 × 1000 的網格、12 層時，等高線從 40 毫秒降到 4.5 毫秒，
  填色等高線從 49 毫秒降到 5.8 毫秒，座標與順序不變。

## 像素比對

- 37 支官方圖種腳本：與 Matplotlib 3.11.2 相同。
- 官方範例庫中可執行的 467 支腳本：與修改前相同。唯一的例外是 `plot_streamplot`，它把自己的執行時間印在圖上，每次執行都不一樣。
- [`tests/compare`](../../tests/compare) 的 75 個案例：與 Matplotlib 相同，包含 SVG、PDF 與 EPS。
- 4,500 組隨機網格的等高線（含遮罩、缺角與分塊）：與 ContourPy 1.4.0 的點與順序完全相同。

## 重跑

```bash
PYTHONPATH=python python tests/bench/official_plot_types.py matplotlib-3.11.2/galleries/plot_types --output out/rs
python tests/bench/official_plot_types.py matplotlib-3.11.2/galleries/plot_types --impl matplotlib --output out/mpl
```

`--output` 會存下 PNG 與時間，可用來比對兩邊的像素。
