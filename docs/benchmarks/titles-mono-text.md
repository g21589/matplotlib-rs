# 標題位置（雙軸、子 Axes、align_titles）與單色文字

[上一份報告](scatter-pie-fill-labels.md)留下三項與 Matplotlib 的差異：

- Axes 有雙軸、子 Axes 或 `fig.align_titles()` 時的標題位置；
- `antialiased=False` 的文字；
- offset 文字的 x 座標型別。

現在三項都與 **Matplotlib 3.11.2** 相同，例外見[剩下的差異](#剩下的差異)。

量測對象為本次程式碼，對照 commit `12b0616`（PR #27 合併後，使用它自己建置的擴充模組）與 Matplotlib 3.11.2。

## 結果

- 環境：4 vCPU Intel Xeon 2.10GHz 的 VM（Linux x86_64）、CPython 3.13.18、NumPy 2.3.5，專案 rc（`tests/mplrc`，`text.hinting: no_hinting`）。
- 每個數字是 9 輪全新行程的中位數，每一輪交替三個版本的順序。
- 本次的畫布在每一輪都與 Matplotlib 逐像素相同。`12b0616` 只有反鋸齒文字與 Matplotlib 相同：其他工作負載的標題較低，單色文字也不同。
- 這台 VM 的時間有雜訊，同一版本在不同輪之間可差 10～20%。每輪的時間與畫布的 SHA-256 見 [`titles-mono-text.json`](titles-mono-text.json)。

### 建圖＋首次繪製／重繪（`tests/bench/titles_text.py`，毫秒）

| 工作負載 | Matplotlib | 12b0616 | 本次 | 本次對 Matplotlib |
| --- | ---: | ---: | ---: | ---: |
| `twin_titles` | 506.6／302.3 | 219.8／8.2 | **219.1／8.5** | 2.3×／35× |
| `aligned_titles` | 317.9／189.3 | 163.1／6.6 | **165.8／7.4** | 1.9×／25× |
| `colorbar_titles` | 180.8／87.7 | 155.6／16.4 | **162.0／16.2** | 1.1×／5× |
| `mono_text` | 914.7／351.7 | 236.8／36.6 | **233.6／38.9** | 3.9×／9× |
| `aa_text` | 859.8／348.5 | 242.6／38.8 | **239.5／36.7** | 3.6×／9× |

- 工作負載都是 8 × 6 英吋、100 dpi 的圖：
  - `twin_titles`：3 × 3 個 Axes，各有 `twinx`、有 offset 文字的 `twiny`，以及左、中、右三個標題；
  - `aligned_titles`：3 × 3 個 Axes 加 `fig.align_titles()`，交錯使用上方刻度與有軸標籤的 `secondary_xaxis`，中間的 Axes 有一個 inset；
  - `colorbar_titles`：2 × 2 張影像，各有一個有延伸、有標題的 colorbar；
  - `mono_text`：400 個 `antialiased=False` 的文字，4～30 點，一半旋轉；
  - `aa_text`：同樣的文字，但反鋸齒，作為對照。
- 重繪是之後 10 次 `canvas.draw()` 的中位數。

### 增加的成本

標題現在要取得相關 Axes 的 x 軸 tight bbox 與 offset 文字，Matplotlib 也做同樣的計算。上表中本次與 `12b0616` 的差距在雜訊之內，所以另外以 A/B 量測重繪的增加量：

- 兩個版本交替各跑 10 個全新行程；
- 每個行程取 40 次重繪中最快的一次，再取 10 個行程中最快的；
- 單位為毫秒。

| 圖 | 12b0616 | 本次 | 差 |
| --- | ---: | ---: | ---: |
| 1 個 Axes，有標題 | 1.021 | 0.965 | −0.056 |
| 3 × 3 個 Axes，有標題 | 3.432 | 3.323 | −0.109 |
| `twin_titles` | 7.679 | 8.231 | +0.552 |
| `aligned_titles` | 6.071 | 6.755 | +0.684 |
| 3 × 3，交錯的上方刻度與 `secondary_xaxis`，有標題 | 5.619 | 6.122 | +0.503 |
| 同上，加 `fig.align_titles()` | 5.675 | 6.124 | +0.449 |

- 這樣量仍有約 ±0.3 ms 的雜訊。另一次各 6 個行程的量測中，前兩列是 +0.03 與 +0.14，`twin_titles` 與 `aligned_titles` 是 +0.24 與 +0.33。
- 沒有雙軸、子 Axes 或對齊標題的圖，差異在雜訊之內。
- 其他圖增加的，主要是 Rust 核心為雙軸、secondary axes、inset 與對齊的 Axes 計算 tight bbox 的時間，約為這些圖重繪時間的 3～11%。
- Python 端每次繪製，每個 Axes 只多約 2 µs：交出 Axes 組合，以及檢查 colorbar 外框與雙軸位置。
- 加入「一次繪製只算一次」（第 1 項最後一點）之前，最後一列以各 6 個行程量測是 +1.61 ms：`align_titles` 讓 9 個 Axes 各自計算其他每個 Axes 的頂端。
- 單色字形的點陣化並不比反鋸齒慢，而且字形有快取，所以 `mono_text` 與 `12b0616` 的速度相同。

## 做了什麼

### 1. 標題放在相關 Axes 的頂端之上

Matplotlib 的 `_update_title_position` 會看一組 Axes，把標題放在它們的頂端之上。這組 Axes 是：

- Axes 本身；
- 它的雙軸（`twinx`、`twiny`）；
- 它的子 Axes（inset、`secondary_xaxis`、`secondary_yaxis`）；
- `fig.align_titles()` 把它對齊的 Axes。

每個 Axes 的頂端，在 x 軸在上方時是 x 軸（刻度標籤與軸標籤）的上緣，否則是 Axes 的框；colorbar 的框是含延伸部分的外框。與標題重疊的 y 軸 offset 文字也會把標題往上推。Rust 核心原本只看標題所在的 Axes，所以在這些情況下標題比 Matplotlib 低。現在：

- **哪些 Axes。** 每次繪製前，Python 端把每個 Axes 的這組 Axes 交給 Rust 核心（`_rs_title_axes`），順序就是 Matplotlib 走訪這個 set 的順序。
- **每個 Axes 的頂端。** Rust 核心依這個順序取得每個 Axes 的頂端，並更新它的 y 軸 offset 文字（`Axes::title_extents`）。
- **多個 offset 文字。** 與標題重疊的 offset 文字和 Matplotlib 一樣是直接指定頂端，不是取最大值，所以最後遇到的那一個為準。
- **子 Axes。** 子 Axes 先套用 locator 給的位置（`apply_aspect`）。
- **雙軸的位置。** 一個雙軸的 `apply_aspect` 會設定所有雙軸的位置。所以每個雙軸在繪製時重新套用自己的位置。繪製後讀回的位置與 Matplotlib 一樣，是最後繪製的那一個所設定的。預設是 locator 給的位置，與原本的位置可能差一個捨入誤差。
- **由 Python 繪製的 Axes。** polar、3D、axisartist 等 Axes 與 Rust 繪製的 Axes 在同一組時，雙方互相提供頂端與 offset 文字的範圍。
- **單獨繪製一個 Axes。** 只呼叫 `ax.draw(renderer)`、不繪製整張圖時，也會先準備它的子 Axes。它的雙軸與對齊的 Axes 不會被繪製，但會更新資料範圍與 ticker：Matplotlib 計算它們的 tight bbox 時也會這樣做，條件也相同。繪製後讀回它們的 offset 文字與軸標籤位置。
- **一次繪製只算一次。** `align_titles` 的每個 Axes 都要取得同一組其他每個 Axes 的頂端。所以一次繪製內，位置與外框沒有改變的 Axes 只計算一次頂端。

### 2. `antialiased=False` 的文字改用 FreeType 的單色光柵器

Matplotlib 以 FreeType 的單色模式（`RenderMode.MONO`）繪製不反鋸齒的字形。本專案原本以 50% 覆蓋率為門檻轉換反鋸齒的結果，依字型與大小，77～90% 的字形至少有一個像素不同。

`src/font/raster.rs` 移植了 FreeType 2.14.3 的單色光柵器 `ftraster.c`，包括：

- 與 FreeType 相同的點陣框捨入與每列位元組數；
- `y_ppem < 24` 時的高精度模式，TrueType 與 CFF 字型都一樣；
- drop-out 控制（模式 1，水平與垂直兩個方向的掃描）；
- 16 KB 的記憶池，以及記憶池不足時把字形分成幾段（band）再畫。

Agg 後端與 Matplotlib 一樣把 0／1 的點陣乘以 255。字形快取照舊使用：單色字形在整數位移下不變。
10 pt 的字形，單色點陣化約 5.1 µs，反鋸齒約 6.0 µs。

### 3. offset 文字的 x 座標保留 Matplotlib 的型別

Matplotlib 把 offset 文字的 x 初始化為整數 `0` 或 `1`，之後只計算 y。本專案繪製後讀回位置時，把 x 寫成了 float（例如 `1.0`）。現在讀回時，數值沒有改變就保留原本的值與型別；第一次讀回除外，這時一律寫入。

## 剩下的差異

- **多個 offset 文字壓到標題。** 有時同一組中有多個 Axes 的 y 軸 offset 文字都與標題重疊。這時 Matplotlib 採用走訪 set 時最後遇到的那一個。
  - set 的順序取決於各 Axes 的記憶體位址。例如在 Matplotlib 中，先在 `twinx()` 之前建立兩個一般 Python 物件，標題就會換到另一個 offset 文字的高度。
  - 本專案以相同方式走訪自己的 Axes 物件組成的 set，所以兩邊可能落在不同的那一個。
  - 下面 49 個標題情境中唯一不同的一個就是這種情況：一個 Axes 的 offset 文字是 mathtext，它的 twinx 是一般 offset 文字。
- **字形 hinting。** 本專案不做 hinting，與 `text.hinting: no_hinting` 相同，比較都使用這個設定。Matplotlib 預設的 `text.hinting: default` 用 FreeType 的原生 hinting，字形形狀與寬度會略有不同。README 有說明。
- **刻度標籤座標的型別。** Matplotlib 的刻度標籤座標有時是 `np.float64`，有時是整數 `0`／`1`；本專案一律是 float。這次沒有處理，另外提出了一個任務建議。
- **刻度的讀取會套用待處理的自動縮放。** 本專案的 `Axis.get_ticks_position()`、`get_major_ticks(n)` 與 `get_minor_ticks(n)` 會先套用待處理的自動縮放，Matplotlib 不會。之後再關閉自動縮放時，軸的範圍會不同。這是原本就有的行為，與這次的改動無關，當時沒有處理。之後已修正，見[刻度的讀取](tick-reads.md)。

## 驗證

- **單色字形，與 Matplotlib 的 FreeType 逐一比較 `RenderMode.MONO` 的結果：**
  - 40 個內建 TrueType 字型，113,382 次點陣化；
  - 64,000 個邊界情況：1～7 px 的大小，23.9／24／24.1 點，200～600 dpi 下 100～300 點的大字（會分段），以及斜切、縮放與隨機的變換矩陣；
  - 47 個 CFF 字型，131,600 次點陣化。

  全部相同。`tests/lowlevel/diff_font.py` 與 `diff_font_cff.py` 也加入了單色的比較：每次 CI 比較 DejaVu Sans 與 DejaVu Serif Italic 的每個字形（3 種大小，隨機的次像素位移），以及隨機變換下的字形。
- **單色文字的畫布：**
  - 9 個情境（各種字型、大小、旋轉、mathtext、dpi 與 `bbox_inches="tight"`）的畫布與存檔，與 Matplotlib 逐像素相同；
  - 新的比較案例 `tests/compare/cases/text_mono.py` 有 3 張圖，SVG／PDF／EPS 也相同；
  - 改回 50% 門檻時，77～90% 的字形不同。
- **標題位置：**
  - 49 個情境的標題位置、畫布與 `bbox_inches="tight"` 的存檔，與 Matplotlib 比較。情境包括雙軸、inset、secondary axes、`align_titles`、colorbar、polar 與 subfigure。48 個相同，另一個見上一節。
  - 雙軸繪製後的位置有 6 個情境，全部相同。
  - 單獨繪製一個 Axes 有 17 個情境，比較標題位置、像素、各 Axes 的待更新範圍、offset 文字與軸標籤位置，全部相同。
  - 新的比較案例 `tests/compare/cases/titles_twins.py`。
- **`tests/unit/test_title_position.py`（新增）：**
  - 20 個測試，涵蓋雙軸、offset 文字、inset、secondary axes、`align_titles`（含 polar）、colorbar、單獨繪製一個 Axes、雙軸繪製後的位置與 offset 文字的型別；
  - 同一份測試以 Matplotlib 3.11.2 執行也全部通過；
  - 21 種故意改錯的程式（例如不看雙軸、不看子 Axes、不讀回位置、單獨繪製時不更新相關 Axes，或在不該更新時更新）全部被測出。
- **`src/font/raster.rs` 的 Rust 測試：** 正方形、點陣框，以及 16 個方向交錯的同心正方形。後者強迫分段，並以奇偶規則檢查每個像素。
- **整套測試：**
  - `scripts/test_rust.sh`：52 個通過、2 個略過；
  - 完整的 `scripts/ci_test.sh`：22 個單元測試檔，其中 unittest 共 202 個測試；
  - `tests/compare` 的 61 個案例全部相同。

## 重現

```bash
# 基礎版本：commit 12b0616 的 python 目錄（含已建置的擴充模組）
python tests/bench/titles_text.py --rounds 9 --base-source /path/to/12b0616/python \
    --output tests/output/titles-text
```
