# 延後建立的折線與圖例的最佳位置

`ax.plot(Y)` 這類一次畫出許多條線的呼叫，現在與延後建立的箱形圖、長條圖相同：線條的資料以陣列交給 Rust 核心直接繪製，
`Line2D` 在第一次被讀取時才建立。圖例的預設位置 `loc="best"` 也不再為了找位置而建立這些尚未建立的長條、
箱形圖元件與線條，改由它們的陣列一次轉換座標後交給 Rust 計算。畫布在每一個案例都與官方
**Matplotlib 3.11.2 逐像素相同**。

量測對象為本次程式碼，對照 commit `70a5e94`（#25 合併後，延後建立的長條已在其中）與 Matplotlib 3.11.2。

| 工作負載（建立＋首次繪製，中位數，秒） | Matplotlib 3.11.2 | `70a5e94` | 本次 | 對 Matplotlib | 對 `70a5e94` |
| --- | ---: | ---: | ---: | ---: | ---: |
| plot，2,000 條 × 100 點 | 0.586 | 0.378 | **0.161** | 3.6× | 2.3× |
| plot，2,000 條 × 100 點，單一顏色 | 0.569 | 0.385 | **0.154** | 3.7× | 2.5× |
| plot，500 條＋1 條有標籤的線，圖例 `loc="best"` | 0.216 | 0.168 | **0.120** | 1.8× | 1.4× |
| bar，20,000 根，圖例 `loc="best"` | 8.595 | 0.548 | **0.098** | 88× | 5.6× |
| bar，3 次 × 5,000 根，圖例 `loc="best"` | 6.154 | 0.459 | **0.099** | 62× | 4.6× |
| boxplot，1,000 箱＋1 條有標籤的線，圖例 `loc="best"` | 2.920 | 0.305 | **0.116** | 25× | 2.6× |

## 做了什麼

### 1. `plot` 的多條線在讀取時才建立

`ax.plot(Y)`（`Y` 為 2D 陣列）為每一欄建立一個 `Line2D`，逐一套用樣式、加入 Axes、更新資料範圍並同步到 Rust handle；
數百條線時，這些物件佔了建圖時間的大部分，而多數腳本畫完就存檔，從未讀取它們。

現在同一組 `([x], y, [fmt])` 有 32 條以上、每條最多 1,000 點的線時，`plot` 不建立這些 `Line2D`：

- **原型**：property cycle 的每個項目（顏色等）由 plot 自己的程式碼（`_process_plot_var_args._make_line`）各建立一條線，
  作為取用該項目之線條的原型；cycle 前進的方式、錯誤與警告都與逐條建立相同。第 *j* 條線取 cycle 的第 `j % L` 項，
  在 Rust 批次（`_mplrs.ArtistBatch` 的 `lines` slot，延後建立的箱形圖已在使用）中是 slot `j % L` 的第 `j // L` 條，
  因此線條在 Axes 子物件中的順序仍是欄的順序。最後一輪不完整的 cycle（不足 *L* 條）照常立即建立。
- **資料範圍**：`_path.lines_data_limits`（`src/python/pathmod.rs`）依序合併每條線的範圍，與逐條呼叫
  `Bbox.update_from_path` 相同（Python `min`／`max` 在相等時保留先出現的值）。只有 `0.0` 與 `-0.0` 同時是極值、
  結果會依 NumPy 的比較而定時，回傳 None，改為逐條以 NumPy 更新。
- **`relim`**：依子物件的順序處理；尚未建立的線條由陣列一次更新範圍（全部為有限值，且為 0 的極值中沒有 `-0.0`），
  否則建立線條後逐條更新，與 Matplotlib 相同。
- **回傳值**是 `_PendingList`：`len()` 不會建立線條；索引、迭代等讀取時一次建立全部，之後讀到的都是同一批物件。
  `ax.lines[i]`、`ax.get_children()` 等讀取全部子物件時也會建立它們。
- 建立出來的是一般的、可獨立修改的 `Line2D`，各有自己的 Rust handle 與資料副本（之後修改原本的 NumPy 陣列不影響線條，
  與 Matplotlib 相同）。修改或移除任一條線後，該次呼叫改為逐一繪製各線條自己的 handle。
- 不能延後時沿用原本的逐條建立：少於 32 條或超過 1,000 點、每條線各自的標籤（list）、`data=`、多組參數、
  非 NumPy 數值陣列（list、masked array、bool、日期等有單位的資料）、`drawstyle`、`markevery`、`picker`、
  `animated`、`rasterized` 等不在白名單內的參數、非 `transData` 的 transform、未裁切在 Axes 內（`clip_on=False`）、
  非直角座標的 Axes、替換了 `add_line` 等方法或 `Line2D` 的建構。`MPLRS_LAZY=0` 可停用延後建立。

超過 1,000 點時立即建立，是因為 Agg renderer 會把連續的各條線一起點陣化，Rust 批次則會逐條繪製
（`src/mpl/batch.rs` 的 `layer_plans`）；這個長度也是 Matplotlib `Line2D` 開始做 subslice 最佳化的長度。

### 2. 圖例的最佳位置不再建立尚未建立的物件

`loc="best"`（預設）要計算每個候選位置與 Axes 內所有線條、patch、文字的重疊。原本這會讀取 `Axes._children`，
因而建立所有延後建立的長條、箱形圖元件與線條，再對每個物件各自轉換座標。

- **長條**：尚未建立的長條直接提供邊界陣列；同一個 transform 的所有 `Rectangle`（已建立的與尚未建立的）
  以一次呼叫轉換，數值與逐一轉換相同。`BarContainer` 的圖例項目改為複製第一根長條的替身樣式，不再建立全部長條。
  帶 hatch 的長條也可以延後建立了（原本 hatch 陣列不被視為單一樣式）。
- **線條**：`plot` 與箱形圖尚未建立的線條，以一次呼叫轉換整批的點，交給 Rust 的 `legend_badness` 時是
  `(頂點, m)` 區塊：每條 *m* 點，或以偏移量列表切分長度不同的線（箱形圖的 fliers，包含沒有 flier 的空線）。
  Rust 端切成與逐條 `Path` 相同的路徑，結果與逐條計算相同。
- 只在 transform 逐點獨立處理時使用（仿射，以及 log、symlog、logit、asinh 等 scale 的 transform）；
  `FuncScale` 等其他 transform 仍建立物件、逐一轉換，與 Matplotlib 的程式碼相同。

### 3. 只給標籤的圖例

`ax.legend(["a", "b"])`（或 `labels=`）依子物件的順序取前幾個 handle。原本只建立有標籤可顯示的延後建立物件，
因此會跳過尚未建立的箱形圖元件（自 0.0.6 起）與本次的線條，取到錯誤的 handle 或沒有 handle。
現在只有自動找出 handle 與標籤的情況（`ax.legend()`、`get_legend_handles_labels()`）才略過它們；
只給標籤時會建立全部物件，與 Matplotlib 取到相同的 handle。

## 量測結果

- [`tests/bench/lazy_lines.py`](../../tests/bench/lazy_lines.py)：8 × 6 英吋、100 dpi 的圖，資料以固定 seed（20261215）產生。
  每個實作各跑 5 輪全新 Python 行程，每輪交替執行順序，表中為中位數（秒）。
- `build`：`plt.subplots()` 加上繪圖呼叫與 `ax.legend()`；`draw`：第一次 `canvas.draw()`（圖例的最佳位置在此計算）。
- `70a5e94` 的 Python 層搭配本分支建置的擴充模組（新增與修改的 Rust 函式不影響它的流程）；
  `MPLRS_LAZY=0` 為本次程式碼停用延後建立。
- 環境：CPython 3.13.18、NumPy 2.3.5、Linux x86_64、Intel(R) Xeon(R) Processor @ 2.30GHz、4 vCPU、`MPLRS_THREADS=4`。
  原始數據與每輪時間見 [`lazy-lines-legend.json`](lazy-lines-legend.json)。**6 個案例四者的畫布全部逐像素一致。**

| 工作負載 | Matplotlib | `70a5e94` | `MPLRS_LAZY=0` | 本次 | 建圖：`70a5e94` → 本次 | 繪製：`70a5e94` → 本次 | 已建立的 artists（Matplotlib／本次） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plot，2,000 條 × 100 點 | 0.586 | 0.378 | 0.359 | **0.161** | 0.301 → 0.096（3.14×） | 0.076 → 0.071（1.07×） | 2,000／0 |
| plot，2,000 條 × 100 點，單一顏色 | 0.569 | 0.385 | 0.365 | **0.154** | 0.303 → 0.088（3.45×） | 0.078 → 0.069（1.14×） | 2,000／0 |
| plot，500 條＋1 條有標籤的線，圖例 `loc="best"` | 0.216 | 0.168 | 0.176 | **0.120** | 0.128 → 0.086（1.50×） | 0.040 → 0.036（1.10×） | 501／1 |
| bar，20,000 根，圖例 `loc="best"` | 8.595 | 0.548 | 0.198 | **0.098** | 0.140 → 0.084（1.66×） | 0.407 → 0.014（29.95×） | 20,000／0 |
| bar，3 次 × 5,000 根，圖例 `loc="best"` | 6.154 | 0.459 | 0.190 | **0.099** | 0.165 → 0.086（1.91×） | 0.293 → 0.013（23.27×） | 15,000／0 |
| boxplot，1,000 箱＋1 條有標籤的線，圖例 `loc="best"` | 2.920 | 0.305 | 0.317 | **0.116** | 0.098 → 0.083（1.18×） | 0.216 → 0.033（6.46×） | 7,001／1 |

- **plot**：建圖快 3.1～3.5 倍，2,000 個 `Line2D` 與 Rust handle 都不再建立；繪製本來就是整批進行，時間相近。
  建圖剩下的時間主要是 `plt.subplots()` 本身（全新行程的第一張圖約 0.07～0.09 秒），`ax.plot` 只佔約 0.017 秒。
- **bar 加圖例**：`70a5e94` 的長條雖已延後建立，圖例卻會建立全部長條（圖例項目讀取第一根長條、最佳位置讀取全部子物件），
  最佳位置再逐一轉換 20,000 個框，所以繪製要 0.41 秒；現在一根長條也不建立，繪製快 30 倍。
  `MPLRS_LAZY=0`（長條立即建立）也從 0.548 降到 0.198 秒：同一 transform 的框以一次呼叫轉換。
- **boxplot 加圖例**：7,000 個元件（含長度不一的 fliers）都不再為了圖例建立，繪製快 6.5 倍。
- 本次與 `MPLRS_LAZY=0` 的差距，就是延後建立省下的時間；`70a5e94` 與 `MPLRS_LAZY=0` 在 plot 案例的差異在量測誤差內。

## 限制

- **必須完整裁切在 Axes 內**（此限制已在下一輪解除：物件由 Axes 的裁切框裁切即可延後建立，版面計算只建立可能
  改變結果的物件，見[後續報告](scatter-pie-fill-labels.md)）：延後建立的長條、箱形圖元件與線條，在建立時必須通過 Matplotlib 的
  `_fully_clipped_to_axes()`（裁切框與 Axes 的框**完全相等**），tight bbox 等版面計算才能略過它們而不必建立。
  兩個框以不同的運算得出，浮點捨入使它們在部分圖大小與 dpi 下相差一點點：隨機抽樣 400 種圖大小（2～12 英吋），
  100 dpi 時 7.8%、72 dpi 時 10.5%、150 dpi 時 15.2% 不相等。這些圖的上述物件會像以前一樣立即建立
  （結果相同，只是沒有加速）；預設的 6.4 × 4.8 英吋、100 dpi 不受影響。
- **長線條**：超過 1,000 點的線立即建立（見上）。少於 32 條的呼叫也立即建立，物件少時延後建立沒有好處。
- **讀取時建立**：讀取回傳的 list、`ax.lines[i]`、`ax.get_children()`、只給標籤的圖例、`FuncScale` 上的最佳位置圖例等，
  會一次建立整批線條。它們由原型複製而成（Rust 的 `clone_instances`），2,000 條約 0.01 秒，遠比 plot 逐條建立快；
  只建立而不修改時仍整批繪製。
- **有標籤的線**：`plot(Y, label="walk")` 時每條線都有圖例項目，`ax.legend()` 會建立全部線條，與 Matplotlib 相同。

## 驗證

- `tests/unit/test_plot_lazy.py`：24 種情境（只有 y、x 與 y、格式字串、marker、單一顏色、整數與 float32、2D x、
  NaN 與 inf、正負零、自訂 property cycle、虛線與 gapcolor、對數軸、zorder、兩次呼叫、在其他線之後、單點線、
  1,000 點長線、不可見、`relim`、最佳位置圖例、有標籤的線、只給標籤的圖例）的畫布、資料範圍（到零的正負號）、view limits 與
  property cycle 的位置，延後建立、`MPLRS_LAZY=0` 與 Matplotlib 三者相同；以及建立出的線條與屬性、標籤與 cycle、
  資料範圍與 `relim` 的特殊情況、修改與移除、`clear`、tight bbox 與不同 dpi 存檔、不會建立線條的流程、SVG／PDF／EPS
  位元組相同、不能延後的 25 種情況（包含在類別或物件上替換 `add_line`、`_make_line` 等方法）。
- `tests/unit/test_fast_paths.py`：六種 scale 上，`_auto_legend_data` 的框與路徑與 Matplotlib 逐一處理子物件的結果
  逐位元相同，而且除了 `FuncScale` 不建立任何物件；`legend_badness` 的線條區塊（等長與以偏移量切分，含空線）與逐條
  `Path` 的結果相同，格式錯誤時回報 `ValueError`；新增的「大量線條」與「對數軸上的箱形圖」圖例情境與 Matplotlib 相同。
- `tests/unit/test_boxplot_lazy.py`：只給標籤的圖例與 Matplotlib 相同。
- `scripts/test_rust.sh` 與完整的 `scripts/ci_test.sh` 通過，`tests/compare` 59 個案例全部相同。

## 重現

```bash
# 基礎版本：commit 70a5e94 的 python 目錄（含已建置的擴充模組）
python tests/bench/lazy_lines.py --rounds 5 --base-source /path/to/70a5e94/python --output tests/output/lazy-lines
```
