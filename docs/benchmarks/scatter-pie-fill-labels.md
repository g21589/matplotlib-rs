# 集合繪製、圓餅圖、小提琴圖、填色、長條標籤與版面的延後建立

0.1.2 之後剩下的改進項目：scatter 等集合的繪製、圓餅圖與小提琴圖的建圖、`fill_between`／`stackplot`、
`bar_label`，以及延後建立的線條、長條與箱形圖在部分圖大小下仍會立即建立的問題。畫布在每一個案例都與官方
**Matplotlib 3.11.2 逐像素相同**。

量測對象為本次程式碼（commit `fefc719`），對照 commit `827ff3a`（0.1.2，使用它自己建置的擴充模組）與 Matplotlib 3.11.2。

## 結果

4 vCPU Intel Xeon 2.30GHz 的 VM（Linux x86_64）、CPython 3.13.18、NumPy 2.3.5、`MPLRS_THREADS=4`，
五輪全新行程的中位數，每一輪交替三個版本的順序。每個案例的每一輪，三個版本的畫布都逐像素相同。
這台 VM 的時間有雜訊（同一版本在不同輪之間可差 10～30%）；每輪的時間與畫布的 SHA-256 見
[`scatter-pie-fill-labels.json`](scatter-pie-fill-labels.json)。

### 集合、圓餅圖、小提琴圖與填色（`tests/bench/basic_charts.py`，秒）

| 工作負載 | Matplotlib | 0.1.2 | 本次 | 對 Matplotlib | 對 0.1.2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| scatter，200,000 點（大小、顏色各異），首次繪製 | 1.757 | 0.574 | **0.446** | 3.9× | 1.3× |
| scatter，200,000 點，重繪 | 1.770 | 0.656 | **0.426** | 4.2× | 1.5× |
| pie，500 個扇形，建圖 | 0.214 | 0.087 | **0.038** | 5.6× | 2.3× |
| pie，500 個扇形，建圖＋首次繪製 | 0.235 | 0.095 | **0.044** | 5.3× | 2.2× |
| violinplot，300 組 × 2,000 筆，建圖 | 0.753 | 0.211 | **0.192** | 3.9× | 1.1× |
| violinplot，300 組 × 2,000 筆，建圖＋首次繪製 | 0.826 | 0.255 | **0.240** | 3.4× | 1.1× |
| fill_between，1,000,000 點，建圖 | 0.119 | 0.088 | **0.051** | 2.3× | 1.7× |
| fill_between，1,000,000 點，建圖＋首次繪製 | 0.223 | 0.169 | **0.122** | 1.8× | 1.4× |
| fill_between，1,000,000 點，重繪 | 0.104 | 0.076 | **0.075** | 1.4× | 1.0× |
| stackplot，8 層 × 200,000 點，建圖 | 0.139 | 0.092 | **0.077** | 1.8× | 1.2× |
| stackplot，8 層 × 200,000 點，建圖＋首次繪製 | 0.287 | 0.175 | **0.162** | 1.8× | 1.1× |
| stackplot，8 層 × 200,000 點，重繪 | 0.124 | 0.083 | **0.082** | 1.5× | 1.0× |

- scatter 的收益來自平行繪製（第 1 項），只影響繪製；pie、violinplot、fill_between 與 stackplot 的收益在建圖
  （第 2～4 項），重繪與 0.1.2 相同。

### 長條標籤與版面（`tests/bench/labels_layout.py`，建圖＋首次繪製，秒）

| 工作負載 | Matplotlib | 0.1.2 | 本次 | 對 Matplotlib | 對 0.1.2 | 已建立的物件（本次／Matplotlib） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bar_label，2,000 根長條（標在端點） | 1.637 | 0.592 | **0.521** | 3.1× | 1.1× | 4,000／4,000 |
| bar_label，2,000 根長條（置中） | 2.484 | 0.880 | **0.805** | 3.1× | 1.1× | 4,000／4,000 |
| plot 2,000 條 × 100 點＋`tight_layout` | 0.769 | 0.534 | **0.184** | 4.2× | 2.9× | 0／2,000 |
| bar 20,000 根＋`tight_layout` | 10.093 | 2.762 | **0.116** | 87× | 24× | 0／20,000 |
| boxplot 1,000 箱＋constrained layout | 3.763 | 1.205 | **0.558** | 6.7× | 2.2× | 0／7,000 |

- `bar_label` 的建圖（含 2,000 根長條本身）由 0.208 秒降到 0.115 秒；繪製約 0.4 秒，與 0.1.2 相同，
  因為 annotation 仍由 Python 繪製（見下文）。已建立的物件是 2,000 根長條與 2,000 個標籤，三個版本相同。
- 後三個案例的圖為 6.31 × 7.87 英吋、100 dpi，Axes 的裁切框比 Axes 的框小一個捨入誤差。0.1.2 在這種圖大小
  會立即建立全部線條、長條與箱形圖元件（2,000、20,000 與 7,000 個，與 Matplotlib 相同）；本次一個也不建立，
  版面計算判斷它們不可能改變結果（第 6 項）。

## 做了什麼

### 1. 平行繪製集合時，每條路徑重用 stroke 產生器與曲線緩衝

集合（scatter、`LineCollection` 等）的每條路徑都會建立一個 stroke 產生器與曲線細分器，在擴充時配置頂點緩衝、
畫完再釋放。每個點大小與顏色都不同的 scatter，繪製執行緒大部分時間花在配置器上，而且一個執行緒擴充另一個執行緒
配置的緩衝時，還要等待配置器的鎖。

現在平行繪製集合的每個 worker 各保留一個 stroke 產生器與一組曲線細分器，在路徑之間重複使用。
每條路徑都會重新設定線寬、端點、接合與 miter limit，轉換器在加入路徑頂點前也會重設其他狀態，
所以產生的頂點與新建的相同；`src/agg/stroke.rs` 的測試對曲線、折線、單點、多個子路徑與虛線逐一比對。

renderer 本身（單執行緒）的繪製仍每條路徑新建，見[沒有採用的項目](#量測後沒有採用或已到瓶頸的項目)。

### 2. 圓餅圖只在可能有極值的扇形計算弧的極值

圓餅圖的資料範圍要取每個扇形各段的端點與曲線的極值，原本對每個扇形的每條曲線都以 NumPy 的矩陣乘法與求根計算，
佔 500 個扇形的圓餅圖建圖時間的一半左右。

三次曲線的控制點在某個座標上嚴格單調時，該座標沒有極值；控制點的差距大於最大座標的 1e-6 倍時，
NumPy 的捨入也不會產生極值（導數在 [0, 1] 上遠離 0）。這種曲線只貢獻 t = 0 與 1 的點，也就是它的頂點，
逐位元相同（`-0.0` 例外，排除在外）。`_curve_paths_points`（`axes/_base.py`）對所有曲線都通過這個檢查的路徑
直接取頂點（依數值首次出現的順序），其他路徑照原本的方式計算。圓餅圖中只有位在圓的極值處的扇形需要矩陣運算。

### 3. 小提琴圖沒有分位數時略過 percentile

沒有指定分位數時，`violin_stats` 仍對每組資料呼叫 `np.percentile` 求「零個百分位數」，所花的時間與求中位數差不多，
結果是空陣列。float64 資料現在直接給 `np.empty(0)`（型別、dtype 與 shape 都相同）；其他資料仍經過 `np.percentile`。

### 4. `fill_between` 的多邊形與資料範圍由 Rust 產生

`FillBetweenPolyCollection` 原本只為了資料範圍，就把所有點堆疊成新的 (2n, 2) 陣列；每個區段的多邊形建好後，
又為了封閉而再複製一次（`Path._create_closed`）。

- `_path.fill_extents`（`src/python/pathmod.rs`）直接從三個陣列算出 `vertex_extents` 對堆疊後的點會給的範圍
  （`where` 保留全部資料時，用資料陣列本身而不複製）。與 `vertex_extents` 相同，某一欄同時有 `0.0` 與 `-0.0`
  時回傳 None，改為照原本的方式堆疊。
- `_path.fill_polygon` 一次產生沒有 step、沒有內插的區段的封閉多邊形；集合直接使用這些陣列與路徑
  （`_ClosedRegions`）。其他情況與子類別仍走 Matplotlib 的程式碼。
- 整數與 float32 資料的轉換方式與指派進 float64 陣列相同。`stackplot` 的每一層也走同樣的路徑。

### 5. `bar_label` 由第一個標籤複製其他標籤

`bar_label` 對每根長條呼叫 `Axes.annotate`：每個標籤都要經過 `Annotation` 與 `Text` 的建構（套用所有預設值與
每個關鍵字參數）、Axes 的 artist 屬性設定與 Rust 子物件的加入。同一次呼叫的標籤只有文字、位置與對齊不同，
其餘都來自相同的關鍵字參數。

現在第一個標籤照常由 `annotate` 建立，其他標籤複製它的屬性 dict，再換上 `bar_label` 迴圈為該標籤算出的值、
各自的字型屬性副本、identity transform、remove method 與 Rust handle（`axes/_bar_label.py`）。
回傳的是一般的、可獨立修改的 `Annotation`，依序加入 Axes。`bbox`、`clip_on`、`arrowprops` 等會為每個標籤
建立物件、或不在白名單內的參數，以及少於 8 根長條的呼叫，仍逐一呼叫 `annotate`。

### 6. 裁切框與 Axes 的框因捨入不相等時，仍延後建立

延後建立的線條、長條與箱形圖元件，原本只有在建立時通過 Matplotlib 的 `_fully_clipped_to_axes()`
（裁切框與 Axes 的框**完全相等**）才會延後建立。兩個框以不同的運算得出，在部分圖大小與 dpi 下相差一個捨入誤差
（隨機抽樣的圖大小中約 8～15%），這些圖會像以前一樣立即建立；Axes 在加入物件後移動時，版面計算也沒有察覺。

現在只要物件由 Axes 的裁切框裁切，不論它的範圍為何都延後建立，等版面計算需要時才比較：

- `get_default_bbox_extra_artists` 建立未完整裁切在 Axes 內的物件，回傳的清單與 Matplotlib 相同。
- `Axes.get_tightbbox` 只建立可能改變聯集的物件。物件在裁切框內，因此當裁切框的每一邊都在 Axes 的框與
  Axes patch 的框之內（或與它們相同且不為 0）時，不可能改變聯集。只要 patch 可見且參與版面（預設如此），
  聯集就包含 patch 的框，而它與裁切框逐位元相同（以 600 張 Matplotlib 圖、4 種 dpi 驗證）。
- twinx 的雙軸、隱藏的 patch、以及值為 0 的邊（`-0.0` 可能影響結果）仍會建立這些物件，與 Matplotlib 相同。

## 量測後沒有採用、或已到瓶頸的項目

- **renderer 本身的繪製也重用 stroke 產生器與曲線緩衝**：單執行緒繪製 scatter（`MPLRS_THREADS=1`）約快 3%
  （3 個全新行程，各為 5 次重繪的中位數：0.1.2 為 1359～1373 ms，重用時 1300～1352 ms），但 1,000,000 點
  `fill_between` 的重繪慢了約 10%，部分行程慢到 30%。單執行緒、各 8 個全新行程（各為 15 次重繪的中位數）的中位數：
  重用時 72.9 ms（67.8～77.8），不重用時 66.3 ms（63.4～70.9），0.1.2 為 64.7 ms；另一批 8 個行程中，重用時有 4 個為
  75.1～87.9 ms，不重用時全部在 61.6～70.2 ms。callgrind 量到每個繪製函式執行的指令數都相同；只保留這兩個欄位而不重用時
  也一樣快，所以不是資料位址，而是多邊形迴圈所在的程式碼位置改變所致（這台 VM 沒有硬體計數器可以進一步確認）。
  單執行緒的收益小，沒有採用；平行 worker 的重用（上表 4 個執行緒的 scatter 首次繪製 0.574 → 0.446 秒）不受影響。
- **以多個執行緒計算小提琴圖的密度估計**：每組資料的計算很短，喚醒 worker 的成本（每個區塊約 80 µs）超過分攤的計算，
  反而變慢，沒有採用。
- **scatter**：4 個執行緒時剩下的是逐點點陣化與混色 200,000 個大小、顏色各異的標記；原本的瓶頸是配置器的鎖，
  已由第 1 項解決。單執行緒時沒有鎖的競爭，時間與 0.1.2 相近（見上一項）。
- **大量折線（`plot` 多條線）的建圖**：剩下的主要是複製資料本身；Matplotlib 的 `set_data` 也會複製，
  不能共用呼叫者的陣列而不改變行為。
- **`stackplot`**：剩下的是 `np.cumsum`（約 5～8 ms）與第一次寫入約 51 MB 的多邊形陣列。
- **`bar_label` 的繪製**：`Annotation` 由 Python 繪製（`Annotation.draw` 覆寫了 `Text.draw`），每個標籤約 147 µs
  （Matplotlib 約 391 µs），其中 `_check_xy` 53.5 µs、`update_positions` 18.6 µs、`_get_layout` 10 µs、`Text.draw` 42.6 µs。
  改由 Rust 核心繪製 annotation 需要處理 offset points 的座標轉換、`annotation_clip`、繪製後 Python 端的狀態
  （新的 transform、`_renderer`、`stale`）以及沒有變更通知的 `Annotation.xy`，屬於另一個較大的工作，這次沒有做。

量測時找到、與這次改動無關的差異：

- `antialiased=False` 的文字與 Matplotlib 有數個像素不同：Matplotlib 以 FreeType 的單色光柵器（`RenderMode.MONO`）
  繪製字形，本專案以 50% 覆蓋率為門檻轉換反鋸齒的結果。要逐像素相同需要移植 FreeType 的單色光柵器。
  之後已移植並修正，見[標題位置與單色文字](titles-mono-text.md)。
- 由 Rust 核心繪製的文字（`ax.text`、標題、軸標籤、`fig.text`）繪製後沒有設定 `_renderer`，`Text.contains`
  因此回傳 False，設了 `picker` 的這些文字收不到 pick 事件（Matplotlib 會收到）。已修正，見
  [後續修正](#後續修正原生繪製文字的-renderer-與-pick-事件)。

## 驗證

- `tests/unit/test_lazy_layout.py`（新增）：Axes 的裁切框與 Axes 的框相等、小一個捨入誤差、大一個捨入誤差的圖大小，
  加上隱藏的 Axes patch、twinx、貼齊圖邊緣（值為 0 的邊）的 Axes，以及加入物件後移動、改變大小或以其他 dpi 存檔的 Axes：
  tight／constrained layout 與 `bbox_inches="tight"` 的畫布與 Matplotlib 逐像素相同，Axes 與 Figure 的 tight bbox
  逐位元相同，`get_default_bbox_extra_artists` 回傳的清單與 Matplotlib 相同；並檢查各情況是否建立了物件。
- `tests/unit/test_fast_paths.py`：`violin_stats` 的每個統計量（2D、長度不一、float32、整數、masked、NaN 資料，
  有無分位數）與 Matplotlib 的型別、dtype、shape 與位元組相同；`fill_between` 與 `fill_betweenx` 的路徑（頂點、
  codes、flags）、資料框與資料範圍，在 `where`、內插、step、NaN、inf、mask、整數、float32、正負零、單點與 list
  等情況下，以及 `set_data` 之後，都與 Matplotlib 相同；圓餅圖扇形、圓角框與隨機路徑由兩種點集合得到的資料範圍相同。
- `tests/unit/test_bar_label.py`（新增）：32 種 `bar_label` 設定（端點與置中、垂直與水平、反轉的軸、padding
  的純量與陣列、誤差線、NaN 與正負零、各種標籤與 `fmt`、樣式參數、`fontproperties`、path effects、
  `annotation_clip`、日期與類別軸、對數軸、兩次呼叫，以及仍逐一建立的 `bbox`、`clip_on`、`arrowprops` 與少量長條）：
  每個標籤的每個屬性都與 `annotate` 建立的相同，標籤之間共用的物件也相同，畫布與 Matplotlib 逐像素相同；
  修改個別標籤後互不影響；`fmt`、標籤文字或參數出錯時，留下的標籤與逐一建立時相同。
- `src/agg/stroke.rs`：重複使用的 stroke 產生器與曲線緩衝，對曲線、折線、單點、多個子路徑與虛線產生的頂點與新建的相同
  （每種路徑接在其他每種路徑與線條樣式之後）。
- 每項改動都以故意改錯的程式確認測試會失敗（例如 `bar_label` 的 10 種錯誤：共用字型屬性、沿用第一個標籤的對齊或
  offset、未加入 Rust 子物件、共用 transform、遺漏座標函式等，全部被測出）。
- `scripts/test_rust.sh`（46 個通過、2 個略過）與完整的 `scripts/ci_test.sh`（174 個單元測試）通過，
  `tests/compare` 59 個案例全部相同。

## 後續修正：原生繪製文字的 renderer 與 pick 事件

上面第二項差異已在同一個 PR 修正，並順帶修正一個標題位置的像素差異：

- **繪製時記錄 renderer。** Matplotlib 的 `Text.draw` 把 renderer 存在 `_renderer`（不可見或空字串的文字也一樣），
  `Text.contains`、pick 事件與 `get_window_extent()` 都會用到。現在每次原生繪製有一個編號，Rust 核心把它留在畫過的
  文字上（`ax.text`、標題、軸標籤、offset 文字、刻度標籤、`fig.text`、`suptitle`），根 Figure 保留仍有文字帶著的
  編號所對應的 renderer。只要還有文字帶著編號，renderer 就會保留，所以離開 Figure 的文字（`remove()`、`cla()`
  之後的舊標題與舊刻度標籤、`fig.clear()`）也和 Matplotlib 一樣保留原本的 renderer。從 Python 指定 `_renderer`
  （例如 `cla()` 經由 `_reset_visual_defaults` 把軸標籤的設為 None）會清除文字上的編號，以較晚的一方為準。
  編號不屬於文字的狀態，不影響重繪快取。
- **由 Python 繪製的物件拿到真正的 renderer。** annotation、圖例文字等在原生繪製中由 Python 繪製的物件，原本拿到
  只在繪製期間有效的 renderer，繪製後再量測（例如 `set_text` 之後呼叫 `get_window_extent()`）會出現
  `RuntimeError`。現在它們拿到繪製時傳入的 renderer 本身，繪製期間暫時畫在原生繪製的畫布上。
- **繪製移動的文字同步回 Python。** 每次原生繪製後，標題（`_update_title_position`）、軸標籤與 offset 文字的位置，
  以及 offset 文字的字串，都寫回 Python 物件，`get_position()`、`get_text()` 與 `contains` 因此與 Matplotlib 相同。
  每個 Axes 只需一次 Rust 呼叫，重繪約多 2 µs（1 個 Axes 約 0.2%，10×10 個 Axes 約 1.2%）。
- **`tick_top()` 的標題位置。** Rust 計算軸的 tight bbox 時，沒有排除空字串 offset 文字退化成一點的框
  （Matplotlib 3.11 的 `Bbox._is_finite()` 會排除）。刻度標籤在上方時，標題因此比 Matplotlib 高約 4 個像素。

當時尚未修正：Matplotlib 的 `_update_title_position` 也會參考雙軸（`twinx`、`twiny`）、
子 Axes（inset、`secondary_xaxis`）與 `fig.align_titles()` 對齊的 Axes。Rust 核心只看標題所在的 Axes，
因此這些情況下標題比 Matplotlib 低。之後已修正，見[標題位置與單色文字](titles-mono-text.md)。

驗證：

- `tests/unit/test_text_pick.py`（新增，9 個測試）涵蓋：
  - 繪製、存檔（PNG、SVG、其他 dpi）與 `draw_without_rendering` 之後各種文字的 `_renderer`；
  - 不會被繪製的文字：animated、隱藏的 Axes、Figure 層級的 animated；
  - `contains` 與 pick 事件，包括繪製前取得、以及繪製後被移動的刻度標籤；
  - annotation 與圖例文字；`get_window_extent()` 保留的 renderer；
  - `remove()`、`cla()`、`fig.clear()` 之後保留的 renderer；
  - 軸標籤、offset 文字與 `tick_top()` 標題的位置。

  同一份測試以 Matplotlib 3.11.2 執行也全部通過。另以 12 種故意改錯的 Python 程式與 2 種 Rust 程式，確認測試會失敗。
- 與 Matplotlib 逐項比對（專案 rc）：基本圖、各種狀態、上方刻度、subfigure、constrained layout 等情境下，
  每個文字在繪製前後的 `_renderer`、位置與字串，每隔 7 像素一點的 `contains` 格點，以及每隔 11 像素一點的
  pick 事件，全部相同。
- `tick_top()`、上方軸標籤、`labeltop`、兩側刻度、上方 offset 文字、2×2 子圖與上方 colorbar 的標題：
  畫布與 `bbox_inches="tight"` 的存檔都與 Matplotlib 逐像素相同。
- `tests/unit/test_boxplot_lazy.py`：比較延後建立與立即建立的箱形圖時，改為兩邊都先繪製。繪製會移動軸標籤，
  與 Matplotlib 相同。
- `scripts/test_rust.sh`（48 個通過、2 個略過）與完整的 `scripts/ci_test.sh`（183 個單元測試）都通過，
  `tests/compare` 的 59 個案例全部相同。

## 重現

```bash
# 基礎版本：commit 827ff3a（0.1.2）的 python 目錄（含已建置的擴充模組）
python tests/bench/basic_charts.py --rounds 5 --cases scatter pie violinplot fill_between stackplot \
    --impls mpl base rs --base-source /path/to/827ff3a/python --output tests/output/remaining
python tests/bench/labels_layout.py --rounds 5 --base-source /path/to/827ff3a/python \
    --output tests/output/labels-layout
```
