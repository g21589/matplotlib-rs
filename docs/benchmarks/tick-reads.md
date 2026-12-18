# 刻度的讀取

[上一份報告](titles-mono-text.md)留下一項與 Matplotlib 的差異：本專案的 `Axis.get_ticks_position()`、`get_major_ticks(n)` 與 `get_minor_ticks(n)` 會先套用待處理的自動縮放，Matplotlib 不會。

現在這些讀取與 **Matplotlib 3.11.2** 相同，既不套用自動縮放，也不移動刻度或改標籤。比對時另外找到並修正兩項：

- 由 Rust 核心繪製之後，先前取得的刻度物件位置會更新，標籤文字與位置卻仍是舊的；
- 改變座標尺度（`set_xscale` 等）會換掉所有刻度，先前取得的刻度物件之後不再更新。

例外見[剩下的差異](#剩下的差異)。

量測對象為本次程式碼，對照 commit `4ed2d94`（PR #28 合併後，使用它自己建置的擴充模組）與 Matplotlib 3.11.2。

## 結果

- 環境：4 vCPU Intel Xeon 2.30GHz 的 VM（Linux x86_64）、CPython 3.13.18、NumPy 2.3.5，專案 rc（`tests/mplrc`，`text.hinting: no_hinting`）。
- 每個數字是 9 輪全新行程的中位數，每一輪交替三個版本的順序。
- 本次的畫布與讀到的刻度標籤，在每一輪都與 Matplotlib 相同。`4ed2d94` 的畫布也相同，但 `held_ticks` 讀到的標籤不同（見[第 2 項](#2-刻度物件就是繪製時更新的物件)）。
- 每輪的時間、畫布與讀取結果的 SHA-256 見 [`tick-reads.json`](tick-reads.json)。

### 工作／全部時間（`tests/bench/tick_reads.py`，毫秒）

| 工作負載 | Matplotlib | 4ed2d94 | 本次 | 本次對 4ed2d94 |
| --- | ---: | ---: | ---: | ---: |
| `many_ticks` | 12,997.4／20,574.3 | 2,710.1／3,854.1 | **1,376.7／2,183.3** | 2.0×／1.8× |
| `grid_layout` | 184.4／388.7 | 225.7／363.6 | **163.5／305.1** | 1.4×／1.2× |
| `tick_reads` | 8.9／33.7 | 1,680.3／1,758.0 | **54.7／137.4** | 31×／13× |
| `held_ticks` | 270.0／299.6 | 32.6／111.9 | **32.8／111.0** | 1.0×／1.0× |

- 工作負載：
  - `many_ticks`：30 × 4 英吋的圖，5,400 個有標籤的 x 刻度（`set_xticks` 加標籤）；工作是 `tight_layout()` 與 `savefig(bbox_inches="tight")` 存成 PNG；
  - `grid_layout`：4 × 4 個 Axes，各有一條線、標題與軸標籤；工作是 `tight_layout()`；
  - `tick_reads`：一個有一條線的 Axes；工作是在首次繪製前，2,000 次讀取兩個軸的 `get_ticks_position()`、`majorTicks`、`get_major_ticks(5)` 與 `get_tick_padding()`；
  - `held_ticks`：一個 Axes，先取得兩個軸的主刻度；工作是移動 x 範圍 20 次，每次繪製後讀取這些刻度的標籤。
- 全部時間包括建圖、工作與之後的一次繪製。
  - `many_ticks` 的建圖也變快：`set_xticks` 加標籤從 1,019.9 降到 723.9 ms（Matplotlib 1,974.6 ms）。
  - `tick_reads` 的全部時間比 Matplotlib 長：本專案在全新行程中第一次建圖約 75 ms，包括延後的匯入。讀取本身每次約 5 µs，Matplotlib 不到 1 µs，`4ed2d94` 約 170 µs。

### 單一操作（微秒）

每種操作量 7 批，每批用一個新的、已繪製的 Axes 連續呼叫 1,000 或 2,000 次，取每批平均的中位數。

| 操作 | Matplotlib | 4ed2d94 | 本次 |
| --- | ---: | ---: | ---: |
| `xaxis.get_ticks_position()` | 0.7 | 120 | **9.6** |
| `xaxis.majorTicks` | 0.04 | 109 | **1.4** |
| `xaxis.get_major_ticks(5)` | 0.13 | 110 | **1.6** |
| `xaxis.get_tick_padding()` | 0.4 | 336 | **3.5** |
| `xaxis.get_major_ticks()` | 66 | 110 | **76** |
| `xaxis.get_ticklabels()` | 241 | 32 | **33** |
| `xaxis.get_gridlines()` | 67 | 36 | **116** |

`get_gridlines()` 變慢的原因見[第 3 項](#3-讀取變快)最後一點。持有刻度時每次繪製的代價見[第 2 項](#2-刻度物件就是繪製時更新的物件)。這些讀取之後又再變快，見[刻度讀取剩下的成本](tick-reads-cache.md)。

### 其他基準

以 5 輪量測，本次與 `4ed2d94` 的差距都在雜訊之內，畫布都與 Matplotlib 相同。唯一的例外是 constrained layout，`constrained_boxplot` 從 0.551 降到 0.354 秒：

- [`titles_text.py`](../../tests/bench/titles_text.py) 的五種工作負載；
- [`labels_layout.py`](../../tests/bench/labels_layout.py) 的五種工作負載。

## 做了什麼

### 1. 讀取刻度不再更新刻度

Matplotlib 的 `Axis.majorTicks` 與 `minorTicks` 是第一次使用時才建立的清單，裡面只有一個刻度：

- `get_major_ticks(n)` 把清單加長到 n 個刻度（新刻度從第一個刻度複製屬性），不移動刻度、不設定標籤；
- `get_ticks_position()` 與 `get_tick_padding()` 只看清單的第一個刻度；
- 這些都不讀 view limits，所以不會套用待處理的自動縮放。

只有 `_update_ticks` 會依 locator 與 formatter 移動刻度、設定標籤。繪製、tight bbox 與 `get_ticklabels()` 都會呼叫它。locator 讀 view limits 時才套用自動縮放。

本專案原本每次讀取刻度清單，都先在 Rust 核心套用自動縮放並更新全部刻度。現在：

- Rust 核心把讀取與更新分開：讀取（`tick_list`）只建立或加長清單，更新（`update_ticks`）才移動刻度、設定標籤。
- 新的刻度在第一次更新前與 Matplotlib 相同：位置是整數 0，標籤是空字串，格線有兩個點。
- `get_ticks_position()`、`get_tick_padding()`、`majorTicks`、`minorTicks`、`get_major_ticks(n)` 與 `get_minor_ticks(n)` 不套用自動縮放，所以也不會發出 `xlim_changed` 或 `ylim_changed`。
- 需要刻度位置的讀取與 Matplotlib 一樣會套用，例如不給數量的 `get_major_ticks()`、`get_gridlines()`、`get_ticklabels()` 與 `get_ticklocs()`。
- `_update_ticks` 改成 Matplotlib 3.11.2 的結構：
  - 看不見的刻度群組與 `NullLocator` 的群組不更新；
  - Python 端的 locator 與 formatter 照常執行，因為它們會讀 view limits、記住 offset；
  - 移動刻度與設定標籤一次交給 Rust 核心。
- `set_ticklabels` 與 Matplotlib 一樣每次都先移動刻度，再設定文字與屬性。移動由 Rust 核心一次完成。

### 2. 刻度物件就是繪製時更新的物件

在 Matplotlib 中，先前取得的刻度物件就是繪製時更新的物件，所以會跟著每次繪製改變位置與標籤。本專案的刻度在 Rust 核心，Python 端是它們的檢視（view）：

- **繪製後的標籤。** 原本由 Rust 核心繪製（例如 `fig.canvas.draw()`）之後，先前取得的刻度的 `get_loc()` 會更新，標籤的文字與位置仍是舊的。例如縮放後重繪，`get_loc()` 已是 20，標籤卻仍是 `0`。
  - 現在 Rust 核心每次移動刻度或改標籤時把計數加一。
  - Python 端在繪製後、讀取刻度清單時與更新刻度時比對計數，有變動才重新讀取標籤。
  - 代價是刻度有變動的繪製之後，每個已取得的標籤多一次 Rust 呼叫，有變的標籤再讀一次狀態。持有 8 個 x 刻度（16 個標籤）時，每次這樣的繪製多約 0.2 ms（原本約 1.1 到 1.5 ms）。
  - 刻度線與格線本來就在使用時讀取。
- **同一個 list。** `majorTicks` 與 `minorTicks` 在刻度重設之前都是同一個 list，刻度增加時它跟著加長。重設刻度的有 `reset_ticks()`、`set_tick_params(reset=True)`、`cla()` 與 `Spine.set_position()`。重設前的刻度物件保留原本的位置與標籤。
- **座標尺度。** 改變座標尺度（`set_xscale` 等）不再重設刻度，與 Matplotlib 相同。
  - 原本 Rust 核心會換一批新的刻度：先前取得的刻度物件不再是軸上的刻度，標籤不再更新，`majorTicks[0]` 也換成新物件。
  - 刻度的座標轉換在繪製時才依座標尺度計算，所以不必重設。
- **使用者移動的刻度。** 以 `tick.update_position(loc)` 移動的刻度，繪製後回到 locator 給的位置，與 Matplotlib 相同。

### 3. 讀取變快

原本每次讀取刻度清單，都要在 Rust 核心更新全部刻度，並計算每個刻度 5 個元件狀態的雜湊，以判斷 Python 端的檢視能不能沿用。5,400 個刻度時，每次讀取約 70 ms。現在：

- 讀取只比對是哪些刻度（刻度的元件在建立後不會替換）。5,400 個刻度時約 20 µs。
- 標籤是否要重新讀取，改由第 2 項的計數判斷。
- tight layout、constrained layout 與 `bbox_inches="tight"` 會呼叫 `Spine.get_window_extent()`，它每次都讀 `majorTicks` 與 `minorTicks`。`many_ticks` 的版面配置與存檔因此快了將近一倍。
- `get_gridlines()`、`get_majorticklines()` 與 `get_minorticklines()` 改用 Matplotlib 的寫法：先以 Python 端的 locator 計算刻度數，所以與 Matplotlib 一樣會套用自動縮放，再取各刻度的線。一個 Axes 的 `get_gridlines()` 因此從約 36 µs 變成約 116 µs（Matplotlib 約 67 µs）。

## 剩下的差異

- **刻度位置與座標的型別。** 數值都相同，但型別有時不同：
  - Matplotlib 的刻度位置是 locator 給的值，例如類別軸是 `int`，`set_xticks([1, 2, 3])` 是 `np.int64`，其他多半是 `np.float64`。本專案在 Python 端的 `_update_ticks`（例如 tight bbox）之後與 Matplotlib 相同；只由 Rust 核心繪製或 `get_ticklabels()` 更新的刻度，`Tick.get_loc()` 一律是 `np.float64`。
  - 刻度標籤的座標與刻度線、格線的資料，Matplotlib 有時是整數 `0`／`1` 或 `np.int64`，本專案一律是 float。[上一份報告](titles-mono-text.md#剩下的差異)已記錄。
- **`tick_params(color=...)` 之後刻度線的顏色。** Matplotlib 的 `tick1line.get_color()` 回傳設定的值（例如 `'r'`），本專案回傳 RGBA tuple。畫出來的顏色相同。這是原本就有的差異，這次沒有處理。

## 驗證

- **與 Matplotlib 3.11.2 比較：**
  - 20 個讀取情境，比較兩個軸是否待自動縮放、範圍、刻度位置與標籤。情境包括全新的圖、加資料或縮放之後、`tick_params`、`set_xticks` 的傳回值與 `get_children()`。
  - 35 個持有刻度的情境，比較之後的刻度。情境包括跨越繪製、`cla`、重設、`set_ticklabels`、使用者的 `update_position`、類別軸、日期軸、對數軸的次刻度、雙軸、tight layout、`Spine.get_window_extent`，以及 `majorTicks` 是否同一個 list、是否加長。
  - 除了上一節的型別與顏色表示法，以上全部相同。
  - 10 個改變座標尺度的情境（log、symlog、logit、asinh、function、雙軸，以及改尺度後再 `tick_params`），畫布逐像素相同，刻度位置與標籤也相同。
- **`tests/unit/test_tick_getters.py`（新增）：**
  - 10 個測試，涵蓋：
    - 不套用與會套用自動縮放的讀取；
    - `get_ticks_position()` 的值；
    - 繪製後先前取得的刻度與標籤；
    - `set_xticks` 加標籤；
    - `majorTicks` 是否同一個 list、是否加長；
    - 改變座標尺度；
    - 刻度位置的型別與 `get_tick_padding()`。
  - 同一份測試以 Matplotlib 3.11.2 執行也全部通過；以 `4ed2d94` 執行，10 個測試中 7 個失敗。
  - 14 種故意改錯的程式中，13 種被測出。例如讀取時套用自動縮放或更新刻度、繪製後不重新讀取標籤、每次給新的 list、改變座標尺度時重設刻度、`get_tick_padding()` 不看次刻度。
  - 沒測出的一種是讀取刻度清單時發現刻度已移動，就重新讀取標籤。這只在 Rust 核心繪製到一半發生例外時才用得到，作為保險保留。
- **整套測試：**
  - `scripts/test_rust.sh`：52 個通過、2 個略過；
  - 完整的 `scripts/ci_test.sh`：23 個單元測試檔，其中 unittest 共 213 個測試；
  - `tests/compare` 的 61 個案例全部相同。

## 重現

```bash
# 基礎版本：commit 4ed2d94 的 python 目錄（含已建置的擴充模組）
python tests/bench/tick_reads.py --rounds 9 --base-source /path/to/4ed2d94/python \
    --output tests/output/tick-reads
python tests/bench/titles_text.py --rounds 5 --base-source /path/to/4ed2d94/python
python tests/bench/labels_layout.py --rounds 5 --base-source /path/to/4ed2d94/python
python -m unittest tests/unit/test_tick_getters.py
```
