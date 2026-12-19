# 第一張圖的時間

**在全新的 Python 行程中，從匯入 matplotlib-rs 到第一張三點折線圖繪製完成，中位數由 210.4 毫秒降到 177.3 毫秒（−33.1 毫秒，−15.7%）。** 同一台機器上的 Matplotlib 3.11.2 為 415.6 毫秒。三者畫出的 RGBA 畫布相同。

這次只改 Python 程式碼，Rust 核心沒有變動：

- 第一張圖用不到的模組，改到第一次使用時才匯入。畫完第一張圖並存成 PNG 後，`sys.modules` 裡的模組由 387 個減為 314 個；
- 定義 Artist 類別時，整理說明文字與建立 `set()` 簽名的工作變少。

模組的屬性與 Matplotlib 相同，見[相容性](#相容性)。

量測對象為本次程式碼，對照 commit `69a95d9`（本次修改的前一個 commit，使用它自己建置的擴充模組）與 Matplotlib 3.11.2。

## 結果

- 環境：4 vCPU Intel Xeon 2.10GHz 的 VM（Linux x86_64）、CPython 3.13.18、NumPy 2.3.5、Agg 後端、預設 rc 設定，字型快取已建立。
- 三個版本各啟動 50 個全新行程，每一輪交替版本的順序。
- 每個行程的 RGBA 畫布 SHA-256 都相同（`92c16813f158…`）。

### 各階段（中位數／第 95 百分位，毫秒）

| 階段 | Matplotlib 3.11.2 | 69a95d9 | 本次 |
| --- | ---: | ---: | ---: |
| 匯入套件 | 161.33／210.24 | 1.65／2.16 | **1.61／2.25** |
| 從匯入到確認 Agg 後端 | 364.37／453.49 | 1.76／2.31 | **1.72／2.40** |
| 接著第一次 `plt.subplots()` | 8.45／10.67 | 202.03／234.48 | **169.55／198.73** |
| `ax.plot()` 加第一次 `canvas.draw()` | 40.76／54.27 | 6.40／7.54 | **5.93／7.35** |
| 從匯入到第一次繪製完成 | 415.56／511.46 | 210.37／243.50 | **177.29／207.14** |

- 前兩列的計時範圍重疊。總時間是各行程整段經過時間的中位數，不等於各列中位數相加。
- matplotlib-rs 的「匯入套件」包含載入 Rust 核心，Matplotlib 只有 `import matplotlib`。之後兩者都指定 Agg、匯入 pyplot 並確認後端，見[方法](#方法)。
- matplotlib-rs 匯入時只載入 Rust 核心，NumPy、設定與繪圖模組到第一次使用時才載入，所以大部分時間落在第一次 `plt.subplots()`。Matplotlib 則在匯入時就載入這些模組。

### 各步驟（中位數，毫秒）

為了看出時間花在哪裡，另一組量測依序強制載入每個延後的部分，再建圖與繪圖，每一步各自計時。兩個版本各 21 個全新行程。計時方式與上表不同，總時間也略有差異。

| 步驟 | 69a95d9 | 本次 |
| --- | ---: | ---: |
| 匯入 matplotlib-rs、指定 Agg、匯入 pyplot | 2.3 | 2.1 |
| 匯入 NumPy | 59.5 | 59.4 |
| 載入設定（`rcParams`）及其模組 | 51.8 | **31.1** |
| 載入 pyplot 的實作（圖表、座標軸與繪圖模組） | 91.6 | **67.2** |
| 載入 Agg 後端 | 0.5 | 0.6 |
| `plt.subplots()` | 7.3 | 11.2 |
| `ax.plot()` | 0.8 | 0.8 |
| `canvas.draw()` | 5.7 | 5.2 |
| 合計 | 218.6 | **180.2** |
| 其中的垃圾回收（另外量測） | 20.3 | 18.7 |

- `plt.subplots()` 多出的約 4 毫秒是一次第 1 代垃圾回收。前面配置的物件變少，這次回收就從載入模組時移到建圖時。整張圖的回收時間反而變少。
- 剩下的時間主要是匯入 NumPy（Matplotlib 也需要）、設定與繪圖模組本身，以及垃圾回收，見[沒有延後的部分](#沒有延後的部分)。

## 改了什麼

### 1. 延後匯入第一張圖用不到的模組

Matplotlib 的模組在開頭匯入的一些模組，第一張圖用不到，匯入卻要花時間。現在改在用到的函式裡才匯入：

| 模組 | 原本由誰匯入 | 現在何時匯入 |
| --- | --- | --- |
| `difflib` | `_api` | 錯誤訊息要列出相近的名稱時 |
| `gzip`、`shlex` | `cbook` | 開啟 `.gz` 檔、記錄外部程式的命令列時 |
| `subprocess` | `matplotlib`、`cbook`、`font_manager` | 執行外部程式時 |
| `locale` | `matplotlib`、`ticker` | 開啟 `axes.formatter.use_locale`（或 `useLocale=True`）時 |
| `pprint` | `matplotlib` | 顯示 `rcParams` 時 |
| `shutil`、`tempfile` | `matplotlib` | 設定或快取目錄無法寫入，改用暫存目錄時 |
| `packaging.version` | `matplotlib` | 解析版本字串時 |
| `plistlib` | `font_manager` | 在 macOS 上搜尋系統字型時 |
| `socket` | `backend_bases` | 互動式後端讓 Ctrl+C 中斷事件迴圈時 |
| `uuid` | `backend_tools` | 工具管理器切換格線時 |
| `importlib.resources` | `style` | 以「套件.樣式」的名稱套用樣式時 |
| `numpy.ma` | `contour`、`quiver`、`colorizer`、`units` | 第一次用到遮罩陣列時 |
| `matplotlib.dates` 與 dateutil | `axes` | 第一次轉換日期時（見[下一項](#2-日期的單位轉換器)） |

- 模組的屬性不變。`matplotlib.subprocess`、`matplotlib.cbook.gzip`、`matplotlib.ticker.locale`、`matplotlib.contour.ma` 等名稱會在第一次讀取時匯入並傳回該模組，`dir()` 也照常列出。這由新的 `_api.deferred_imports` 提供，`matplotlib.parse_version` 也一樣。
- 判斷資料是否為遮罩陣列，或是否為 `np.ma.masked` 時，不再為此匯入 `numpy.ma`。`numpy.ma` 尚未匯入時，不可能有這兩種值（`cbook._is_masked_array`、`cbook._masked_constant`）。

### 2. 日期的單位轉換器

Matplotlib 匯入 `matplotlib.axes` 時會一併匯入 `matplotlib.dates`，為 `datetime.date`、`datetime.datetime` 與 `np.datetime64` 登錄單位轉換器。`matplotlib.dates` 又會匯入 dateutil，本套件內附的 dateutil 共 15 個模組。

現在這個轉換器（`_SwitchableDateConverter`）放在一個只依賴 `units` 的小模組裡。匯入 `axes` 時照樣登錄，真的要轉換日期時才匯入 `matplotlib.dates`。

- `units.registry` 裡仍是同一個轉換器物件，三種日期型別共用。它的類別仍屬於 `matplotlib.dates`（`__module__` 與序列化），也能從 `matplotlib.dates._SwitchableDateConverter` 取得。
- PDF 與 SVG 後端原本只為了 `UTC` 匯入 `matplotlib.dates`，現在直接使用 `datetime.timezone.utc`，也就是 `matplotlib.dates.UTC` 本身。
- 匯入 pyplot 後，Matplotlib 的 `matplotlib.dates` 屬性已經存在。本套件會在第一次讀取這個屬性時匯入該模組。

### 3. 整理說明文字（Python 3.13 以上）

Matplotlib 匯入時會用 `inspect.cleandoc` 整理大量函式的說明文字，再代入參數說明（`_docstring.interpd`、`_preprocess_data` 與 pyplot 的說明）。Python 3.13 起，編譯器已經去掉 docstring 的共同縮排，這時 `cleandoc` 大多只需要去掉開頭與結尾的空行。

新的 `_docstring.cleandoc` 會先檢查三個條件：沒有 Tab、第一行之後有不縮排的行、第一行開頭只有空格。都符合時，直接去掉第一行開頭的空格與頭尾的空行，否則交給 `inspect.cleandoc`。

- 本套件 3,847 個 docstring 的結果與 `inspect.cleandoc` 逐一相同，其中 2,699 個符合上述條件。另以 30 萬個隨機字串比對 Python 3.13 的 `inspect.cleandoc`，也比對 3.12 以前的規則（第一行開頭的所有空白字元都去掉），結果都相同。
- Python 3.12 以前，docstring 保留縮排，多半不符合上述條件，結果與原本相同。
- 在單一行程中插入計時，第一張圖整理說明文字的時間約由 8–10 毫秒降到 1.4 毫秒。

### 4. `set()` 的簽名

Matplotlib 定義每個 Artist 類別時，會為它的 `set()` 建立列出所有屬性的簽名，每個屬性一個 `inspect.Parameter`。不同類別同名屬性的參數完全相同，而且 `Parameter` 不可變，現在依屬性名稱快取共用。第一張圖建立這些簽名的時間約由 5.5–7 毫秒降到 2.4 毫秒。

### 5. 屬性說明快取

Matplotlib 定義 Artist 類別時，會用 `ArtistInspector` 檢查所有 setter，產生 `set()` 的屬性清單與說明。本套件類別的結果是固定的，所以預先存在 `_doc_cache.py` 裡，由 `tools/gen_doc_cache.py` 產生。

- 快取原本缺少 `Tick`、`XTick`、`YTick`，每次第一張圖都要在執行時產生這三個類別的資料。現在已補上，其他 124 個類別的內容不變。
- pyplot 與投影改為延後載入後，產生快取的工具匯入的模組變少，重新產生時會漏掉 14 個類別。工具現在會明確載入這些模組。
- `tests/unit/test_doc_cache.py` 除了檢查快取是否過時，也會在任何找得到的 Artist 類別沒有快取時失敗。

### 6. 其他

- `patches` 的樣式類別（`BoxStyle`、`ConnectionStyle`、`ArrowStyle`）建立時，說明用的樣式表格原本產生兩次，現在只產生一次。

## 相容性

- 公開 API 與模組屬性不變。延後匯入的模組名稱在第一次讀取時匯入，`dir()` 照常列出，不存在的名稱照樣引發 `AttributeError`。
- [啟動測試](../../tests/unit/test_startup.py)在全新行程中確認以下各點：
  - 第一張圖（含存成 PNG）不載入上表的任何模組；
  - 每個延後的屬性都傳回該模組；
  - 日期轉換器的型別、共用方式與序列化和 Matplotlib 相同；
  - `AutoDateFormatter` 與 `ConciseDateFormatter` 的日期圖照常運作。
- 完整 CI 通過，包括單元、底層差異與模型測試。與 Matplotlib 3.11.2 比對的 74 項繪圖案例全部相同。
- Matplotlib 3.11.2 官方 gallery 的 581 個範例中，534 個與 Matplotlib 相同，32 個略過，15 個有差異。有差異的清單與改動前完全相同。

## 沒有延後的部分

- NumPy：繪圖一定需要，匯入約 59 毫秒，Matplotlib 也一樣。
- `json`：讀取字型快取時需要。
- `decimal`：與 Matplotlib 相同，`units` 匯入時就為 `Decimal` 登錄轉換器。
  - Python 沒有 C 版本的 `_decimal` 時（例如沒有連結 libmpdec 而建置的 CPython），`decimal` 是純 Python 的版本，匯入時也匯入 `locale`，約多 7 毫秒。Matplotlib 也一樣。
- `matplotlib.widgets`（約 1.5–1.9 毫秒）：`backend_bases` 用到其中的 `LockDraw`，pyplot 也匯出 `Button`、`Slider`、`Widget`。延後匯入會改變 `from matplotlib.pyplot import *` 的結果。
- `matplotlib.axis`：與 Matplotlib 相同，匯入時用 `ArtistInspector` 檢查 `Line2D` 的屬性，約 1.5 毫秒。
- 垃圾回收：第一張圖約 19 毫秒。試過在載入期間暫停回收，只省約 4 毫秒，又會改變應用程式的回收時機，所以沒有採用。

## 方法

計時程式為 [`tests/bench/startup.py`](../../tests/bench/startup.py)。每輪啟動新的 Python 行程，用 `time.perf_counter_ns()` 計時，未計入 Python 解譯器本身的啟動。新增的 `--matplotlib` 選項以相同步驟量測已安裝的 Matplotlib，並記錄它的畫布是否與本套件相同。

```bash
sh scripts/dev_build.sh --locked
python tests/bench/startup.py --rounds 50 --baseline /path/to/69a95d9/python --matplotlib
```

`--baseline` 指向另一份已編譯的原始碼，這裡是 `69a95d9` 的 `python/` 目錄與它自己建置的擴充模組。各步驟的時間另外量測。沒有清除作業系統的檔案快取。這些數字反映本機試跑結果，實際時間會受檔案系統、快取與硬體影響。

[量測數據](first-plot.json) · [重跑步驟](../../tests/bench/README.md) · [啟動測試](../../tests/unit/test_startup.py) · [說明快取測試](../../tests/unit/test_doc_cache.py)
