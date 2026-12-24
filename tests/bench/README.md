# 繪圖效能量測

## 大量箱形圖雙 PNG 報表

`bxp_report.py` 使用合成統計值與隨機箱色，比對可編輯的 `Axes.bxp` 圖和固定版型的
`matplotlib_rs.bxp_report.render`。兩者都會輸出有、無規格線的兩張 1600 × 400 PNG，
預設壓縮等級 6。每種方法先用另一份 120 箱資料暖機。每輪改用新的亂數種子，從已備妥的
統計值計時到兩張 PNG 編碼完成，不包括產生資料、寫檔與雜湊檢查。

在已安裝原版 0.1.3 和整合版的兩個獨立環境，可從專案根目錄執行以下指令。
兩個環境請使用相同的 NumPy、CPU 執行緒數和字型設定。

```bash
python-old -I tests/bench/bxp_report.py --boxes 100000 --repeat 5 --method axes > axes.json
python-new -I tests/bench/bxp_report.py --boxes 100000 --repeat 5 --method report --baseline axes.json
```

以兩個環境實際的 Python 路徑替換 `python-old` 和 `python-new`。同一版內比較時，使用
`PYTHONPATH=python python tests/bench/bxp_report.py --boxes 5400 --repeat 5`。
兩個方法的每輪 PNG 雜湊需完全相同，才會輸出中位數速度比。
`--png fast` 會讓兩端都改用壓縮等級 1。大量可編輯物件需要較多記憶體。
這個測試不含 DataFrame 排序和應用程式的分組處理，測量結果會隨圖形密度、色彩和平台改變。

## 發行版速度與峰值記憶體

[對照表與原始數據](../../docs/benchmarks/comparison.md)涵蓋 Matplotlib 3.11.2 的 37 種圖表、8 個變體與 61 支腳本。
`chart_comparison.py` 直接比較兩個已安裝的 wheel。請在 Linux 的乾淨 Python 3.12 虛擬環境中，從專案根目錄執行。

```bash
python -m pip install -r requirements-ci.txt matplotlib-rs==0.1.2
python -I tests/bench/chart_comparison.py --rounds 5
python tests/bench/plot_comparison.py tests/output/comparison.json tests/output/comparison.png
```

預設循序執行全部案例。可用 `--suite large` 單跑 24 個大量資料案例、`--suite extra` 單跑其餘 21 個圖種，或 `--suite scripts` 單跑比對腳本。
用 `--cases line scatter` 等參數指定案例名稱，用 `--output 路徑.json` 另存各組資料。繪製總覽圖需要同時含有 `large` 和 `extra` 的完整結果。

第一組與第二組只計建圖至首次繪製的時間，腳本則連同匯入和 PNG 存檔一起計時。記憶體記錄整個行程到該時點的峰值 RSS（KiB）。
`identical` 為兩套實作的輸出比對結果。若兩者有差異，該值為 `false`。行程出錯則為 `null`，並記下錯誤訊息。這兩種情況都會繼續量測其他案例，最後回傳退出碼 1。
若同一實作每輪像素不一致，程式會在該案例停止。

## 套件啟動與記憶體

先用 `sh scripts/dev_build.sh --locked` 編譯本機的 Rust extension。
`startup.py` 每輪啟動新的 Python 行程，分開記錄匯入、完成 Agg 設定、第一次建立圖表與繪圖的時間。
`--limit-ms 10` 會在任一次啟動超過 10 毫秒時以非零狀態結束。加上 `--native-canvas` 時，
這個門檻也包含建立並清空原生 Agg 畫布。用 `--baseline /path/to/previous/python`
可交替測試另一份已編譯的原始碼，並檢查兩版第一次繪圖的 RGBA 雜湊。
加上 `--matplotlib` 時，也以相同步驟交替測試已安裝的 Matplotlib，並在 `same_pixels_as_current`
記錄它的畫布是否與本套件相同。`--limit-ms` 不套用於 Matplotlib，這個選項也不能與 `--native-canvas` 同時使用。

```bash
python tests/bench/startup.py --rounds 50 --limit-ms 10
python tests/bench/startup.py --no-bytecode --rounds 30 --limit-ms 10
python tests/bench/startup.py --native-canvas --rounds 50 --limit-ms 10
python tests/bench/startup.py --rounds 50 --baseline /path/to/previous/python --matplotlib
```

若要測量已安裝的 wheel，請在裝有該 wheel 的 Python 環境執行以下指令。

```bash
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
python tests/bench/startup.py --source "$site" --rounds 10 --limit-ms 10
```

`memory.py` 每批都做完整垃圾回收。每個案例請用獨立行程執行。
`aliases` 檢查重複安裝與移除匯入別名後，模組及匯入掛鉤是否正確清理。
`caches` 產生不同的顏色、文字、字型和座標參數，`cycles` 檢查裁切路徑和座標轉換的循環引用，
`close` 關閉含 10 萬點的圖，`update` 更新同一張圖。測到追蹤的物件未釋放時，程式會以非零狀態結束。
`charts` 在同一行程依序建立、繪製、重繪、儲存及關閉 24 種大量資料圖表，預設各執行一次。
兩支程式都可使用 `--output 路徑.json` 保留數據。完整量測方式見[啟動與記憶體報告](../../docs/benchmarks/startup.md)，
第一張圖的時間見[這份報告](../../docs/benchmarks/first-plot.md)。

```bash
export PYTHONPATH=python MPLBACKEND=Agg
python tests/bench/memory.py aliases --tracemalloc
python tests/bench/memory.py caches --batches 20
python tests/bench/memory.py cycles
for mode in 0 1; do
    MPLRS_REDRAW_CACHE=$mode python tests/bench/memory.py charts
    MPLRS_REDRAW_CACHE=$mode python tests/bench/memory.py close --batches 20
    MPLRS_REDRAW_CACHE=$mode python tests/bench/memory.py update --batches 20
done
python tests/bench/memory.py close --tracemalloc
python tests/bench/memory.py update --batch-size 20 --tracemalloc
```

在 Linux 上要額外檢查 Rust 原生配置，可在獨立測試環境安裝 `memray==1.21.0`。
以下指令先以 20 張圖預熱，再追蹤 200 張圖。第一個數字為高峰時呼叫堆疊包含
`_mplrs` 的配置位元組數，第二個為結束時仍未釋放的位元組數。
辨識堆疊需要保留原生符號。比較舊版時將 `PYTHONPATH` 中的 `python` 換為舊版路徑。

```bash
PYTHONPATH=python:tests/bench MPLBACKEND=Agg python - <<'PY'
import gc
from pathlib import Path
import tempfile
import memray
import memory

def draw(batches):
    for _ in memory.cycle_load(batches, 5):
        pass
    gc.collect()

def native_bytes(records):
    return sum(r.size for r in records
               if any("_mplrs" in str(frame) for frame in r.native_stack_trace()))

draw(2)
with tempfile.TemporaryDirectory() as tmp:
    target = Path(tmp) / "native.bin"
    with memray.Tracker(target, native_traces=True,
                        file_format=memray.FileFormat.AGGREGATED_ALLOCATIONS):
        draw(20)
        gc.collect()
    reader = memray.FileReader(target)
    print(native_bytes(reader.get_high_watermark_allocation_records()),
          native_bytes(reader.get_leaked_allocation_records()))
PY
```

## 大量資料首次繪製與靜態重繪

`basic_charts.py` 會分開量測載入繪圖功能、建立圖表、首次繪製、重繪與存檔，並檢查各階段的 RGBA 畫布。
`setup` 包含匯入 NumPy、取得 `subplots` 函式及讀取測試用的設定檔。
`setup_build_draw` 將這些工作和建立、首次繪製合計，排除產生測試資料的時間。
`--redraw-cache` 僅讓新版在第二次繪製時重用未變更的圖。比較新舊版本時可加上
`--min-redraw-speedup 100`，任一案例的重繪中位數倍率低於門檻就會回報 `SLOW` 並以非零狀態結束。
[量測結果與重現步驟](../../docs/benchmarks/large-redraw.md)

## 已知統計值，每箱一個旋轉 90° 的文字標籤

[`grouped_bxp.py`](grouped_bxp.py) 使用相同的 5,400 筆合成統計資料、顏色和
3,600 × 800 的 Agg 畫布。比較逐組呼叫 `bxp` 搭配 `set_xticks(..., rotation=90)`、
逐組呼叫 `bxp` 自動管理刻度再用 `tick_params(labelrotation=90)`，以及一次
`grouped_bxp`。三者都繪製 5,400 個箱體、32,400 條線或平均值標記及 5,400 個標籤。
保留所有標籤以量測完整負載，實際閱讀時請放大局部或加寬畫布。

各寫法以獨立行程預熱一次，再各量測五輪。每輪新建 figure，分別量測建圖、
首次繪製、兩者合計與重繪，列出各欄中位數。建圖包含欄位轉換和刻度設定。
資料產生、匯入、畫布驗證與存檔不計時。每次繪製都驗證完整 RGBA 的 SHA-256。

```bash
python tests/bench/grouped_bxp.py
python tests/bench/grouped_bxp.py --groups 900 --boxes 6
```

預設三種寫法都使用目前的原始碼。要和改動前的版本比較，在兩個目錄各執行
`sh scripts/dev_build.sh --locked`，再加上 `--base-source /path/to/old/python`
讓前兩種寫法使用舊版。另加 `--mpl` 可測試官方 Matplotlib 的逐組 `bxp` 和
`tick_params` 寫法。

### 同一專案修改前後的實測

基準版本為 `8605cec`，新版使用本次建置的 release extension。
測試環境為 Linux x86_64、AMD EPYC 7763、容器 CPU 配額 2 核、
CPython 3.12.14、NumPy 2.3.5。單位為毫秒，倍率依每輪建圖加首次繪製的總時間取中位數。

| 組數 × 每組箱數 | 寫法 | 建圖 | 首次繪製 | 合計 | 重繪 | 新版合計加速 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 30 × 180 | 舊版 `set_xticks` | 1,526.3 | 473.6 | 1,980.0 | 285.2 | 10.31× |
| 30 × 180 | 舊版 `tick_params` | 67.0 | 402.8 | 471.2 | 306.7 | 2.45× |
| 30 × 180 | 新版 `grouped_bxp` | 19.7 | 172.2 | 192.1 | 112.9 | — |
| 900 × 6 | 舊版 `set_xticks` | 2,829.9 | 488.4 | 3,315.1 | 299.4 | 18.18× |
| 900 × 6 | 舊版 `tick_params` | 1,516.9 | 394.3 | 1,911.3 | 279.8 | 10.48× |
| 900 × 6 | 新版 `grouped_bxp` | 22.2 | 160.6 | 182.3 | 108.5 | — |

同一種分組下，三種寫法的畫布逐像素相同。加速主要來自一次設定分組填色、
避免為每個刻度建立 Python 物件，以及重用文字排版與字形點陣圖。
已用 `tick_params` 且組數較少時，能省下的建圖時間較短。
單獨比較 `canvas.draw()`，首次繪製約快 2.34～3.04 倍，重繪約快 2.53～2.76 倍。

另以 `--mpl --rounds 1` 比對官方 Matplotlib 3.11.2 的 30 × 180 案例。
各預熱一次後量測一次，官方版與 `grouped_bxp` 的首次 `canvas.draw()`
分別為 17,851.8 和 155.6 毫秒（114.72×），RGBA 相同。
這次單輪跨套件比較與上表的五輪同專案比較分開計算。

## 官方 Matplotlib 的 Python 優化對照

`official_boxplot_fastpath.py` 支援官方 Matplotlib **3.8.2 與 3.11.2**，
套用行程內的 Python／NumPy 實驗補丁，
不載入本專案的 Rust extension；`official_boxplot_compare.py` 使用相同 5,400 箱工作負載，
比較原版、僅統計優化、僅物件流程優化、兩者合併與 matplotlib-rs 0.0.2。
全部使用 Pillow 壓縮等級 6，各預熱一次、各量測五輪，保留全部 37,800 個 artists。

官方版合併優化後建圖中位數 **17.063 → 2.225 秒（7.67×）**，
建圖＋首次繪製 **20.795 → 5.887 秒（3.53×）**；30 次執行的 PNG 位元組全部相同。
這是輔助分析建圖成本的實驗補丁，尚未合併至上游。
方法、分項對照、限制、完整數據及重跑命令見
[官方版優化報告](../../docs/benchmarks/official-boxplot-optimization.md)。

```bash
python tests/bench/test_official_boxplot_fastpath.py
python tests/bench/official_boxplot_compare.py \
    --output tests/output/official-boxplots-python-only --rounds 5 \
    --variants official statistics_only artists_only python_optimized
```

### Python 3.10／Matplotlib 3.8.2

使用獨立環境及固定依賴，保留 3.8.2 的 `vert=False`、`labels` 與原始 artist labels 行為：

```bash
python3.10 -m venv .venv-mpl382
. .venv-mpl382/bin/activate
python -m pip install -r tests/bench/requirements-official-3.8.2.txt
python tests/bench/test_official_boxplot_fastpath.py
python tests/bench/official_boxplot_compare.py \
    --output tests/output/official-boxplots-mpl382-new --rounds 5 \
    --variants official statistics_only artists_only python_optimized
```

在此環境，量測工具預設只比較四個官方版本，不需要建置或匯入 Rust extension。
matplotlib-rs 0.0.2 發布套件的 Python >=3.11 要求仍適用；0.0.3 支援 Python 3.10，
與 3.8.2 的比較見下方〈0.0.3：批次建立與 Python 3.10〉。
3.8.2 的實測結果與使用方式見 [相容版本報告](../../docs/benchmarks/official-boxplot-optimization-3.8.2.md)。
五輪建圖中位數 **23.240 → 3.033 秒（7.66×）**，建圖＋首次繪製 **28.197 → 8.353 秒（3.38×）**；
24 次執行（含預熱）的 PNG 位元組全部一致。

## 5,400 個箱形圖

`boxplots.py` 比較同一張圖上的 30 組箱形圖，每組 180 個；每個箱形圖有
100 個隨機常態樣本，共 540,000 個值。各組使用不同顏色，並保留離群點、
whiskers、caps 與 median。只有一個 Axes，組與組之間有間隔，以 G01～G30 標示。

在專案根目錄、已安裝 Matplotlib 3.11.2 與本專案 release extension 的環境執行：

```bash
python tests/bench/boxplots.py --output tests/output/boxplots-5400
```

可調整 `--groups`、`--boxes`、`--samples`、`--seed`、`--rounds`、`--redraws`、
`--dpi`、`--width`、`--height`。預設 seed=20261026、36 × 12 吋、100 DPI，
輸出為 3,600 × 1,200 像素。重跑時請指定新的輸出目錄，保留先前結果。

兩套實作各預熱一次，再各執行五個全新 Python 行程；行程依序執行，
每輪交替誰先執行。使用相同 seed 與 NumPy 版本，並檢查每次資料 SHA-256 一致。
資料產生與色盤準備不計入繪圖時間。

量測欄位：

- `build`：建立 Figure、Axes、箱形圖統計、所有 artists 與標籤。
- `first_draw`：第一次 `canvas.draw()`。
- `build_and_first_draw`：同一行程內 build 加 first_draw。
- `redraw`：不改變圖形的兩次 `canvas.draw()` 耗時中位數。
- `save_png`：完成上述繪製後呼叫 `savefig()`，包含再次繪製、PNG 壓縮與磁碟寫入。
- `peak_rss_mib`：該行程的最高 RSS，包含匯入、資料、圖形物件與輸出階段。

整體比較以五輪中位數為主，同時保留最小值與最大值。建立＋首次繪製的中位數
從各輪總時間計算，不能直接相加其他欄位的中位數。倍率為 Matplotlib／matplotlib-rs
耗時，大於 1 代表 matplotlib-rs 較快。

輸出目錄包含逐輪 PNG、`matplotlib.png`、`matplotlib-rs.png`、`results.json` 與 stderr 紀錄。
JSON 包含牆鐘時間、CPU 時間、資料與畫布指紋，以及兩張 PNG 的逐像素比較。
會驗證箱體數量為 5,400；另有 32,400 個 Line2D，共約 37,800 個箱形圖 artists。
測試對象的 Git commit、Python／NumPy／Matplotlib API 版本與參數皆保留於輸出，
合成資料只用於此壓測。

### 2026-10-26 實測（0.0.1 初版）

測試 matplotlib-rs 0.0.1（核心 commit `151b46d`）與 Matplotlib 3.11.2，
CPython 3.12.14、NumPy 2.3.5、Pillow 13.0.0、Linux x86_64。
Rust extension 使用 release、fat LTO 編譯。主機為 Intel Xeon Platinum 8573C，
3 個可見 CPU、容器 CPU quota 2 核、記憶體限制 8 GiB；Agg 與專案 no-hinting rc 設定。

下表以五輪牆鐘時間的中位數為主，括號為最小～最大值，單位皆為秒。

| 階段 | Matplotlib | matplotlib-rs | 中位數倍率 |
| --- | --- | --- | --- |
| 建立圖形物件 | 28.775（16.822～30.802） | 32.863（31.249～62.134） | 0.88× |
| 首次繪製 | 4.299（3.626～4.688） | 0.312（0.303～0.382） | 13.76× |
| 建立＋首次繪製 | 33.074（20.447～35.244） | 33.175（31.597～62.440） | 1.00× |
| 相同圖形重繪 | 2.006（1.836～2.451） | 0.260（0.250～0.284） | 7.72× |
| PNG 存檔（含再次繪製） | 2.382（1.648～3.165） | 0.300（0.281～0.365） | 7.94× |

在這個案例中，Rust 的繪製、重繪與存檔階段較快，但圖形物件建立占據大部分時間，
兩套實作的建立＋首次繪製中位數接近。matplotlib-rs 建圖耗時的範圍尤其大，
尚未進一步判定成因；這組數值不代表所有圖形或環境的速度。

行程最高 RSS 的五輪中位數為 Matplotlib **513.0 MiB**、matplotlib-rs **593.8 MiB**，
後者高約 **15.8%**。此數值包含整個行程，不是單獨的 renderer 記憶體。

兩次預熱與十次正式執行的資料與首次畫布指紋皆一致。
3,600 × 1,200 PNG 的比較為 **0 個差異像素**、最大通道差 **0**。
每次皆有 5,400 個箱體與 32,400 個 Line2D。
完整逐輪紀錄與成圖保留於本地 `tests/output/boxplots-5400/`。

### 建立物件優化

以原始 0.0.1 wheel 和修改版在同一 Python／NumPy 環境重新交錯量測，
各預熱一次、各五輪獨立行程；參數仍是 30 組 × 180 箱 × 100 樣本、
seed=20261026、3,600 × 1,200 PNG。資料產生不計入建圖時間，樣式、離群點與物件數均保留。

剖析原版發現，32,400 次通用 `plot()` 呼叫反覆解析格式與單位、建立裁切 transform、
更新資料範圍及初始化 Line2D。全腳本 cProfile 的呼叫數由約 3,417 萬降至 239 萬；
profiling 本身會增加耗時，以下速度比較使用未開 profiler 的正式量測。

實作調整：

- 對一般數值 Axes 重用已驗證的樣式 prototype，建立獨立 Line2D／PathPatch 與 Rust handle，
  每組合併更新資料範圍。回傳型別、labels、autoscale、個別修改及刪除行為仍保留。
- 有限 float64 二維樣本批次計算 percentile、mean 與 whiskers；保留原始每欄運算順序及離群點順序。
  bootstrap、masked／非有限資料等條件沿用一般統計路徑。
- CallbackRegistry 各自獨立，在首次使用時配置 maps；Rust 直接複製原生樣式並置換幾何資料。
  單位轉換、自訂 Axes／transform、複雜樣式仍使用一般物件建立路徑。

以下為五輪中位數，括號為最小～最大值：

| 階段 | 原始 0.0.1（秒） | 優化後（秒） | 中位數加速 |
| --- | --- | --- | --- |
| 建立圖形物件 | 36.601（27.074～39.121） | 1.458（1.105～3.137） | 25.10× |
| 首次繪製 | 0.385（0.255～0.447） | 0.264（0.244～0.321） | 1.46× |
| 建立＋首次繪製 | 37.047（27.486～39.506） | 1.779（1.369～3.421） | 20.83× |
| 相同圖形重繪 | 0.283（0.207～0.319） | 0.230（0.216～0.246） | 1.23× |
| PNG 存檔（含再次繪製） | 0.302（0.242～0.339） | 0.296（0.248～0.728） | 1.02× |

五輪各自的新舊建圖加速為 12.47×、24.50×、25.10×、15.47×、26.21×，每輪均超過 10×。
最高 RSS 的中位數為 **593.6 → 266.9 MiB**，減少約 **55.0%**。

驗證結果：

- 12 次執行（含預熱）資料與首次畫布指紋一致；儲存的前後 PNG 差異像素為 0。
- 每次都保留 5,400 個 PathPatch 與 32,400 個 Line2D，沒有將箱形圖改為少量 collection。
- 新增 186 組統計等價比較及 19 個圖像／物件行為情境，檢查獨立 callback、
  顏色／線寬／資料修改、回呼序列化、sticky edges、刪除、relim 與 property cycle。
- Rust 測試、全部 Python 單元／底層差異／模型測試通過。
- 原有 57 個繪圖案例加新增箱形圖變體案例，共 58 案例、74 張 PNG 全部一致。
  SVG／PDF 各 71／71 一致；EPS 70／71，一項原有 `polar_more.eps` 內容差異保留。
- 官方 gallery 的 6 個 boxplot／bxp 範例全部逐像素一致。

重跑新舊版本比較（先編譯修改後的 extension）：

```bash
sh scripts/dev_build.sh --locked
python tests/bench/boxplot_build_compare.py \
    --baseline-wheel /path/to/original-matplotlib-rs-0.0.1.whl \
    --output tests/output/boxplots-build-before-after \
    --rounds 5 --min-speedup 10
```

基準 wheel 會解開至輸出目錄，各版以獨立行程匯入各自的 Python 與 Rust extension，
共用目前 Python 與 NumPy，不修改基準套件或工作負載。
程式會檢查資料指紋、畫布指紋與物件數；建圖中位數加速未達指定門檻會以非零退出碼結束。
逐輪資料、前後 PNG 與原始碼來源在本地 `tests/output/boxplots-build-before-after/`。

### 0.0.3：批次建立與 Python 3.10

0.0.3 進一步把每個 `bxp` 呼叫的 artists 一次建立：統計值為一般浮點數時，以 NumPy 逐元素計算
與原迴圈相同的座標，每種元件一次複製 Rust handle，再由 Rust 建立各自獨立屬性字典的 Python 物件，
子物件與資料範圍各更新一次；callback registry 改在首次使用時建立，建立期間暫停循環垃圾回收。
離群值整批計算，`merge_kw_rc` 只讀 `boxplot.*` 設定。剖析顯示其餘建圖時間主要是
37,800 個 Python 物件本身與 CPython 3.12 的完整垃圾回收；繪製時間主要是 Agg 點陣化。

`boxplots.py` 新增 `--mpl-python` 與 `--rs-python`，兩端可用不同直譯器；
沒有 Pillow 時 worker 仍可執行（不設定 `--png-compress-level`）。五輪中位數（括號為最小～最大值）：

| 比較（秒） | 前 | 0.0.3 | 中位數加速 |
| --- | --- | --- | --- |
| 0.0.2 → 0.0.3，Python 3.12 建圖 | 1.119（1.081～1.231） | 0.470（0.432～0.506） | 2.38× |
| 0.0.2 → 0.0.3，Python 3.12 建圖＋首次繪製 | 1.374（1.345～1.450） | 0.705（0.638～0.726） | 1.95× |
| Matplotlib 3.8.2 → 0.0.3 只有 NumPy，Python 3.10 建圖 | 17.664（17.481～19.737） | 0.492（0.469～0.681） | 35.87× |
| 同上，首次繪製 | 4.152（4.056～4.481） | 0.215（0.213～0.293） | 19.34× |
| 同上，建圖＋首次繪製 | 21.986（21.613～24.218） | 0.712（0.683～0.974） | 30.89× |
| Matplotlib 3.11.2 → 0.0.3，Python 3.12 建圖 | 15.006（14.751～15.186） | 0.451（0.422～0.485） | 33.30× |
| 同上，建圖＋首次繪製 | 18.837（18.603～19.045） | 0.672（0.645～0.752） | 28.05× |

- 0.0.2 對 0.0.3 交錯量測，五輪建圖倍率 2.71、2.14、2.37、2.51、2.62；12 次執行畫布相同。
- Python 3.10 端：官方為 Matplotlib 3.8.2、NumPy 1.26.4、Pillow 10.2.0；matplotlib-rs 只安裝 NumPy 2.2.6。
  matplotlib-rs 畫布與 Matplotlib 3.11.2 相同；與 3.8.2 有 20,688 個差異像素，全部位於標題與刻度文字，
  繪圖區內為 0（3.8 與 3.11 的文字繪製不同）。最高 RSS 中位數 594.9 → 295.5 MiB。
- Python 3.12 對 Matplotlib 3.11.2：PNG 0 個差異像素，最高 RSS 526.3 → 270.2 MiB。
- 主機 4 vCPU Intel Xeon 2.80GHz、Linux x86_64；數值會隨環境改變。
  三組原始數據見 [`docs/benchmarks/boxplots-0.0.3.json`](../../docs/benchmarks/boxplots-0.0.3.json)。

重跑：

```bash
# 0.0.2 wheel 對目前版本（同一直譯器）
python tests/bench/boxplot_build_compare.py --baseline-wheel /path/to/matplotlib_rs-0.0.2-*.whl \
    --output tests/output/boxplots-0.0.3 --rounds 5 --min-speedup 1
# Python 3.10：官方 Matplotlib 3.8.2 環境對只有 NumPy 的 matplotlib-rs 環境
python3.10 -m venv /tmp/mpl382 && /tmp/mpl382/bin/pip install -r tests/bench/requirements-official-3.8.2.txt
python3.10 -m venv /tmp/numpy-only && /tmp/numpy-only/bin/pip install numpy
PYTHON=/tmp/numpy-only/bin/python sh scripts/dev_build.sh --locked
/tmp/mpl382/bin/python tests/bench/boxplots.py --mpl-python /tmp/mpl382/bin/python \
    --rs-python /tmp/numpy-only/bin/python --output tests/output/boxplots-py310 --rounds 5
```

### 延後建立與平行繪製（0.0.5 之後）

`boxplot` 改為在讀取時才建立 artists，繪製改為多執行緒（作法與完整數據見
[延後建立的箱形圖報告](../../docs/benchmarks/boxplots-lazy.md)）。`boxplots.py` 因此不再逐一檢查
matplotlib_rs 的每條線（那會建立全部物件；`line_paths_ready_after_build` 對 `rs` 為 `null`），
只以 `len(ax.lines)`、`len(ax.patches)` 確認數量；並記錄 `MPLRS_LAZY`／`MPLRS_THREADS`。

同一負載（30 組 × 180 箱）五輪中位數，Matplotlib 3.11.2 → 0.0.5 → 本次：
建圖 14.222 → 0.348 → **0.111 秒**，首次繪製 3.127 → 0.158 → **0.055 秒**，
重繪 1.557 → 0.134 → **0.041 秒**，最高 RSS 538.5 → 264.5 → **126.4 MiB**；
24 次執行的畫布相同，PNG 0 個差異像素。0.0.5 以 `--python-source` 指向該版原始碼樹量測。

`boxplot_lazy.py` 量測一次呼叫 N 箱的各個階段，每個版本各在全新行程執行、每輪交替順序：

```bash
python tests/bench/boxplot_lazy.py --boxes 5400 50000 --rounds 5 \
    --base-source /path/to/matplotlib-rs-0.0.5/python --mpl --output tests/output/boxplot-lazy
```

- 版本：`lazy`（預設）、`eager`（`MPLRS_LAZY=0`）、`lazy-1-thread`（`MPLRS_THREADS=1`）、
  `base`（`--base-source` 指定的另一份 `python` 目錄）、`mpl`（`--mpl`，只跑一輪）。
- 階段：`build`、`first_draw`、`redraw`、`save_png`；`read_boxes`（讀取每個箱體，建立該元件）、
  `read_all`（`ax.get_children()`，建立其餘）與之後的重繪；`change_boxes`（修改每個箱體的顏色）、
  `redraw_changed`（修改後第一次重繪）與 `redraw_one_by_one`；`rss_after_draw_mib` 與 `peak_rss_mib`。
- 各版本在首次繪製後、讀取後、修改後的畫布雜湊必須全部相同，否則以非零狀態結束。

50,000 箱（350,000 個 artists）五輪中位數：建圖 2.250 → **0.345 秒**、首次繪製 1.113 → **0.181 秒**、
重繪 0.948 → **0.175 秒**（0.0.5 → 本次）；繪製完成時的最高 RSS 1,504 → **211 MiB**。
Matplotlib 3.11.2 一輪為建圖 132.8 秒、首次繪製 25.7 秒、4,123 MiB，畫布相同。
讀取全部 artists 需 1.25 秒；修改後逐一繪製的重繪為 0.60 秒（0.0.5 為 1.23 秒）。

## 圖例

`legends.py` 使用與 `phases.py` 相同的 2 × 2 圖，比較三種情況的 PNG 存檔時間：
預設位置（`loc="best"`）的圖例、固定位置的圖例、沒有圖例。每個實作各在全新行程執行、每輪交替順序，
行程內先存檔一次，再存檔 15 次取中位數；matplotlib-rs 的畫布必須與 Matplotlib 相同，否則以非零狀態結束。

```bash
python tests/bench/legends.py --rounds 5 --base-source /path/to/matplotlib-rs-0.0.6/python \
    --output tests/output/legends
```

五輪中位數（Matplotlib 3.11.2 → 0.0.6 → 之後）：預設位置 176.2 → 55.0 → **26.1 毫秒**，
固定位置 152.8 → 33.0 → **23.6 毫秒**，沒有圖例 141.9 → 13.7 → 13.2 毫秒。
作法與其他案例的數據見 [報告](../../docs/benchmarks/threads-legends-lines.md)。

## 延後建立的折線與圖例的最佳位置

`lazy_lines.py` 量測六種工作負載的建圖與首次繪製：`ax.plot(Y)`（2,000 條 × 100 點，以及單一顏色）、
500 條線加上預設位置（`loc="best"`）的圖例，以及 20,000 根長條、3 次 × 5,000 根長條、1,000 箱的箱形圖
各加上預設位置的圖例。每個版本各在全新行程執行、每輪交替順序，並記錄 Axes 中已建立的 artists 數量：

```bash
python tests/bench/lazy_lines.py --rounds 5 --base-source /path/to/matplotlib-rs/python \
    --output tests/output/lazy-lines
```

- 版本：`mpl`（Matplotlib）、`rs`（預設）、`eager`（`MPLRS_LAZY=0`）與 `base`（`--base-source` 指定的另一份
  `python` 目錄）。
- 各版本的畫布必須與 Matplotlib 相同，否則以非零狀態結束。

五輪中位數（Matplotlib 3.11.2 → `70a5e94` → 之後）：plot 2,000 條 0.586 → 0.378 → **0.161 秒**，
20,000 根長條加圖例 8.595 → 0.548 → **0.098 秒**。作法與其他案例的數據見
[報告](../../docs/benchmarks/lazy-lines-legend.md)。

## 長條標籤與裁切框有捨入差異的版面

`labels_layout.py` 量測五種工作負載的建圖與首次繪製：2,000 根長條加上 `bar_label`（標在端點與置中），
以及在 6.31 × 7.87 英吋、100 dpi 的圖（Axes 的裁切框比 Axes 的框小一個捨入誤差）中，
2,000 條線加 `tight_layout`、20,000 根長條加 `tight_layout`、1,000 箱的箱形圖加 constrained layout。
每個版本各在全新行程執行、每輪交替順序，並記錄 Axes 中已建立的 artists 數量：

```bash
python tests/bench/labels_layout.py --rounds 5 --base-source /path/to/matplotlib-rs/python \
    --output tests/output/labels-layout
```

- 版本：`mpl`（Matplotlib）、`rs`（預設）與 `base`（`--base-source` 指定的另一份 `python` 目錄）。
- 各版本的畫布必須與 Matplotlib 相同，否則以非零狀態結束。

五輪中位數（Matplotlib 3.11.2 → 0.1.2 → 之後）：20,000 根長條加 `tight_layout` 10.093 → 2.762 → **0.116 秒**，
2,000 根長條加 `bar_label` 1.637 → 0.592 → **0.521 秒**。作法與其他案例的數據見
[報告](../../docs/benchmarks/scatter-pie-fill-labels.md)。

## 雙軸與對齊的標題、單色文字

`titles_text.py` 量測五種工作負載（8 × 6 英吋、100 dpi）的建圖、首次繪製，以及之後 10 次重繪的中位數：

- `twin_titles`：3 × 3 個 Axes，各有 `twinx`、有 offset 文字的 `twiny` 與左中右三個標題；
- `aligned_titles`：3 × 3 個 Axes 加 `fig.align_titles()`，交錯使用上方刻度與 `secondary_xaxis`，中間的 Axes 有一個 inset；
- `colorbar_titles`：2 × 2 張影像，各有一個有延伸、有標題的 colorbar；
- `mono_text`：400 個 `antialiased=False` 的文字；
- `aa_text`：同樣的文字但反鋸齒，作為對照。

每個版本各在全新行程執行，每輪交替順序：

```bash
python tests/bench/titles_text.py --rounds 9 --base-source /path/to/matplotlib-rs/python \
    --output tests/output/titles-text
```

- 版本：`mpl`（Matplotlib）、`rs`（預設）與 `base`（`--base-source` 指定的另一份 `python` 目錄）。
- `rs` 的畫布必須與 Matplotlib 相同，否則以非零狀態結束；`base` 是否相同只會列出。

九輪中位數（建圖＋首次繪製／重繪，毫秒；Matplotlib 3.11.2 → `12b0616` → 之後）：

- `twin_titles`：506.6／302.3 → 219.8／8.2 → **219.1／8.5**；
- `mono_text`：914.7／351.7 → 236.8／36.6 → **233.6／38.9**。

`12b0616` 只有 `aa_text` 的畫布與 Matplotlib 相同。作法與其他數據見[報告](../../docs/benchmarks/titles-mono-text.md)。

## 刻度的讀取

`tick_reads.py` 量測刻度的讀取，以及會讀取刻度的版面配置與繪製。六種工作負載各記錄建圖、工作、之後的一次繪製與全部時間：

- `many_ticks`：30 × 4 英吋的圖，5,400 個有標籤的 x 刻度；工作是 `tight_layout()` 與 `savefig(bbox_inches="tight")`；
- `grid_layout`：4 × 4 個 Axes，各有一條線、標題與軸標籤；工作是 `tight_layout()`；
- `tick_reads`：一個 Axes；工作是在首次繪製前，2,000 次讀取兩個軸的 `get_ticks_position()`、`majorTicks`、
  `get_major_ticks(5)` 與 `get_tick_padding()`；
- `held_ticks`：一個 Axes，先取得兩個軸的主刻度；工作是移動 x 範圍 20 次，每次繪製後讀取這些刻度的標籤；
- `tick_parts`：一個已繪製的 Axes，先取得 x 軸的主刻度；工作是 500 次逐一讀取每個刻度的位置、間距、方向、
  刻度線與格線的資料，以及標籤文字；
- `changed_reads`：一個有一條線的 Axes，先取得 x 軸的 3 個主刻度；工作是在首次繪製前 2,000 次先改變線寬，
  再讀取 x 軸的 `get_ticks_position()` 與這些刻度的刻度線資料。

每個版本各在全新行程執行，每輪交替順序：

```bash
python tests/bench/tick_reads.py --rounds 9 --base-source /path/to/matplotlib-rs/python \
    --output tests/output/tick-reads
```

- 版本：`mpl`（Matplotlib）、`rs`（預設）與 `base`（`--base-source` 指定的另一份 `python` 目錄）。
- `rs` 的畫布與讀到的刻度（`held_ticks`、`tick_parts` 與 `changed_reads`）必須與 Matplotlib 相同，否則以非零狀態結束；
  `base` 是否相同只會列出。

九輪中位數（工作時間，毫秒；Matplotlib 3.11.2 → `4ed2d94` → 之後）：

- `many_ticks`：12,997.4 → 2,710.1 → **1,376.7**；
- `tick_reads`：8.9 → 1,680.3 → **54.7**。

`4ed2d94` 在 `held_ticks` 讀到的標籤與 Matplotlib 不同。作法與其他數據見[報告](../../docs/benchmarks/tick-reads.md)。

之後 Python 端記住從 Rust 核心讀到的刻度，只在可能有變動時才向 Rust 核心確認。九輪中位數（工作時間，毫秒；Matplotlib 3.11.2 → `2a849ca` → 之後）：

- `tick_reads`：10.0 → 603.0 → **15.5**；
- `tick_parts`：1.0 → 44.2 → **10.1**；
- `changed_reads`：4.1 → 796.3 → **107.4**。

`tick_ops.py` 量測單一的刻度讀取，例如 `get_ticks_position()`、`get_gridlines()`，以及逐一讀取 8 個刻度的刻度線、
`get_loc()` 與 `get_pad()`。每種操作量 7 批，每批用一個新的、已繪製的 Axes，連續呼叫 500 到 2,000 次，取每批平均的中位數。
版本與交替方式同 `tick_reads.py`：

```bash
python tests/bench/tick_ops.py --rounds 3 --base-source /path/to/matplotlib-rs/python \
    --output tests/output/tick-ops
```

作法與其他數據見[報告](../../docs/benchmarks/tick-reads-cache.md)。

## 填色等高線（contourf）

`contourf.py` 分開計算建立填色等高線與單獨繪製它的時間（最短與中位數），並印出畫布雜湊。
同一案例的雜湊相同，代表像素相同。`rs` 可換成 `mpl` 測原版 Matplotlib，最後的數字是重複次數。

```bash
PYTHONPATH=python python tests/bench/contourf.py rs 9
MPLRS_THREADS=1 PYTHONPATH=python python tests/bench/contourf.py rs 9
```

繪製時間的中位數（毫秒，800 × 600，4 核心，三輪各 9 次，新舊版交替執行）：

| 案例（格點、20 層） | Matplotlib 3.11.2 | 修改前 | 修改後 | 修改後，單執行緒 |
| --- | ---: | ---: | ---: | ---: |
| 平滑 200² | 7.0 | 6.2 | 2.7 | 5.5 |
| 平滑 1000² | 13.4 | 12.1 | 3.9 | 9.1 |
| 含雜訊 200² | 13.7 | 9.5 | 3.3 | 8.5 |
| 含雜訊 500² | 42.2 | 34.3 | 9.5 | 32.7 |
| 含雜訊 1000² | 105.9 | 93.1 | 20.9 | 57.7 |

## 大量刻度與箱形圖

`mass_ticks.py` 量測有大量刻度的座標軸、大量箱形圖、一般四格圖與空白圖，分開計算首次繪製與內容不變時再次繪製的時間，並印出畫布雜湊。
每個案例每輪使用全新行程，各版本輪流執行。`--mpl` 另外量測原版 Matplotlib，大型案例每次繪製需要數十秒。

```bash
python tests/bench/mass_ticks.py --base-source /path/to/other/python --rounds 5
```

時間的中位數（毫秒，3600 × 1200，4 核心，五輪；四格圖為 1000 × 800）。每個案例修改前後的畫布雜湊相同：

| 案例 | 首次繪製，修改前 | 首次繪製，修改後 | 再次繪製，修改前 | 再次繪製，修改後 |
| --- | ---: | ---: | ---: | ---: |
| 100 個刻度 | 38.9 | 34.9 | 26.6 | 15.8 |
| 1,000 個刻度 | 210.5 | 124.5 | 98.3 | 9.0 |
| 10,000 個刻度 | 2,155.5 | 1,426.1 | 852.0 | 38.1 |
| 10,000 個刻度，沒有格線 | 1,826.9 | 1,471.2 | 419.2 | 30.8 |
| 2,000 個刻度，對數軸 | 3,173.6 | 3,004.1 | 300.3 | 109.6 |
| 5,400 個箱形 | 72.8 | 37.5 | 58.3 | 19.2 |
| 50,000 個箱形 | 320.1 | 176.7 | 288.3 | 153.5 |
| 5,400 個箱形，含刻度與格線 | 449.6 | 106.9 | 440.7 | 38.1 |
| 一般四格圖 | 19.2 | 12.5 | 7.4 | 4.6 |
| 空白圖 | 14.9 | 5.2 | 5.5 | 0.7 |

一條軸至少有 256 個刻度時，格線、刻度線與標籤字形只各描繪一次，再依整數像素位移重複使用。
有路徑特效、旋轉或數學文字標籤等情形時，仍逐一繪製刻度。

## 一般四格圖

`phases.py` 與 `best_of.sh` 使用較小的 2 × 2 subplot 工作負載，詳見專案根目錄 README。
