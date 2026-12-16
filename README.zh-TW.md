# matplotlib-rs

[English](README.md) · 繁體中文

以 Rust 實作繪圖與字型核心，提供與 Matplotlib 相容的 Python／`pyplot` 介面。
[0.1.2](docs/releases/0.1.2.md) 加快大量長條、直方圖與多條折線的繪製，也縮短圖例自動選擇位置的時間。
支援 **Python 3.10** 以上，執行期**只依賴 NumPy**。
Python 層包含依 Matplotlib 3.11 調整的模組，原生核心經 PyO3 與 NumPy 連接，
處理 Agg 點陣化、字型、圖形物件、座標軸與影像重採樣。

## 安裝

需要 Python 3.10 以上；唯一的執行期依賴是 NumPy 1.25 以上。
Linux x86_64（glibc 2.28 以上）與 Windows x86_64 的 CPython 3.10～3.15 可直接安裝預編譯 wheel：

```bash
python -m pip install --upgrade matplotlib-rs==0.1.2
python -m pip list   # 只會多出 matplotlib-rs 與 numpy
```

PyPI 與 [GitHub Release](https://github.com/g21589/matplotlib-rs/releases/tag/v0.1.2) 使用完全相同的已測試套件；
Release 另附 source distribution、效能原始紀錄與 `SHA256SUMS`。
發布流程在只有 NumPy 的乾淨環境測試每個 wheel；CI 實測 Linux x86_64 與 Windows x86_64（3.11、3.14、3.15），macOS 等其他平台尚未驗證。
許多 Windows 字型（如 Calibri、Courier New）與中日韓字型在部分像素大小內嵌點陣字；在這些大小 FreeType 會載入點陣字形，而 Matplotlib 3.11.2 以只作用於外框的變換移動每個字形，Agg 輸出因此遺失這些文字。本專案在這些大小繪製外框；`FT2Font` API（`set_size`、`load_glyph`、`set_text`、`_layout`）則與 FreeType 一樣使用點陣字。
本專案繪製字形時不做 hinting，等同 `text.hinting: no_hinting`（比對使用這個設定）；Matplotlib 預設的 `text.hinting: default`（FreeType 原生 hinting）與其他 hinting 模式下，字形外觀與字寬略有不同，文字可能差一兩個像素，依文字大小決定的位置（例如 tight layout）也會跟著不同。
Axes 的標題與 Matplotlib 一樣放在雙軸、子 Axes 與 `fig.align_titles()` 對齊的 Axes 的頂端 x 軸之上；若其中有多個 Axes 的 y 軸 offset 文字與標題重疊，Matplotlib 採用它走訪 Axes 集合時最後遇到的那一個；集合的順序取決於各 Axes 的記憶體位址，程式先前建立的其他物件就可能改變它。本專案以相同方式走訪自己的 Axes 物件組成的集合，因此這種情況下標題可能對齊到與 Matplotlib 不同的那個 offset 文字。

從 release 原始碼安裝：

```bash
git clone --branch v0.1.2 https://github.com/g21589/matplotlib-rs.git
cd matplotlib-rs
python -m venv .venv
source .venv/bin/activate   # Windows（Git Bash）：source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install .
```

需要 Rust stable 工具鏈與本機 C 編譯器（Linux 上的 `cc`／gcc；Windows 為 MSVC），
pip 會透過 maturin 編譯 Rust extension 與內建的 qhull。
發布流程、驗證方式與首次授權設定見 [CI／CD 說明](docs/CI.md#pypi-發布)。

Matplotlib 原本依賴的套件改由本專案提供，不需另外安裝：

| Matplotlib 依賴 | matplotlib-rs 0.1.2 的作法 |
| --- | --- |
| cycler、pyparsing、python-dateutil（含 six） | 純 Python，原樣內建於 `matplotlib_rs._vendor`（`tools/vendor_deps.py` 可重現）；已安裝的 cycler 會優先使用 |
| kiwisolver（constrained layout） | Rust 移植 kiwi 1.5 求解器，運算順序與 kiwi 相同 |
| ContourPy（等高線） | Rust 移植預設的 `mpl2014` 演算法，頂點逐位元相同 |
| qhull（Delaunay 三角網格） | 內建並編譯 Matplotlib 使用的 qhull 8.0.2，三角形順序相同 |
| Pillow（影像檔讀寫、PDF／SVG 內嵌影像、`PillowWriter`） | **完全不使用 Pillow**：PNG、JPEG、TIFF、GIF、WebP、AVIF（只寫）由 Rust 讀寫，預設值與 `pil_kwargs` 同 Pillow，見下方〈影像檔〉 |
| fontTools、packaging | 只有 Type 42 字型嵌入需要 fontTools；packaging 改為內建版本解析 |

即使已安裝 Pillow，本套件也不會匯入它；傳入的 PIL 影像物件仍可用於 `imshow` 等。
下列功能仍需選用套件（`pip install "matplotlib-rs[full]"`），缺少時會丟出說明用途的 `ImportError`：
`pdf.fonttype`／`ps.fonttype` 設為 42 需要 fontTools；`contour.algorithm` 為
`serial`／`threaded`／`mpl2005` 需要 ContourPy。usetex、GUI 後端與影片輸出需要的外部程式不變。

先前的 0.0.2 需要 Python 3.11 以上，並會安裝 ContourPy、Pillow、kiwisolver 等 Matplotlib 依賴。

## 基本使用

```python
import matplotlib_rs

# 必須在任何 matplotlib / mpl_toolkits 匯入之前呼叫。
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

也可以直接使用 `import matplotlib_rs.pyplot as plt`。
`install()` 會將 `matplotlib` 與 `mpl_toolkits` 匯入導向本套件；
若未安裝 cycler 或 python-dateutil，為 Matplotlib 撰寫的腳本中 `from cycler import cycler`、
`import dateutil` 也會取得內建版本。請在獨立的 Python 行程內選擇實作。
套件發行版本可透過 `importlib.metadata.version("matplotlib-rs")` 查詢；
`matplotlib_rs.__version__` 保留 `3.11.2`，供沿用的 Matplotlib 相容程式判斷 API 版本。

### 用已計算的統計值畫分組箱形圖

matplotlib-rs 0.0.9 起可用 `Axes.grouped_bxp`。每一筆資料代表一個箱子，
一次傳入所有組別即可。圖上依 `group` 首次出現的順序分組，組內保留輸入順序。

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

![A、B 兩組各有兩個同色箱體，每箱下方的文字標籤旋轉 90°](docs/grouped-bxp.png)

- 箱體涵蓋 `q1` 到 `q3`，黑線表示中位數 `q2`，白點表示平均值 `mean`，上下鬚端為 `max` 和 `min`。設定 `showmeans=False` 可隱藏白點並省略 `mean`。額外欄位如 `std` 不參與繪製。
- 省略 `colors` 時依座標軸的色彩循環配色，也可指定各組的填色。組內相鄰箱體的中心距離為 1，`gap` 設定組間額外距離（預設 0.5），`widths` 設定箱寬（預設 0.65）。
- 每個 `label` 都會顯示在 X 軸並旋轉 90°。標籤密集時可加寬畫布，或在存檔前用 `ax.set_xlim(0.5, 50.5)` 放大局部。用 `ax.tick_params(axis="x", labelsize=8)` 可一次調整字級。使用中文標籤時，請選擇已安裝且支援中文的字型。
- 回傳值與 `bxp` 一樣，包含按繪圖順序排列的物件清單。大量繪圖時建議直接傳入 `colors`，需要單獨修改時仍可透過 `artists["boxes"]` 取得箱體。

[5,400 箱效能測試](tests/bench/README.md) 保留每箱的標籤。900 組時建圖加首次繪製耗時 182 毫秒，
舊版逐組呼叫 `bxp` 搭配 `tick_params` 耗時 1,911 毫秒，搭配 `set_xticks` 耗時 3,315 毫秒。
改為 30 組時，對應的加速幅度分別為 2.45 倍與 10.31 倍。數字來自本機五輪中位數，
基準版本為 `8605cec`，三種寫法的畫布逐像素一致。

## 功能與相容性

| 類別 | 專案內的測試案例 |
| --- | --- |
| 基本圖表 | line、scatter、bar／barh、hist／hist2d、hexbin、pie、boxplot、violin、stem、step、stackplot |
| 場與影像 | imshow、pcolormesh、contour、tri、quiver、streamplot、影像重採樣 |
| 座標與版面 | log、logit、日期、polar、3D、subplots、subfigures、mosaic、tight／constrained layout、inset、secondary axes、twin axes |
| 文字與外觀 | annotation、箭頭、字型、mathtext、文字 bbox、legend、table、style、hatch、spines、ticks |
| 繪製與輸出 | clip paths、blitting、animated artists、rasterization、PNG、SVG、PDF、EPS、透明背景與 tight bbox |

這是測試案例覆蓋的功能清單，並不代表完整 Matplotlib API、所有參數或 GUI 後端均已相容。
本次以 Agg 離線繪圖為驗證範圍；GUI 互動、外部 TeX／影片工具及跨平台行為未完成驗證。
逐像素與向量格式比對結果、官方 gallery 的差異及略過項目會列於
[0.0.1 完整驗證報告](docs/releases/0.0.1.md)；之後新增的測試見
[0.0.2](docs/releases/0.0.2.md)、[0.0.3](docs/releases/0.0.3.md) 與 [0.0.4](docs/releases/0.0.4.md) 發行紀錄。

## 測試與功能覆蓋率

本次測試以 Matplotlib **3.11.2** 為參考實作，固定使用
[`tests/mplrc/matplotlibrc`](tests/mplrc/matplotlibrc) 與 Agg 後端。
PNG 以 RGBA 像素完全一致為通過條件；SVG／PDF／EPS 比對固定時間與 SVG hash salt 後的內容，
僅忽略 PostScript 的輸出檔名行。

| 測試範圍 | 0.0.1 實測結果 |
| --- | --- |
| Rust 單元測試 | 1／1 通過；另無 doctest 案例 |
| 三角網格／影像重採樣 | 1,015／1,015、6,800／6,800 完全一致 |
| 文件快取 | 124 個類別，無過期項目 |
| 底層 renderer／字型 | 4 支差異測試全通過；300 次 renderer 迭代、2,016 次 TTF 字形繪製、85,827 個 CFF 字形、480 個字型 API 比較 |
| 原生模型 | 與參考圖像完全一致 |
| 自有繪圖案例 | 57／57 案例的 PNG 完全一致，共 69／69 張（100%） |
| SVG／PDF | 各 66／66 份內容完全一致（100%） |
| EPS | 65／66 份內容完全一致（98.48%）；`polar_more.eps` 有差異 |
| 同時符合四種格式 | 56／57 案例（98.25%） |
| 官方 gallery PNG | 508／544 支出圖腳本完全一致（93.38%），另有 36 支像素差異 |
| 官方 gallery 執行範圍 | 共 581 支；8 支未留下 figure、29 支參考端略過、Rust 執行錯誤 0 支 |
| 乾淨環境安裝 | 未安裝原版 Matplotlib，wheel 可安裝並輸出 PNG／SVG／PDF／EPS |

0.0.2 另加入箱形圖統計與可變物件的回歸測試，以及 1 個包含 5 張 PNG 的繪圖案例。
本機重跑後，58／58 案例、74／74 張 PNG、SVG 71／71、PDF 71／71 完全一致；
EPS 修正裁切快取生命週期、穩定參考端後為 71／71 內容一致。
另重跑 6 個官方 boxplot gallery，全部逐像素一致。
上表 581 支完整 gallery 的數字屬於 0.0.1，0.0.2 未重新執行全部官方 gallery。

0.0.1 的 `polar_more.eps` 裁切路徑快取定義有差異，當時的 Ghostscript 轉圖像素一致，原始內容比較仍記為失敗。
0.0.2 發現此快取也可能因臨時 transform 的位址重用而裁切錯誤，已修正；
CI 比對時亦明確保留參考端 transform 的生命週期，詳見 [CI 說明](docs/CI.md)。
官方 gallery 的全量結果與未通過案例另外列於驗證報告。

完整結果與可重現命令見 [驗證報告](docs/releases/0.0.1.md)。
功能案例通過率與原始碼行／分支覆蓋率是不同指標；本版未量測原始碼覆蓋率。

### 0.0.3 實測：Python 3.10 與只有 NumPy 的環境

| 測試範圍 | 結果 |
| --- | --- |
| CPython 3.11／3.12／3.13（安裝參考套件） | Rust 5／5；全部單元、底層差異與模型測試通過；58／58 案例的 PNG／SVG／PDF／EPS 全部一致 |
| **CPython 3.10、只裝 NumPy** 對 Matplotlib 3.11.2（Python 3.12） | **58／58 案例一致**：PNG 逐像素、EPS 逐位元組；9 個含內嵌點陣影像的案例 SVG／PDF 解碼後像素相同，其餘內容逐位元組相同 |
| 內建 kiwi | 6 種 constrained layout（含 subfigures、colorbar、mosaic、`outside` legend）座標在 kiwisolver 的變數依建立順序位於記憶體時（glibc 通常如此）與其逐位元相同，其他情況（如 Windows）誤差 < 1e-12；400 組隨機系統誤差 < 1e-9 |
| 內嵌點陣字（`EBLC`/`EBDT`） | 涵蓋所有 index 與 image 格式（含組合字形）的字型，`FT2Font` 的大小、字形度量與路徑、`set_text` 範圍與 `_layout` 都與 FreeType 相同 |
| 內建 mpl2014 等高線 | 200 個隨機場（遮罩、NaN、chunk、corner mask）共 3,600 組線與填色結果與 ContourPy 逐位元相同 |
| 內建 qhull | 150 組點集（含共圓格點、重複點、極端長寬比）三角形與鄰接陣列和 Matplotlib `_qhull` 完全相同 |
| PNG 讀寫 | 12 種 Pillow 產生的 PNG（1／2／4／8／16 bit、調色盤與透明、interlace）讀出與 Matplotlib 的 `imread` 數值相同 |
| NumPy 1.25.2／1.26.4（Python 3.10） | 與 NumPy 2.x 輸出相同；僅 SVG clip-path id 不同（Matplotlib 以 `str()` 雜湊 NumPy 數值，NumPy 2 改變了顯示格式，官方版亦同） |
| 安裝 | cp310 wheel 與 sdist（含 Rust 與 qhull 編譯）在乾淨 Python 3.10 venv 安裝後只有 `matplotlib-rs` 與 `numpy`，煙霧測試通過 |

constrained layout 的 kiwisolver 會依變數記憶體位址排序，同一份腳本只要輸出路徑長度不同，
SVG 座標末位就可能改變；內建 kiwi 以建立順序排序，結果固定，實測常見版面與 kiwisolver 相同。

## 效能測試

使用 [`tests/bench/phases.py`](tests/bench/phases.py) 的 2 × 2 subplot 工作負載：
每個 panel 繪製兩條各 1,000 點的曲線、scatter、標題、圖例與 grid，並執行 tight layout。
分開量測 import、建立圖表、第一次 PNG 存檔及之後十次更新標題與存檔的平均時間。
以下為各階段五輪最小值；完整逐輪資料、中位數與量測環境列於 [驗證報告](docs/releases/0.0.1.md)。

| 階段 | Matplotlib 最小值（ms） | matplotlib-rs 最小值（ms） | 倍率 |
| --- | --- | --- | --- |
| import | 588.7 | 329.0 | 1.79× |
| 建立圖表與 tight layout | 188.8 | 199.9 | 0.94× |
| 第一次 PNG 存檔 | 294.0 | 103.0 | 2.85× |
| 後續 PNG 存檔（每次） | 299.6 | 86.3 | 3.47× |

倍率為 Matplotlib／matplotlib-rs 耗時。建立圖表階段略慢，首存與後續存檔在此工作負載較快；五輪數值有明顯波動。

```bash
sh tests/bench/best_of.sh mpl 5
sh tests/bench/best_of.sh rs 5
```

`best_of.sh` 報告五個全新 Python 行程中各階段的最小值；
import 包含 NumPy／pyplot，第一次存檔包含首次繪製成本，後續存檔仍包含 PNG 壓縮與磁碟寫入。
效能會隨工作負載、字型、CPU、NumPy／BLAS 與快取狀態改變。

### 套件啟動與記憶體

匯入時會初始化 Rust 核心。呼叫 `install()` 後可直接匯入 `matplotlib.pyplot` 並指定 Agg。
NumPy、繪圖設定及相關模組會在首次存取 `rcParams` 或使用繪圖功能時按需載入。
建議在匯入前設定環境變數和設定檔路徑，批次繪圖時用 `plt.close(fig)` 關閉已完成的圖。

開發版在 Linux 的 50 個全新 CPython 3.12 行程中，從匯入到確認 Agg 後端的中位數為 **1.72 毫秒**，
最慢 4.96 毫秒。若包含建立並繪製第一張三點折線圖，總時間中位數為 243 毫秒。
冷啟動、快取上限及關閉圖表後的回收測試見[啟動與記憶體報告](docs/benchmarks/startup.md)。

### 大量資料的基本圖表

[`tests/bench/basic_charts.py`](tests/bench/basic_charts.py) 對 24 種常見圖表各放入大量資料
（百萬點折線、20 萬點散佈圖、2 萬根長條、千萬筆直方圖、4000 × 4000 影像等），
在全新行程中量測建立與繪製，並逐像素比對 Matplotlib 3.11.2 的畫布。
找到並修正的效能問題以長條／直方圖最嚴重：每根長條約 0.8 毫秒的 Python 物件流程。
建立＋首次繪製的三輪中位數（秒）：

| 圖表與資料量 | Matplotlib | 0.0.3 | 0.0.4 | 對 Matplotlib | 對 0.0.3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bar，20,000 根 | 11.228 | 14.550 | 0.165 | 68× | 88× |
| barh，20,000 根（黑色邊框） | 11.805 | 14.248 | 0.143 | 83× | 100× |
| hist，2,000,000 筆、10,000 bins | 5.279 | 6.667 | 0.076 | 69× | 87× |
| hist，10,000,000 筆、200 bins | 0.271 | 0.307 | 0.060 | 4.6× | 5.2× |
| imshow，4000 × 4000 | 1.929 | 1.792 | 0.252 | 7.7× | 7.1× |
| hist2d，2,000,000 點、500 × 500 | 0.654 | 0.509 | 0.138 | 4.7× | 3.7× |
| contourf，1000 × 1000、20 levels | 1.060 | 1.255 | 0.546 | 1.9× | 2.3× |
| pcolormesh，1000 × 1000 | 0.524 | 0.684 | 0.414 | 1.3× | 1.7× |
| hist step，3 組 × 2,000,000 筆、2,000 bins | 0.274 | 0.250 | 0.084 | 3.3× | 3.0× |
| scatter，200,000 點（大小、顏色各異，alpha） | 2.854 | 2.408 | 1.628 | 1.8× | 1.5× |
| errorbar，20,000 點 | 0.318 | 0.957 | 0.268 | 1.2× | 3.6× |
| stem，20,000 點 | 0.369 | 0.932 | 0.344 | 1.1× | 2.7× |
| boxplot，1,000 箱 × 200 筆 | 4.458 | 0.149 | 0.135 | 33× | 1.1× |
| pie，500 片 | 0.338 | 0.415 | 0.431 | 0.8× | 1.0× |

24 個案例全部與 Matplotlib 逐像素一致。只看建圖階段，bar、barh、hist（1 萬 bins）比 0.0.3 快
117、162、109 倍；`imshow` 的繪製比官方快 11.5 倍（色彩對應改為 lut 列號，重採樣直接讀 lut、多執行緒）。
官方以 C++ Agg 處理的工作（折線簡化、逐點點陣化的散佈圖）兩者成本相近，倍率約 1～2 倍；
pie 每片的 Python 物件流程仍比官方慢。0.5 秒以下的案例各輪波動大（同一實作可相差 50% 以上），
只能看出量級。全部結果、修正內容、驗證與限制見 [基本圖表效能報告](docs/benchmarks/basic-charts.md)。

```bash
python tests/bench/basic_charts.py --rounds 3 --output tests/output/basic-charts
```

`MPLRS_THREADS` 可指定平行處理（path collection 與大量線段／patch 的點陣化、影像重採樣、色彩對應、直方圖、等高線、PNG 壓縮）的執行緒數，`1` 為單執行緒。

### 靜態圖表重繪

若程式會反覆繪製內容相同的圖，可在啟動 Python 前設定環境變數 `MPLRS_REDRAW_CACHE=1`，為所有 Agg 畫布開啟畫面重用，或如下面範例為單張圖開啟。這會沿用繪圖器已有的像素，無須另外複製整張圖。

```python
fig.canvas.set_redraw_cache(True)
fig.canvas.draw()  # 首次完整繪製
fig.canvas.draw()  # 內容未變，重用畫面
```

使用會將圖表標為過期的設定方法、調整尺寸或 DPI、直接寫入繪圖器，都會使舊畫面失效。
若原地修改陣列、變更 rcParams 或自訂物件依賴的外部狀態，請在繪製前設定 `fig.stale = True`。
存檔、啟用排版引擎或有 `draw_event` 監聽器時，仍會完整繪製。
若自訂物件必須在每次繪製時執行程式，請維持預設關閉，或用 `fig.canvas.set_redraw_cache(False)` 關閉。

折線、多邊形、規則網格與線段的優化會自動套用。首次繪製和靜態重繪的數據分列於[大量資料效能報告](docs/benchmarks/large-redraw.md)。

### 影像檔

本套件**不使用 Pillow**（已安裝也不會匯入）：`savefig`、`imsave`、`imread`、`PillowWriter`、
SVG／PDF／PGF 的內嵌影像都由 Rust 核心處理，預設值與 Matplotlib 經 Pillow 寫出的相同。

| 格式 | 寫入（預設） | 讀取（`imread`） |
| --- | --- | --- |
| PNG | 平行壓縮，zlib 等級 6；`compress_level`、`optimize`、`compress_type`、`pnginfo`、`icc_profile`、`exif` | 與 Matplotlib 相同的 0～1 float32（逐位元相同） |
| JPEG | jpeg-encoder：品質 75、4:2:0、JFIF dpi，大圖分段平行編碼（restart marker）；`quality`、`subsampling`、`optimize`、`progressive`、`icc_profile`、`exif` | zune-jpeg；與 libjpeg-turbo 差 ±8 以內（多數相同），CMYK 轉 RGBA 同 Pillow |
| TIFF | 未壓縮（同 Pillow）、`compression` 可選 LZW／Deflate／PackBits | 灰階、16 位元灰階、RGB(A)、灰階＋alpha、1 位元、CMYK 與 Pillow 的 `pil_to_array` 相同；調色盤 TIFF 不支援 |
| WebP | 內建 libwebp 1.6.0（與 Pillow 13 相同版本），lossy 品質 80、method 4；**檔案與 Pillow 逐位元組相同** | libwebp，與 Pillow 相同 |
| GIF | 每格獨立調色盤：256 色以內完全相同，否則 median cut（誤差低於 Pillow）；alpha < 128 為透明 | 第一格轉 RGBA，與 Pillow 相同 |
| AVIF | ravif（rav1e）：品質 75、speed 6（檔案大小與速度與 Pillow 的 libavif 不同） | 不支援（純 Rust 解碼器需要更新的 Rust 版本） |

`PillowWriter`（`writer="pillow"`）寫 GIF、APNG（`.png`）與動態 WebP。
其他 `pil_kwargs` 會丟出列出支援選項的 `ValueError`。
SVG／PDF 的內嵌影像不再經過 Pillow 的 zlib，與 Matplotlib 檔案中的壓縮位元組不同，
解碼後像素相同；PDF 的 256 色以內影像同樣改用索引色。

與 Pillow 13.0.0 的編碼／解碼時間（毫秒，4 vCPU，7 次中位數；JPEG 含 alpha 合成）：

| 畫布 | 格式 | Pillow 寫 | Rust 寫 | Pillow 讀 | Rust 讀 |
| --- | --- | ---: | ---: | ---: | ---: |
| 800 × 600 | JPEG | 2.8 | 3.1 | 2.0 | 1.4 |
| 800 × 600 | TIFF | 1.4 | 0.5 | 0.8 | 0.2 |
| 800 × 600 | WebP | 29.3 | 30.3 | 5.3 | 3.9 |
| 800 × 600 | GIF | 7.3 | 9.4 | 1.9 | 2.9 |
| 2400 × 1800 | JPEG | 28.7 | 16.5 | 18.4 | 11.9 |
| 2400 × 1800 | TIFF | 9.8 | 8.0 | 14.7 | 5.3 |
| 2400 × 1800 | WebP | 213.2 | 235.3 | 46.7 | 24.3 |
| 2400 × 1800 | GIF | 66.6 | 85.5 | 11.4 | 17.8 |

檔案大小：JPEG、TIFF、WebP 與 Pillow 相同（WebP 逐位元組相同）；GIF 的調色盤不同，大小相差 1%～25%。
WebP 的 libwebp 為了可攜只編譯 SSE2 版本，比 Pillow 慢約 5%～10%。

### PNG 存檔

所有 PNG 檔（`savefig`、`imsave`、`AxesImage.write_png`、色彩對應表預覽）都由 Rust 編碼，
不論是否安裝 Pillow。每列以 libpng／Pillow 的準則選擇濾波（AVX2／SSE2 向量化），
以 zlib-rs 壓縮，預設與 Pillow 相同的 zlib 等級 6；資料切成 256 KiB 區段在多個執行緒上壓縮，
接成單一 zlib 串流，檔案與執行緒數無關。`savefig` 直接從 renderer 緩衝區編碼，不再複製畫布。
`pil_kwargs` 的 `compress_level`、`optimize`、`compress_type`、`dpi` 由 Rust 處理，不需要 Pillow。

9 張常見圖（640 × 480～2400 × 1800）只量編碼、4 vCPU：

| 編碼器 | 合計時間 | 合計大小 |
| --- | ---: | ---: |
| Pillow（Matplotlib，zlib 等級 6） | 724.7 ms | 3,150 kB |
| 0.0.4 的 `savefig`（`png` crate 最快模式） | 25.8 ms | 6,301 kB |
| **本版預設（等級 6）** | **75.2 ms（9.6×）** | **3,061 kB** |
| 本版，`pil_kwargs={"compress_level": 1}` | 23.1 ms（31×） | 4,931 kB |

`savefig` 全程：2400 × 1800 的圖 69.3 → 47.2 ms、檔案 1,020 → 602 kB；
800 × 600 的圖 13.2 → 14.7 ms、檔案小 20%。逐張數據、方法與驗證見
[PNG 存檔效能報告](docs/benchmarks/png-save.md)。

```bash
python tests/bench/png_save.py --output tests/output/png-save
```

### 5,400 個箱形圖壓測

新增 [`tests/bench/boxplots.py`](tests/bench/boxplots.py)：單一 Axes 放入 30 組、
每組 180 個箱形圖，每箱 100 個隨機樣本，每組不同顏色。
0.0.1 初版與 Matplotlib 的五輪比較中，首次繪製為 4.299 → 0.312 秒（13.76×）；
建立圖形加首次繪製為 33.074 → 33.175 秒（約相同）。兩套 PNG 逐像素一致。
後續物件建立優化與原始 0.0.1 wheel 同批交錯重測：建圖中位數
**36.601 → 1.458 秒（25.10×）**，五輪各自加速 **12.47～26.21×**；
建立＋首次繪製為 **37.047 → 1.779 秒（20.83×）**。
保留全部 5,400 個箱體與 32,400 條線，PNG 仍逐像素一致，最高 RSS 中位數減少約 55%。
完整條件、範圍與重跑命令見 [壓測說明](tests/bench/README.md)。
五輪數據另存為 [可檢查的 JSON](docs/benchmarks/boxplots-0.0.2.json)。

另在官方 Matplotlib 3.11.2 上套用 Python／NumPy 實驗補丁，以相同負載量測五輪：
建圖中位數 **17.063 → 2.225 秒（7.67×）**，保留全部 37,800 個物件。
官方行程未載入本專案 Rust extension；全部版本改用相同 Pillow PNG 壓縮設定，
30 次執行的 PNG 位元組亦完全一致。分項優化與繪製對照見
[官方版優化實驗報告](docs/benchmarks/official-boxplot-optimization.md)。

同一實驗補丁另支援 **Python 3.10／Matplotlib 3.8.2**，沿用該版原始 API。
五輪建圖中位數 **23.240 → 3.033 秒（7.66×）**，建圖＋首次繪製加速 **3.38×**，
24 次執行的 PNG 位元組全部一致。安裝、使用與完整數據見
[3.8.2 相容版本報告](docs/benchmarks/official-boxplot-optimization-3.8.2.md)。

#### 0.0.3：批次建立箱形圖、Python 3.10 只有 NumPy

0.0.3 一次建立每個 `bxp` 呼叫的全部 artists（NumPy 計算座標、Rust 批次複製 handle 與 Python 物件），
並在建立期間暫停循環垃圾回收；每個箱體與線段仍是可獨立修改的物件。五輪中位數：

| 比較 | 建圖 | 建圖＋首次繪製 |
| --- | --- | --- |
| matplotlib-rs 0.0.2 → 0.0.3（Python 3.12，交錯量測） | 1.119 → **0.470 秒（2.38×）** | 1.374 → 0.705 秒（1.95×） |
| 官方 Matplotlib 3.8.2 → 0.0.3 只有 NumPy（**Python 3.10**） | 17.664 → **0.492 秒（35.9×）** | 21.986 → **0.712 秒（30.9×）** |
| 官方 Matplotlib 3.11.2 → 0.0.3（Python 3.12） | 15.006 → **0.451 秒（33.3×）** | 18.837 → 0.672 秒（28.0×） |

0.0.3 在 Python 3.10 只有 NumPy 時的畫布與 Matplotlib 3.11.2 逐像素相同；
與 3.8.2 的差異只在文字（3.8 與 3.11 的文字繪製不同），繪圖區內沒有差異像素。
Python 3.10 的最高 RSS 為 594.9（3.8.2）→ 295.5 MiB。
主機為 4 vCPU Intel Xeon 2.80GHz；數據見 [`docs/benchmarks/boxplots-0.0.3.json`](docs/benchmarks/boxplots-0.0.3.json)，
重跑方式見 [壓測說明](tests/bench/README.md#003批次建立與-python-310)。

#### 延後建立的箱形圖（lazy plot）與平行繪製（0.0.6）

`boxplot`／`bxp` 不再為每個元件建立物件：一次呼叫的座標以陣列交給 Rust 核心直接繪製，
`Line2D`／`PathPatch` 在第一次被讀取時才建立；Axes 內連續的大量線段與 patch 則以多個執行緒點陣化與混色。
同一張 5,400 箱的圖與一次呼叫 50,000 箱（各五輪中位數，秒；Matplotlib 的 50,000 箱為一輪）：

| 工作負載 | Matplotlib 3.11.2 | 0.0.5 | 延後建立 | 對 Matplotlib | 對 0.0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5,400 箱（30 次呼叫）建圖 | 14.222 | 0.348 | **0.111** | 128× | 3.1× |
| 5,400 箱（30 次呼叫）建圖＋首次繪製 | 17.538 | 0.506 | **0.165** | 106× | 3.1× |
| 5,400 箱（30 次呼叫）重繪 | 1.557 | 0.134 | **0.041** | 38× | 3.2× |
| 50,000 箱（1 次呼叫）建圖 | 132.849 | 2.250 | **0.345** | 385× | 6.5× |
| 50,000 箱（1 次呼叫）建圖＋首次繪製 | 158.527 | 3.335 | **0.527** | 301× | 6.3× |
| 50,000 箱（1 次呼叫）重繪 | 11.613 | 0.948 | **0.175** | 67× | 5.4× |

繪製完成時的最高 RSS：5,400 箱 538 → 265 → **126 MiB**，50,000 箱 4,123 → 1,504 → **211 MiB**。
畫布在 artists 尚未建立、已建立、修改後各階段都與 Matplotlib 逐像素相同。

- `result["boxes"]` 等回傳的 list 在讀取時建立該元件的 artists，`ax.get_children()`、`ax.lines[i]` 等讀取時建立全部；
  建立出來的是一般的、可獨立修改的物件。`len()`、繪製、`savefig`、autoscale、`relim`、tight／constrained layout
  與圖例不會建立它們。
- 成本是延後而非消失：50,000 箱讀取全部 artists 需 1.25 秒（只讀箱體 0.18 秒）。未修改時仍由陣列繪製；
  修改或移除其中一個 artist 後，該次呼叫的 artists 改為逐一繪製（50,000 箱重繪 0.60 秒，0.0.5 為 1.23 秒）。
- `MPLRS_LAZY=0` 在 `boxplot` 內建立全部 artists；`MPLRS_THREADS=1` 時 50,000 箱重繪為 0.31 秒。

作法、各階段的完整數據、驗證與限制見 [延後建立的箱形圖報告](docs/benchmarks/boxplots-lazy.md)，
原始數據為 [`docs/benchmarks/boxplots-lazy.json`](docs/benchmarks/boxplots-lazy.json)。

```bash
python tests/bench/boxplot_lazy.py --boxes 5400 50000 --rounds 5 --output tests/output/boxplot-lazy
```

#### 常駐執行緒、圖例與共享頂點（0.0.7）

對照 Polars 的效能作法逐項量測後，實作了有用的部分：平行迴圈改用只建立一次的執行緒；
path collection（scatter、hexbin、pcolormesh）的混色也分給所有執行緒；路徑頂點放在可共享的 buffer，
長折線繪製時不再複製；圖例的最佳位置由一次 Rust 呼叫算出，同一次繪製內不重複排版。
畫布仍與 Matplotlib 3.11.2 逐像素相同。五個全新行程的中位數：

| 工作負載 | Matplotlib | 0.0.6 | 本次 | 對 Matplotlib | 對 0.0.6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 × 2 圖、4 個預設位置的圖例，PNG 存檔 | 176.2 ms | 55.0 ms | **26.1 ms** | 6.8× | 2.1× |
| 同上，圖例固定在 `upper right` | 152.8 ms | 33.0 ms | **23.6 ms** | 6.5× | 1.4× |
| scatter，200,000 點（大小、顏色各異），首次繪製 | 2.250 s | 1.078 s | **0.703 s** | 3.2× | 1.5× |
| plot，1,000,000 點，首次繪製 | 0.079 s | 0.086 s | **0.052 s** | 1.5× | 1.7× |
| hexbin，1,000,000 點，首次繪製 | 0.137 s | 0.056 s | **0.038 s** | 3.6× | 1.5× |
| violinplot，300 組 × 2,000 筆，建圖 | 0.902 s | 0.952 s | **0.715 s** | 1.3× | 1.3× |

- 上方〈效能測試〉的四格圖（`phases.py`）：第一次 PNG 存檔 52.8 → **24.8 毫秒**、後續每次 48.6 → **26.0 毫秒**
  （Matplotlib 為 147.8 與 168.3 毫秒，七個行程的最小值）。
- 百萬點折線行程的最高 RSS 為 202 → **155 MiB**。bar、hist、boxplot 與 0.0.6 相同。
- 行程在第一次平行繪製後會保留 `MPLRS_THREADS - 1` 個閒置的執行緒；`fork` 的子行程會建立自己的執行緒。
- 量測後**沒有採用**的：mimalloc 配置器（頂點不再複製後只剩 0～10%，卻多用 5～36 MiB 記憶體，
  預設參數下全新行程的首次繪製還會變慢）與整個套件以 AVX2 編譯（0.86～1.04 倍）。

逐項作法、24 個案例的完整數據、驗證與限制見 [報告](docs/benchmarks/threads-legends-lines.md)，
原始數據為 [`docs/benchmarks/threads-legends-lines.json`](docs/benchmarks/threads-legends-lines.json)。

```bash
python tests/bench/legends.py --rounds 5 --output tests/output/legends
```

#### 延後建立的折線與圖例的最佳位置

`ax.plot(Y)` 這類一次畫出 32 條以上（每條最多 1,000 點）的呼叫，與延後建立的箱形圖、長條圖相同：
資料以陣列交給 Rust 核心直接繪製，`Line2D` 在第一次被讀取時才建立。圖例的預設位置 `loc="best"`
也不再為了找位置而建立尚未建立的長條、箱形圖元件與線條，改由它們的陣列一次轉換座標後交給 Rust 計算。
畫布仍與 Matplotlib 3.11.2 逐像素相同。建立＋首次繪製，五個全新行程的中位數（秒）：

| 工作負載 | Matplotlib | `70a5e94` | 本次 | 對 Matplotlib | 對 `70a5e94` |
| --- | ---: | ---: | ---: | ---: | ---: |
| plot，2,000 條 × 100 點 | 0.586 | 0.378 | **0.161** | 3.6× | 2.3× |
| plot，500 條＋1 條有標籤的線，圖例 `loc="best"` | 0.216 | 0.168 | **0.120** | 1.8× | 1.4× |
| bar，20,000 根，圖例 `loc="best"` | 8.595 | 0.548 | **0.098** | 88× | 5.6× |
| boxplot，1,000 箱＋1 條有標籤的線，圖例 `loc="best"` | 2.920 | 0.305 | **0.116** | 25× | 2.6× |

- `plot` 回傳的 list 在讀取時建立全部線條（2,000 條約 0.01 秒），`ax.lines[i]`、`ax.get_children()` 亦同；
  `len()`、繪製、`savefig`、tight／constrained layout、`relim` 與不含這些線條的圖例不會建立它們。
- 只給標籤的圖例（`ax.legend(["a", "b"])`）依子物件順序取 handle，現在會建立尚未建立的物件，與 Matplotlib 取到相同的 handle
  （原本會跳過延後建立的箱形圖元件）。
- 物件由 Axes 的裁切框裁切即可延後建立，裁切框與 Axes 的框因浮點捨入相差一點時（隨機抽樣的圖大小中約 8～15%）也一樣；
  tight／constrained layout 只建立可能改變版面的物件（見下一節）。`MPLRS_LAZY=0` 可停用延後建立。

作法、完整數據、驗證與限制見 [報告](docs/benchmarks/lazy-lines-legend.md)，
原始數據為 [`docs/benchmarks/lazy-lines-legend.json`](docs/benchmarks/lazy-lines-legend.json)。

```bash
python tests/bench/lazy_lines.py --rounds 5 --output tests/output/lazy-lines
```

#### 集合繪製、圓餅圖、填色、長條標籤與版面的延後建立

scatter 等集合由多個執行緒繪製時，每個執行緒重複使用 stroke 產生器與曲線緩衝，不再等待配置器的鎖；
圓餅圖只為可能有極值的扇形計算弧的極值；小提琴圖沒有分位數時略過 percentile；`fill_between` 與 `stackplot`
的多邊形與資料範圍改由 Rust 產生；`bar_label` 由第一個標籤複製其他標籤。延後建立的線條、長條與箱形圖元件在
裁切框因捨入與 Axes 的框不相等時也延後建立，tight／constrained layout 只建立可能改變版面的物件。
畫布仍與 Matplotlib 3.11.2 逐像素相同。五個全新行程的中位數（秒）：

| 工作負載 | Matplotlib | 0.1.2 | 本次 | 對 Matplotlib | 對 0.1.2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| scatter，200,000 點（大小、顏色各異），首次繪製 | 1.757 | 0.574 | **0.446** | 3.9× | 1.3× |
| pie，500 個扇形，建圖 | 0.214 | 0.087 | **0.038** | 5.6× | 2.3× |
| fill_between，1,000,000 點，建圖 | 0.119 | 0.088 | **0.051** | 2.3× | 1.7× |
| bar_label，2,000 根長條，建圖＋首次繪製 | 1.637 | 0.592 | **0.521** | 3.1× | 1.1× |
| bar，20,000 根＋`tight_layout`，建圖＋首次繪製（裁切框有捨入差異的圖大小） | 10.093 | 2.762 | **0.116** | 87× | 24× |
| boxplot，1,000 箱＋constrained layout，建圖＋首次繪製（同一圖大小） | 3.763 | 1.205 | **0.558** | 6.7× | 2.2× |

- violinplot 與 stackplot 的建圖快 1.1～1.2 倍；fill_between 與 stackplot 的重繪與 0.1.2 相同。
- `bar_label` 的標籤仍由 Python 繪製（每個約 0.15 毫秒，Matplotlib 約 0.39 毫秒），所以總時間只快 1.1 倍。
- 量測後**沒有採用**的：renderer 本身的單執行緒繪製也重用 stroke 產生器。單執行緒的 scatter 約快 3%，
  但 1,000,000 點 fill_between 的重繪約慢 10%（部分行程慢到 30%）；執行的指令數相同，差別來自程式碼的位置。

作法、完整數據、驗證與限制見 [報告](docs/benchmarks/scatter-pie-fill-labels.md)，
原始數據為 [`docs/benchmarks/scatter-pie-fill-labels.json`](docs/benchmarks/scatter-pie-fill-labels.json)。

```bash
python tests/bench/labels_layout.py --rounds 5 --output tests/output/labels-layout
```

## 開發與重跑測試

```bash
python -m pip install 'maturin>=1.5,<2' 'matplotlib==3.11.2'
python -m pip install -e .

# 編譯並把 extension 放入 Python 原始碼目錄（Linux；Windows 請在 Git Bash 執行）。
sh scripts/dev_build.sh --locked
export PYTHONPATH="$PWD/python"
export MPLBACKEND=Agg

sh scripts/test_rust.sh

# 這些測試檔是可直接執行的比較程式，請逐一執行並檢查退出碼。
for test in tests/unit/test_*.py tests/lowlevel/diff_*.py tests/model/first_plot.py; do
    python "$test" || exit 1
done
COMPARE_VECTOR=svg,pdf,eps COMPARE_STABLE_EPS=1 python tests/compare/compare.py

# Python 3.10、只有 NumPy 的環境（參考端使用上面的 Python 與套件）：
python3.10 -m venv /tmp/numpy-only && /tmp/numpy-only/bin/pip install numpy
PYTHON=/tmp/numpy-only/bin/python sh scripts/dev_build.sh --locked
NUMPY_ONLY_PYTHON=/tmp/numpy-only/bin/python python tests/unit/test_numpy_only.py
COMPARE_RS_PYTHON=/tmp/numpy-only/bin/python COMPARE_DECODE_IMAGES=1 \
    COMPARE_VECTOR=svg,pdf,eps COMPARE_STABLE_EPS=1 python tests/compare/compare.py
```

Rust 單元測試的 PyO3／libpython 連結方式、官方 gallery 的取得與執行方式，
以及測試限制見 [驗證報告](docs/releases/0.0.1.md)。
測試結果請使用新的輸出目錄，並依實際像素差異及退出碼判斷。

建置 wheel 與 source distribution：

```bash
maturin build --release --locked --out dist
maturin sdist --out dist
```

## CI 與版本發布

GitHub Actions 在 push／PR 執行 Linux 上 Python 3.11～3.15、Windows 上 Python 3.11／3.14／3.15 的 Rust、單元、底層與四格式圖形比較，
並另以 **Python 3.10 只安裝 NumPy** 的環境對 Matplotlib 3.11.2 跑同一套比較（含 NumPy 1.25.2 最低版本）。
推送 `vX.Y.Z` 標籤後，發布流程會檢查版本一致性、執行測試、建置 CPython 3.10～3.15 的 Linux 與 Windows wheel 及 sdist、
在只有 NumPy 的乾淨環境驗證 wheel，並與 0.0.1 基準版交錯量測 5,400 個箱形圖。
必須像素一致且建圖中位數至少加速 10 倍，才能發布 GitHub Release。
GitHub Release 成功後，PyPI 流程會沿用同一組已驗證的套件，以 Trusted Publishing 發布。
完整流程、首次授權設定與本機入口見 [CI／CD 說明](docs/CI.md)。

## 授權

依 [`PSF-2.0`](licenses/LICENSE_MATPLOTLIB) 授權；
本專案包含由 Matplotlib 衍生的 Python 程式碼與資料，保留其授權及版權聲明。
內建的第三方程式碼各依其授權：cycler（[BSD](licenses/LICENSE_CYCLER)）、
pyparsing（[MIT](licenses/LICENSE_PYPARSING)）、python-dateutil（[Apache-2.0／BSD](licenses/LICENSE_DATEUTIL)）、
six（[MIT](licenses/LICENSE_SIX)）、qhull（[Qhull](licenses/LICENSE_QHULL)）、
經 libwebp-sys 編譯的 libwebp（[BSD-3-Clause 與專利授權](licenses/LICENSE_LIBWEBP)）；
JPEG 編碼器 jpeg-encoder 部分源自 Independent JPEG Group 的程式（IJG 授權），
AVIF 編碼使用 rav1e（BSD-2-Clause 與 AOMedia 專利授權）；
Rust 移植的 kiwi 與 ContourPy mpl2014 演算法分別依 [BSD](licenses/LICENSE_KIWISOLVER) 與
[BSD-3-Clause](licenses/LICENSE_CONTOURPY)。
