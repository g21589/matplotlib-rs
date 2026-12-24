# matplotlib-rs 使用指南

[快速開始](../README.zh-TW.md) · [English](guide.md) · [速度與記憶體實測](benchmarks/comparison.md)

[安裝](#安裝) · [分組箱形圖](#用已計算的統計值畫分組箱形圖) · [大量箱形圖報表](#大量箱形圖報表) · [功能與相容性](#功能與相容性) · [設定](#設定) · [影像檔](#影像檔) · [開發](#開發與重跑測試) · [授權](#授權)

## 安裝

需要 Python 3.10 以上；唯一的執行期依賴是 NumPy 1.25 以上。
Linux x86_64（glibc 2.28 以上）與 Windows x86_64 的 CPython 3.10～3.15 可直接安裝預編譯 wheel：

```bash
python -m pip install --upgrade matplotlib-rs==0.1.4
python -m pip list   # 只會多出 matplotlib-rs 與 numpy
```

PyPI 與 [GitHub Release](https://github.com/g21589/matplotlib-rs/releases/tag/v0.1.4) 使用完全相同的已測試套件；
Release 另附 source distribution、效能原始紀錄與 `SHA256SUMS`。
發布流程在只有 NumPy 的乾淨環境測試每個 wheel；CI 實測 Linux x86_64 與 Windows x86_64（3.11、3.14、3.15），macOS 等其他平台尚未驗證。

從 release 原始碼安裝：

```bash
git clone --branch v0.1.4 https://github.com/g21589/matplotlib-rs.git
cd matplotlib-rs
python -m venv .venv
source .venv/bin/activate   # Windows（Git Bash）：source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install .
```

需要 Rust stable 工具鏈與本機 C 編譯器（Linux 上的 `cc`／gcc；Windows 為 MSVC），
pip 會透過 maturin 編譯 Rust extension 與內建的 qhull。
發布流程、驗證方式與首次授權設定見 [CI／CD 說明](CI.md#pypi-發布)。

Matplotlib 原本依賴的套件改由本專案提供，不需另外安裝：

| Matplotlib 依賴 | matplotlib-rs 0.1.4 的作法 |
| --- | --- |
| cycler、pyparsing、python-dateutil（含 six） | 純 Python，原樣內建於 `matplotlib_rs._vendor`（`tools/vendor_deps.py` 可重現）；已安裝的 cycler 會優先使用 |
| kiwisolver（constrained layout） | Rust 移植 kiwi 1.5 求解器，運算順序與 kiwi 相同 |
| ContourPy（等高線） | Rust 移植預設的 `mpl2014` 演算法，頂點逐位元相同 |
| qhull（Delaunay 三角網格） | 內建並編譯 Matplotlib 使用的 qhull 8.0.2，三角形順序相同 |
| Pillow（影像檔讀寫、PDF／SVG 內嵌影像、`PillowWriter`） | **完全不使用 Pillow**：PNG、JPEG、TIFF、GIF、WebP、AVIF（只寫）由 Rust 讀寫，預設值與 `pil_kwargs` 同 Pillow，見下方〈影像檔〉 |
| fontTools、packaging | 只有 Type 42 字型嵌入需要 fontTools；packaging 改為內建版本解析 |

即使已安裝 Pillow，本套件自身的工作也不會匯入它；傳入的 PIL 影像物件仍可用於 `imshow` 等。
原版的 `import matplotlib` 會匯入 `PIL.Image` 與 `PIL.PngImagePlugin`，為原版寫的腳本可能只 `import PIL` 就讀取這兩個屬性；
呼叫 `install()` 後，本套件會在腳本第一次讀取時才匯入它們。
下列功能仍需選用套件（`pip install "matplotlib-rs[full]"`），缺少時會丟出說明用途的 `ImportError`：
`pdf.fonttype`／`ps.fonttype` 設為 42 需要 fontTools；`contour.algorithm` 為
`serial`／`threaded`／`mpl2005` 需要 ContourPy。usetex、GUI 後端與影片輸出需要的外部程式不變。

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

![A、B 兩組各有兩個同色箱體，每箱下方的文字標籤旋轉 90°](grouped-bxp.png)

- 箱體涵蓋 `q1` 到 `q3`，黑線表示中位數 `q2`，白點表示平均值 `mean`，上下鬚端為 `max` 和 `min`。設定 `showmeans=False` 可隱藏白點並省略 `mean`。額外欄位如 `std` 不參與繪製。
- 省略 `colors` 時依座標軸的色彩循環配色，也可指定各組的填色。組內相鄰箱體的中心距離為 1，`gap` 設定組間額外距離（預設 0.5），`widths` 設定箱寬（預設 0.65）。
- 每個 `label` 都會顯示在 X 軸並旋轉 90°。標籤密集時可加寬畫布，或在存檔前用 `ax.set_xlim(0.5, 50.5)` 放大局部。用 `ax.tick_params(axis="x", labelsize=8)` 可一次調整字級。使用中文標籤時，請選擇已安裝且支援中文的字型。
- 回傳值與 `bxp` 一樣，包含按繪圖順序排列的物件清單。大量繪圖時建議直接傳入 `colors`，需要單獨修改時仍可透過 `artists["boxes"]` 取得箱體。

## 大量箱形圖報表

0.1.4 新增 `matplotlib_rs.bxp_report.render`，可直接傳入已排好順序的箱形圖統計欄位。
Rust Agg 核心會批次繪製所有箱體和鬚線，省去逐箱建立 Python 物件的開銷。

```python
from pathlib import Path

import numpy as np
from matplotlib_rs.bxp_report import render

rng = np.random.default_rng(24)
center = rng.normal(50, 1.5, 100_000)
boxes = dict(whislo=center-3, q1=center-1, med=center, q3=center+1,
             whishi=center+3, color=np.arange(len(center)) // 2500 % 10,
             upper_band=55, lower_band=45, upper_spec=60, lower_spec=40,
             upper_monitor=58, lower_monitor=42)
for name, png in render(boxes, {"value": rng.normal(50, 2, 300)}).items():
    Path(name + ".png").write_bytes(png)
```

左圖依輸入順序繪製全部箱體，右圖呈現同一個 Y 軸範圍的觀測值。輸出是兩張 1600 × 400 的 PNG 位元組。
`chart_without_spec` 包含上下帶線，`chart_with_spec` 另含規格線與監控線。未提供規格線及監控線時，兩張圖相同。
選填欄位可用單一數值或與所屬資料等長的陣列。

| 欄位 | 用途 |
| --- | --- |
| `color` | 以 0 到 9 的整數指定 tab10 箱體顏色 |
| `section`、`block`、`segment`、`highlight` | 區段名稱、分組框線與醒目底色 |
| `series` | 各條線的群組鍵，可傳入單一欄位或多欄組成的 tuple |
| `label` | 刻度文字或接受從 0 開始列索引的函式 |

使用 `png="fast"` 可減少壓縮時間，解碼後像素相同。資料不可為空，統計值必須有限且依序排列。固定版型不支援數學文字或需要科學記號偏移的範圍，遇到這類輸入會拋出 `matplotlib_rs.bxp_report.Unsupported`。
若需要編輯圖形、輸出向量圖、自訂樣式或對數座標，請使用 `Axes.bxp`。

一般的 Agg `Axes.bxp` 使用垂直箱體、位置 1 到 N、`patch_artist=True`、`showcaps=False` 和
`showfliers=False` 時，核心會在樣式與裁切範圍相容時自動批次繪製。其他情況沿用原有繪製流程，仍可修改繪圖物件。
完整報表與一般 `Axes.bxp` 的效能不同，測試方式見[效能量測](../tests/bench/README.md)。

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

[CI](CI.md) 以目前分支的原始碼測試 PNG、SVG、PDF 與 EPS，另檢查只安裝 NumPy 的環境。
[速度與記憶體實測](benchmarks/comparison.md) 使用 PyPI 發行版。兩者的程式版本可能不同。

### 文字與排版差異

- **字型微調**。matplotlib-rs 移植了 FreeType 的 TrueType bytecode 直譯器，但沒有移植 autohinter 與 CFF hinter；原版 FreeType 用到這兩者時，matplotlib-rs 不做 hinting。原版在 `text.hinting` 為 `force_autohint` 或 `auto` 時使用 autohinter；設為 `default` 或 `either` 時，沒有 hinting 程式的 TrueType 字型也會用 autohinter，例如 STIX（mathtext 的 `stix` 字型組會用到，其他字型組的部分符號也是）。CFF 格式的 OpenType 字型則使用 CFF hinter。這些情況下字形可能相差一兩個像素，影響 tight layout 等依文字大小計算的位置。其他情況，例如內建的 DejaVu 與 Computer Modern 字型，任何設定下都與原版一致。比對時將 `text.hinting` 設為 `no_hinting`。
- **點陣字**。部分 Windows 與中日韓字型內嵌特定大小的點陣字形。這些大小下，原版 Matplotlib 3.11.2 可能在 Agg 輸出中遺失文字。matplotlib-rs 的繪圖器使用字形外框，`FT2Font` API 則依 FreeType 的方式使用點陣字。
- **標題位置**。開發版會將標題放在相關 Axes 的頂端 x 軸之上。若多個 y 軸的偏移文字都與標題重疊，走訪 Axes 的順序會影響最後的標題高度，兩套實作可能選到不同的偏移文字。

## 設定

| 環境變數 | 預設值 | 用法 |
| --- | --- | --- |
| `MPLRS_THREADS` | 可用核心數，最多 8 | 設為 `1` 關閉平行處理。 |
| `MPLRS_REDRAW_CACHE` | 未設定 | 設為 `1` 重用未變更的 Agg 畫面。 |
| `MPLRS_LAZY` | `1` | 設為 `0` 立即建立箱形圖、長條圖、直方圖與多條折線的物件。 |
| `MPLRS_KIWI` | 未設定 | 設為 `kiwisolver` 使用外部求解器。 |
| `MPLRS_CONTOUR` | 未設定 | 設為 `contourpy` 使用外部的 `mpl2014` 演算法。 |
| `MPLRS_QHULL` | 未設定 | 設為 `rust` 使用 Rust 三角剖分，三角形的排列順序可能改變。 |

### 套件啟動與記憶體

匯入時會初始化 Rust 核心。呼叫 `install()` 後可直接匯入 `matplotlib.pyplot` 並指定 Agg。
NumPy、繪圖設定及相關模組會在首次存取 `rcParams` 或使用繪圖功能時按需載入。
建議在匯入前設定環境變數和設定檔路徑，批次繪圖時用 `plt.close(fig)` 關閉已完成的圖。

開發版在 Linux 的 50 個全新 CPython 3.13 行程中，從匯入到確認 Agg 後端的中位數為 **1.72 毫秒**，
最慢 2.69 毫秒。若包含建立並繪製第一張三點折線圖，總時間中位數為 177 毫秒，同一台機器上的 Matplotlib 3.11.2 為 416 毫秒。
冷啟動、快取上限及關閉圖表後的回收測試見[啟動與記憶體報告](benchmarks/startup.md)，第一張圖的時間花在哪裡見[第一張圖的時間](benchmarks/first-plot.md)。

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

折線、多邊形、規則網格與線段的優化會自動套用。首次繪製和靜態重繪的數據分列於[大量資料效能報告](benchmarks/large-redraw.md)。
官方 37 支圖種腳本從頭執行到寫出 PNG 的時間見[官方圖種報告](benchmarks/official-plot-types.md)。

### 影像檔

本套件**不使用 Pillow**（已安裝也不會匯入）：`savefig`、`imsave`、`imread`、`PillowWriter`、
SVG／PDF／PGF 的內嵌影像都由 Rust 核心處理，預設值與 Matplotlib 經 Pillow 寫出的相同。

| 格式 | 寫入（預設） | 讀取（`imread`） |
| --- | --- | --- |
| PNG | 平行壓縮，預設等級使用自製的壓縮器，檔案大小與 zlib 等級 6 相近；`compress_level`、`optimize`、`compress_type`、`pnginfo`、`icc_profile`、`exif` | 與 Matplotlib 相同的 0～1 float32（逐位元相同） |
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

更多數據見 [PNG 存檔報告](benchmarks/png-save.md)與[歷次效能測試](../tests/bench/README.md)。

## 開發與重跑測試

請準備 Rust stable、C 編譯器及 Python 3.11～3.15。在專案根目錄執行下列命令。Windows 請使用 Git Bash、MSVC，並以 `source .venv/Scripts/activate` 啟用虛擬環境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ci.txt
sh scripts/dev_build.sh --locked
sh scripts/test_rust.sh
bash scripts/ci_test.sh
```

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
完整流程、首次授權設定與本機入口見 [CI／CD 說明](CI.md)。

## 授權

依 [`PSF-2.0`](../licenses/LICENSE_MATPLOTLIB) 授權；
本專案包含由 Matplotlib 衍生的 Python 程式碼與資料，保留其授權及版權聲明。
內建的第三方程式碼各依其授權：cycler（[BSD](../licenses/LICENSE_CYCLER)）、
pyparsing（[MIT](../licenses/LICENSE_PYPARSING)）、python-dateutil（[Apache-2.0／BSD](../licenses/LICENSE_DATEUTIL)）、
six（[MIT](../licenses/LICENSE_SIX)）、qhull（[Qhull](../licenses/LICENSE_QHULL)）、
經 libwebp-sys 編譯的 libwebp（[BSD-3-Clause 與專利授權](../licenses/LICENSE_LIBWEBP)）；
JPEG 編碼器 jpeg-encoder 部分源自 Independent JPEG Group 的程式（IJG 授權），
AVIF 編碼使用 rav1e（BSD-2-Clause 與 AOMedia 專利授權）；
Rust 移植的 kiwi 與 ContourPy mpl2014 演算法分別依 [BSD](../licenses/LICENSE_KIWISOLVER) 與
[BSD-3-Clause](../licenses/LICENSE_CONTOURPY)。
