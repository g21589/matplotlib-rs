<h1 align="center">
  <img src="docs/brand/wordmark.svg" width="420" alt="matplotlib-rs">
</h1>

<p align="center">
  Matplotlib 的 Python API，Rust 繪圖核心。<br>
  <a href="https://pypi.org/project/matplotlib-rs/">PyPI</a> ·
  <a href="docs/benchmarks/comparison.md">效能實測</a> ·
  <a href="docs/guide.zh-TW.md">使用指南</a> ·
  <a href="https://github.com/g21589/matplotlib-rs/releases">版本紀錄</a> ·
  <a href="README.md">English</a>
</p>

## 執行現有程式

保留原有的 `pyplot` 呼叫和繪圖程式碼。安裝後，直接用下列指令執行你的腳本。

```bash
python -m pip install matplotlib-rs
python -m matplotlib_rs plot.py
```

需要 **Python 3.10 以上**，執行時只依賴 **NumPy 1.25 以上**。Linux（glibc 2.28 以上）與 Windows 的 x86-64 平台提供 CPython 3.10～3.15 預編譯套件。

若要在 Python 程式裡切換，請在匯入 `matplotlib` 或 `mpl_toolkits` 前呼叫 `install()`。

```python
import matplotlib_rs
matplotlib_rs.install()

import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot([1, 4, 2, 6], "o-", color="#087e83")
fig.savefig("plot.png", dpi=150)
plt.close(fig)
```

新程式也可以直接使用 `import matplotlib_rs.pyplot as plt`。

GitHub 整合版可直接用預先計算的統計欄位產生[大量箱形圖報表](docs/guide.zh-TW.md#大量箱形圖報表)，一次輸出有、無規格線的兩張 PNG。

## 速度與記憶體

以 **matplotlib-rs 0.1.2** 對照 **原版 Matplotlib 3.11.2**，官方索引的 37 種圖表全都逐像素一致。29 種首次繪製較快，27 種峰值記憶體較低。較慢的 8 種都是 3D 圖。

各圖種的速度比中位數為 **1.40×**，峰值記憶體節省率中位數為 **5.2%**。

| 圖表 | 速度比 | 峰值記憶體 |
| --- | ---: | ---: |
| 長條圖 · 2 萬根 | **483.68×** | 減少 73.7% |
| 二維直方圖 · 200 萬點 | **4.00×** | 減少 39.6% |
| 散佈圖 · 20 萬點，大小與顏色各異 | **2.24×** | 增加 18.5% |
| 散佈圖 · 100 萬點，大小與顏色相同 | **3.97×** | 減少 18.2% |
| 折線圖 · 100 萬點 | **1.46×** | 增加 11.3% |
| 3D 長條圖 · 400 根 | **0.80×** | 增加 9.0% |

以 2 萬根長條為例，首次繪製從 **14.26 秒縮短到 29.5 毫秒**，峰值記憶體從 **266.4 降到 70.1 MiB**。Rust 核心能直接從陣列繪製長條，等程式讀取個別長條時才建立對應的 Python 物件。

速度比小於 1× 代表較慢。測試使用 Linux，CPU 配額為 2 核。兩套實作各用 5 個獨立行程，取中位數。計時涵蓋建立圖表到 Agg 首次繪製完成（800 × 600），排除匯入套件與產生資料的時間。峰值記憶體包含這兩個階段。

<details>
<summary>展開 37 種圖表的速度與峰值記憶體比較圖</summary>

![37 種圖表的速度比與峰值記憶體節省率，負值代表使用更多記憶體](docs/benchmarks/comparison.png)

</details>

[全部 37 種圖表、8 個變體與 61 支腳本](docs/benchmarks/comparison.md) · [各輪原始數據](docs/benchmarks/comparison.json)

## 相容性

測試以非互動式繪圖為主，統一使用 `text.hinting: no_hinting`。原版預設的字型微調可能影響文字與排版；0.1.3 只剩 STIX 等由 FreeType autohint 的字型與 CFF 字型會受影響。另測的 [61 支腳本](docs/benchmarks/comparison.md#scripts)中，0.1.2 有 59 支輸出一致，1 支單色文字有差異，1 支在對齊標題時失敗。

選用套件、影像格式、分組箱形圖、環境設定與開發方式詳見[使用指南](docs/guide.zh-TW.md)。

本專案獨立開發，與 Matplotlib 團隊無隸屬關係。採用 [PSF-2.0](licenses/LICENSE_MATPLOTLIB) 授權，並保留[第三方授權聲明](docs/guide.zh-TW.md#授權)。
