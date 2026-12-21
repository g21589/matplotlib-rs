"""
Chart Plotter 模組

負責產生 Fail Chart 的 matplotlib 圖表。
"""
import logging
import time
from itertools import cycle
from typing import Any

import matplotlib_rs as mpl
import numpy as np
import pandas as pd
from matplotlib_rs.bxp_report import Unsupported, render


CHART_DPI = 80
BG_COLOR_LIST_HEX = ["ffffff", "f7f7f7"]
D3_COLOR_LIST_HEX = [
    "1f77b4", "ff7f0e", "2ca02c", "d62728", "9467bd",
    "8c564b", "e377c2", "7f7f7f", "bcbd22", "17becf"
]
ML_LINE_STYLE = dict(linestyle="--", lw=1, color="green")
SPEC_LINE_STYLE = dict(linestyle="--", lw=1, color="black")
BAND_LINE_STYLE = dict(linestyle="-", lw=1, color="red")

logger = logging.getLogger(__name__)


# ============================================================================
# 工具函式
# ============================================================================

def RGB(r: float, g: float, b: float, a: float | None = None) -> tuple[float, ...]:
    """將 RGB 值轉換為 0-1 範圍內的浮點數"""
    if a:
        return (r/255.0, g/255.0, b/255.0, a/255.0)
    return (r/255.0, g/255.0, b/255.0)


def group_consecutive(L: list[int]) -> list[tuple[int, int]]:
    """將連續整數分組"""
    first = last = L[0]
    for n in L[1:]:
        if n - 1 == last:
            last = n
        else:
            yield first, last + 1
            first = last = n
    yield first, last + 1


def get_data_groups(data: Any, col: str, value: Any) -> list[tuple[int, int]]:
    """取得指定條件的資料群組"""
    filtered_indices = data[data[col] == value]['plotIndex'].tolist()
    return list(group_consecutive(filtered_indices))


# ============================================================================
# 繪圖函式
# ============================================================================

def plot_background(
    ax: Any,
    plot_data: Any,
    col: str,
    color_map: dict,
    expand: bool = True,
    **kwargs
) -> bool:
    """依據不同維度繪製背景"""
    for item in plot_data[col].drop_duplicates():
        if item not in color_map:
            continue
        data_groups = get_data_groups(plot_data, col, item)
        for idx, (start, stop) in enumerate(data_groups):
            if idx == 0 and start == 0.5 and expand:
                start -= 1
            if idx == len(data_groups) - 1 and start != 0.5 and expand:
                stop += 1
            ax.axvspan(start, stop, facecolor=color_map[item], **kwargs)
    return True


def plot_background_text(
    ax: Any,
    plot_data: Any,
    col: str,
    color_map: dict
) -> bool:
    """在背景上繪製文字標籤"""
    y_min, y_max = ax.get_ylim()
    for item in plot_data[col].drop_duplicates():
        for start, stop in list(get_data_groups(plot_data, col, item)):
            if item in color_map:
                t = ax.text(
                    (start + stop) / 2,
                    y_max - (y_max - y_min) / 8,
                    item,
                    fontsize=14,
                    color=color_map[item],
                    bbox={
                        "boxstyle": "round",
                        "facecolor": "gray",
                        "alpha": 0.25
                    }
                )
                t.set_zorder(999)
    return True


def redefine_x_ticks(ax: Any, xlabels: list[str], tick_count: int) -> None:
    """重新定義 X 軸刻度"""
    import numpy as np
    new_ticks = list(map(int, np.linspace(0, len(xlabels) - 1, num=tick_count)))
    new_xlabel = [xlabels[x] for x in new_ticks]
    ax.set_xticks(new_ticks)
    ax.set_xticklabels(new_xlabel, rotation=90, fontsize=12, multialignment='right')


def plot_spec_lines(ax: Any, data: Any) -> None:
    """繪製規格線"""
    ax.plot(data['plotIndex'], data['usl_val'], **SPEC_LINE_STYLE)
    ax.plot(data['plotIndex'], data['lsl_val'], **SPEC_LINE_STYLE)
    ax.plot(data['plotIndex'], data['uml_val'], **ML_LINE_STYLE)
    ax.plot(data['plotIndex'], data['lml_val'], **ML_LINE_STYLE)


def plot_bands(ax: Any, data: Any) -> None:
    """繪製頻帶線"""
    ax.plot(data['plotIndex'], data['uband'], **BAND_LINE_STYLE)
    ax.plot(data['plotIndex'], data['lband'], **BAND_LINE_STYLE)


def savefig_to_bytes(plt: Any, dpi: int = CHART_DPI) -> bytes:
    """將圖表儲存為 bytes"""
    from io import BytesIO
    figfile = BytesIO()
    fig = plt.gcf()
    fig.savefig(figfile, format="png", dpi=dpi, pil_kwargs={"compress_level": 6})
    figfile.seek(0)
    return figfile.getvalue()


# ============================================================================
# matplotlib-rs 0.1.4 批次報表
# ============================================================================

_GROUP = ("eqp_id", "strtgy_name", "ind_name")
_LIMITS = {
    "upper_spec": "usl_val",
    "lower_spec": "lsl_val",
    "upper_monitor": "uml_val",
    "lower_monitor": "lml_val",
}
_STATS = ("whislo", "q1", "med", "q3", "whishi")


def _report_columns(new, gdn):
    """將兩個 DataFrame 對應到報表欄位，保留原圖的排序、分組、箱色與線條。"""
    if not len(gdn) or not len(new):
        raise Unsupported("empty frame")

    def left(name):
        return gdn[name].to_numpy(copy=False)

    def right(name):
        return new[name].to_numpy(copy=False)

    # 已依廠區與機台排序時，不必複製整張表。
    section, block = left("ees_fab"), left("eqp_id")
    changes = np.flatnonzero((section[1:] != section[:-1]) | (block[1:] != block[:-1])) + 1
    names = [(section[i], block[i]) for i in np.r_[0, changes]]
    if any(not isinstance(a, str) or not isinstance(b, str) for a, b in names):
        raise Unsupported("non-string section or block")
    if names != sorted(names):
        gdn = gdn.sort_values(["ees_fab", "eqp_id"]).reset_index(drop=True)
        section, block = left("ees_fab"), left("eqp_id")
    # 保留 colorKey 首次出現的順序，直接傳調色盤索引。
    colors = pd.factorize(left("colorKey"), use_na_sentinel=False)[0]
    boxes = dict(
        section=section,
        block=block,
        series=tuple(left(k) for k in _GROUP),
        segment=left("chmbr_id"),
        label=left("label"),
        highlight=left("is_gdn_ir"),
        color=(colors % 10).astype(np.uint8),
        upper_band=left("uband"),
        lower_band=left("lband"),
        **{k: left(k) for k in _STATS},
        **{k: left(v) for k, v in _LIMITS.items()},
    )
    # 保留原本的日期排序與空值過濾。只產生有顯示刻度的文字。
    dates = right("chmbr_end_dt")
    if not isinstance(dates[0], str):
        raise Unsupported("timestamp type")
    if pd.isnull(right("ind_val")).any() or not np.all(dates[1:] > dates[:-1]):
        new = new[~new.ind_val.isnull()].sort_values("chmbr_end_dt").reset_index(drop=True)
        dates = right("chmbr_end_dt")
    if not len(new):
        raise Unsupported("empty observations")
    ne, nc = right("eqp_id"), right("chmbr_id")
    observations = dict(
        value=right("ind_val"),
        section=right("ees_fab"),
        series=tuple(right(k) for k in _GROUP),
        label=lambda i: f"{ne[i]}@{nc[i]}\n{dates[i][5:10].replace('/', '')}",
        **{k: right(v) for k, v in _LIMITS.items()},
    )
    return boxes, observations


# 批次報表使用固定版面。相關樣式被修改時，改走原本的 Axes 程式。
_STYLE_KEYS = """
font.family font.sans-serif font.size font.weight font.style axes.facecolor axes.edgecolor
axes.linewidth axes.grid axes.axisbelow axes.spines.top axes.spines.bottom axes.spines.left
axes.spines.right axes.formatter.useoffset axes.formatter.use_mathtext axes.formatter.limits
figure.facecolor savefig.transparent savefig.facecolor savefig.bbox lines.linewidth
lines.solid_capstyle lines.dashed_pattern lines.antialiased patch.antialiased patch.linewidth
boxplot.whiskerprops.linewidth boxplot.medianprops.linewidth boxplot.boxprops.linewidth
boxplot.vertical boxplot.showbox boxplot.showmeans boxplot.notch boxplot.meanline
axes.unicode_minus axes.formatter.min_exponent axes.formatter.offset_threshold
axes.formatter.use_locale axes.prop_cycle lines.scale_dashes lines.dash_capstyle
lines.markeredgewidth lines.dash_joinstyle xtick.bottom xtick.top xtick.labelbottom ytick.left
ytick.right ytick.labelleft xtick.minor.visible ytick.minor.visible xtick.labelcolor
ytick.labelcolor path.simplify path.simplify_threshold text.hinting text.hinting_factor
text.kerning_factor text.parse_math xtick.color ytick.color xtick.major.width
ytick.major.width xtick.major.size ytick.major.size xtick.major.pad ytick.major.pad
xtick.direction ytick.direction xtick.labelsize ytick.labelsize legend.fontsize
legend.framealpha legend.fancybox legend.facecolor legend.edgecolor legend.frameon
legend.labelcolor legend.handlelength legend.borderpad legend.borderaxespad
legend.handletextpad legend.labelspacing text.color text.antialiased text.usetex
scatter.marker path.snap
""".split()


def _check_report_style(plotter):
    if (
        CHART_DPI != 80
        or plotter.d3_colors_rgb != _DEFAULT_D3
        or plotter.bg_colors_rgb != _DEFAULT_BG
        or SPEC_LINE_STYLE != dict(linestyle="--", lw=1, color="black")
        or ML_LINE_STYLE != dict(linestyle="--", lw=1, color="green")
        or BAND_LINE_STYLE != dict(linestyle="-", lw=1, color="red")
    ):
        raise Unsupported("modified chart template")
    for key in _STYLE_KEYS:
        if key in mpl.rcParamsDefault and mpl.rcParams[key] != mpl.rcParamsDefault[key]:
            raise Unsupported(f"non-default rcParams[{key!r}]")


# ============================================================================
# ChartPlotter 類別
# ============================================================================

class ChartPlotter:
    """負責產生 fail chart 圖表的類別"""

    def __init__(self, *, png="exact", backend="auto", strict=False):
        """預設使用批次報表。選 original 可用原流程比對，strict=True 可禁止自動回退。"""
        if png not in ("exact", "fast"):
            raise ValueError("png must be 'exact' or 'fast'")
        if backend not in ("auto", "batch", "original"):
            raise ValueError("backend must be 'auto', 'batch' or 'original'")
        self.png = png
        self.backend = backend
        self.strict = strict
        self.backend_used = None
        self.fallback_reason = None
        self.d3_colors_rgb: list[tuple[float, ...]] = [
            tuple(int(h[i:i+2], 16)/255 for i in (0, 2, 4))
            for h in D3_COLOR_LIST_HEX
        ]
        self.bg_colors_rgb: list[tuple[float, ...]] = [
            tuple(int(h[i:i+2], 16)/255 for i in (0, 2, 4))
            for h in BG_COLOR_LIST_HEX
        ]

    def plot(
        self,
        new_plot_df: Any,
        gdn_plot_df: Any
    ) -> dict[str, bytes]:
        """
        產生帶有/不帶有規格線的圖表

        Args:
            new_plot_df: NEW Tool 的 UChart 資料 (pandas DataFrame)
            gdn_plot_df: Golden Tool 的 presum 資料 (pandas DataFrame)

        Returns:
            包含 'chart_without_spec' 和 'chart_with_spec' 的字典
        """

        st = time.perf_counter()
        self.backend_used = self.fallback_reason = None

        # 優先整批輸出兩張 PNG，省去每個箱子的 Python 物件與兩次 savefig。
        if self.backend != "original":
            try:
                _check_report_style(self)
                boxes, observations = _report_columns(new_plot_df, gdn_plot_df)
                images = render(boxes, observations, png=self.png)
            except Unsupported as exc:
                self.fallback_reason = str(exc)
                if self.strict or self.backend == "batch":
                    raise
                logger.debug("Using original chart renderer: %s", exc)
            else:
                self.backend_used = "batch"
                logger.info("PlotTime: %.2f sec", time.perf_counter() - st)
                return images

        self.backend_used = "original"
        # 資料準備
        gdn_plot_df = gdn_plot_df.sort_values(['ees_fab', 'eqp_id']).reset_index(drop=True)
        gdn_plot_df['eqp_ch'] = gdn_plot_df['eqp_id'].astype(str) + '@' + gdn_plot_df['chmbr_id'].astype(str)
        gdn_plot_df['plotIndex'] = [i + 0.5 for i in range(len(gdn_plot_df))]
        gdn_plot_df['fliers'] = gdn_plot_df['fliers'].apply(lambda x: np.float64(str(x).split(r'\F')))

        # 建立 Color Map
        box_color_map = {
            key: color for key, color in
            zip(gdn_plot_df.colorKey.drop_duplicates(), cycle(self.d3_colors_rgb))
        }
        bg_color_map = {
            key: color for key, color in
            zip(gdn_plot_df.ees_fab.drop_duplicates(), cycle(self.bg_colors_rgb))
        }
        text_color_map = {
            key: color for key, color in
            zip(gdn_plot_df.ees_fab.drop_duplicates(), cycle([RGB(0, 0, 0)]))
        }
        eqp_ch_color_map = {
            key: color for key, color in
            zip(gdn_plot_df.eqp_ch.drop_duplicates(), cycle(self.bg_colors_rgb))
        }

        # 特殊顏色映射
        gdn_tool_color_map = {0: RGB(247, 240, 120)}
        ir_tool_color_map = {True: RGB(255, 231, 231)}

        bxp_stats = (
            gdn_plot_df[[
                'label', 'mean', 'iqr', 'cilo', 'cihi', 'whishi',
                'whislo', 'fliers', 'q1', 'med', 'q3'
            ]]
            .to_dict(orient='records')
        )

        new_plot_df = new_plot_df[~new_plot_df.ind_val.isnull()]
        new_plot_df = new_plot_df.sort_values('chmbr_end_dt').reset_index(drop=True)
        new_plot_df['plotIndex'] = range(len(new_plot_df))
        new_plot_df['lband'] = gdn_plot_df['lband'].iloc[0]
        new_plot_df['uband'] = gdn_plot_df['uband'].iloc[0]

        new_tool_xlabel = list(
            new_plot_df['eqp_id'] + '@' + new_plot_df['chmbr_id'].astype(str) + '\n' +
            new_plot_df['chmbr_end_dt'].str.slice(5, 10).str.replace('/', '')
        )

        # 計算 Y 軸範圍
        y_min = min(
            gdn_plot_df[['q1', 'whislo', 'lband']].min().min(),
            np.nanmin(new_plot_df.ind_val.values)
        )
        y_max = max(
            gdn_plot_df[['q3', 'whishi', 'uband']].max().max(),
            np.nanmax(new_plot_df.ind_val.values)
        )
        y_range = (y_max - y_min) / 2 * 1.05
        y_range = 1E-10 if y_range == 0.0 else y_range
        y_mean = (y_max + y_min) / 2
        y_min, y_max = y_mean - y_range, y_mean + y_range

        # ===== 圖表: With/Without Spec =====
        chart_without_spec, chart_with_spec = self._plot_charts(
            gdn_plot_df, new_plot_df, bxp_stats,
            box_color_map, bg_color_map, text_color_map, eqp_ch_color_map,
            ir_tool_color_map, gdn_tool_color_map, y_min, y_max, new_tool_xlabel
        )

        logger.info("PlotTime: %.2f sec", time.perf_counter() - st)

        return {
            "chart_without_spec": chart_without_spec,
            "chart_with_spec": chart_with_spec
        }

    def _plot_charts(
        self,
        gdn_plot_df: Any,
        new_plot_df: Any,
        bxp_stats: list[dict],
        box_color_map: dict,
        bg_color_map: dict,
        text_color_map: dict,
        eqp_ch_color_map: dict,
        ir_tool_color_map: dict,
        gdn_tool_color_map: dict,
        y_min: float,
        y_max: float,
        new_tool_xlabel: list[str],
    ):
        """繪製不帶規格線的圖表"""

        import matplotlib_rs
        matplotlib_rs.use("agg")

        import matplotlib_rs.pyplot as plt
        from matplotlib_rs import gridspec
        from matplotlib_rs.lines import Line2D

        fig = plt.figure(figsize=(20, 5))
        gs = gridspec.GridSpec(
            1, 2,
            width_ratios=[37, 3],
            left=0.04, right=0.99, top=0.95, bottom=0.38,
            wspace=0.035, hspace=0
        )
        group_ax = plt.subplot(gs[0])
        new_ax = plt.subplot(gs[1])

        plt.autoscale(False)
        group_ax.autoscale(False)
        new_ax.autoscale(False)
        group_ax.use_sticky_edges = False

        bxp_style = {
            "edgecolor": "black",
            "facecolor": "black"
        }
        default_style = {
            "color": "black"
        }

        bplot = group_ax.bxp(
            bxp_stats,
            showfliers=False,
            showcaps=False,
            patch_artist=True,
            boxprops=bxp_style,
            whiskerprops=default_style,
            flierprops=default_style,
            meanprops=default_style,
            medianprops=default_style,
            capprops=default_style
        )

        for patch, key in zip(bplot['boxes'], gdn_plot_df['colorKey']):
            patch.set_color(box_color_map[key])

        # align to same scale
        group_ax.set_ylim([y_min, y_max])
        new_ax.set_ylim([y_min, y_max])

        plot_background(group_ax, gdn_plot_df, 'eqp_ch', eqp_ch_color_map,
                        expand=False, edgecolor='0.15', linewidth=1, fill=False)
        plot_background(group_ax, gdn_plot_df, 'ees_fab', bg_color_map,
                        expand=False, edgecolor='0.25', linewidth=2, alpha=0.75)
        plot_background(group_ax, gdn_plot_df, 'is_gdn_ir', ir_tool_color_map,
                        expand=False, edgecolor='1.0', linewidth=0, alpha=0.7)

        plot_background_text(group_ax, gdn_plot_df, 'ees_fab', text_color_map)

        if len(gdn_plot_df) > 30:
            redefine_x_ticks(
                group_ax,
                [''] + [i['label'] for i in bxp_stats],
                max(min(30, int(len(gdn_plot_df)/4)), 1)
            )
        else:
            group_ax.set_xticklabels(
                [i['label'] for i in bxp_stats],
                rotation=90, fontsize=12, multialignment='right'
            )

        group_ax.set_xlim(0.5, len(gdn_plot_df) + 0.5)

        # NEW Tool
        new_scatter = new_ax.scatter(
            new_plot_df.plotIndex, new_plot_df.ind_val,
            color=self.d3_colors_rgb[3], s=5
        )
        new_scatter.set_zorder(50)
        plot_background(new_ax, new_plot_df, 'ees_fab', bg_color_map, edgecolor='1.0')

        redefine_x_ticks(new_ax, new_tool_xlabel, min(3, len(new_tool_xlabel)))
        new_ax.set_xlim([-0.5, len(new_tool_xlabel) - 0.5])
        new_ax.set_yticks([])

        gdn_plot_df.groupby(['eqp_id', 'strtgy_name', 'ind_name']).apply(
            lambda x: plot_bands(group_ax, x))
        new_plot_df.groupby(['eqp_id', 'strtgy_name', 'ind_name']).apply(
            lambda x: plot_bands(new_ax, x))

        # align to same scale
        group_ax.set_ylim([y_min, y_max])
        new_ax.set_ylim([y_min, y_max])

        without_spec_chart_bytes = savefig_to_bytes(plt)
        #plt.close(fig)

        #################################

        # 移除背景文字
        for text in group_ax.texts:
            text.remove()

        # 重新計算 Y 軸 (加入 SL/ML)
        y_min_spec = min(
            gdn_plot_df[['q1', 'whislo', 'lsl_val', 'lml_val', 'lband']].min().min(),
            np.nanmin(new_plot_df.ind_val.values)
        )
        y_max_spec = max(
            gdn_plot_df[['q3', 'whishi', 'usl_val', 'uml_val', 'uband']].max().max(),
            np.nanmax(new_plot_df.ind_val.values)
        )
        y_range_spec = (y_max_spec - y_min_spec) / 2 * 1.05
        y_range_spec = 1E-10 if y_range_spec == 0.0 else y_range_spec
        y_mean_spec = (y_max_spec + y_min_spec) / 2
        y_min_spec, y_max_spec = y_mean_spec - y_range_spec, y_mean_spec + y_range_spec

        # Plot Presum Data
        gdn_plot_df.groupby(['eqp_id', 'strtgy_name', 'ind_name']).apply(
            lambda x: plot_spec_lines(group_ax, x))

        # align to same scale
        group_ax.set_ylim([y_min_spec, y_max_spec])
        new_ax.set_ylim([y_min_spec, y_max_spec])

        plot_background_text(group_ax, gdn_plot_df, 'ees_fab', text_color_map)

        # Plot Legend
        legend_lines = [
            Line2D([0], [0], **SPEC_LINE_STYLE),
            Line2D([0], [0], **ML_LINE_STYLE)
        ]
        group_ax.legend(legend_lines, ['SL', 'ML'], loc='upper left')

        # Plot New Data
        new_plot_df.groupby(['eqp_id', 'strtgy_name', 'ind_name']).apply(
            lambda x: plot_spec_lines(new_ax, x))

        # align to same scale
        group_ax.set_ylim([y_min_spec, y_max_spec])
        new_ax.set_ylim([y_min_spec, y_max_spec])

        with_spec_chart_bytes = savefig_to_bytes(plt)
        plt.close(fig)

        return without_spec_chart_bytes, with_spec_chart_bytes


# 固定報表使用 tab10 色盤與白色、淺灰色背景。保留獨立的參考值，
# 讓應用程式自訂顏色時仍能透過原本的繪圖方式顯示。
_DEFAULT_D3 = [tuple(x / 255 for x in rgb) for rgb in (
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
    (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207),
)]
_DEFAULT_BG = [RGB(255, 255, 255), RGB(247, 247, 247)]
