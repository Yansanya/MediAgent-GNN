"""绘图的公共设置，以及实验结果图的标准样式。

标准样式由 use_report_style、standard_axes、gradient_columns 三个函数组成，要点是：

- 柱子是渐变的：柱顶是品牌色，往下越来越淡，顶上两个角是圆的；
- 柱顶之上标数值和模型图标，数值后面直接带单位；有置信区间时画成柱顶的一小段线；
- 横轴一根柱子一个名字，纵轴刻度后面带单位，不画上、右、左三条边线，只留浅灰的横向网格线；
- 每个评测集单独一张图，图里不写标题、图例和说明文字。

比较不同的系统时，模型图标下面再加一排"底座圆点"，表示这个系统具备哪些能力（add_capabilities）。
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable

import matplotlib

matplotlib.use("Agg")  # 无显示环境下出图
import matplotlib.patheffects as pe  # 必须在选择后端之后导入
import matplotlib.pyplot as plt  # 必须在选择后端之后导入
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.legend_handler import HandlerBase
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.path import Path

from mediagent_gnn.config import PROJECT_ROOT

# 系统里可用的中文字体，依次回退
CHINESE_FONTS = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback"]

# 各模型的图标，来源、协议与全部样式见该目录下的 README
ICON_DIR = PROJECT_ROOT / "reports" / "assets" / "model_icons"

# 各能力的角标，来源、协议与全部样式见该目录下的 README
CAPABILITY_DIR = PROJECT_ROOT / "reports" / "assets" / "capability_icons"
# 能力加入系统的先后，也是圆点从左到右的顺序
CAPABILITIES = ("kg", "gnn", "reflection")
CAPABILITY_NAMES = {"kg": "图谱检索", "gnn": "GNN", "reflection": "反思校验"}
_CAPABILITY_GAP = 2.5  # 模型图标和圆点之间的间距（磅）
_CAPABILITY_DOT = 0.3  # 圆点边长占图标边长的比例
_CAPABILITY_DOT_MIN = 9.0  # 圆点的最小边长（磅）
_CAPABILITY_SPACING = 1.32  # 相邻两个圆点中心的距离，是圆点边长的倍数

# 标准样式里各部分的颜色：正文、次要文字、网格线、边线、刻度
INK, MUTED, GRID, RULE, TICK = "#111827", "#6B7280", "#E5E7EB", "#D1D5DB", "#4B5563"

_ALIGN = {"left": 0.0, "center": 0.5, "right": 1.0, "bottom": 0.0, "top": 1.0}
_CURVE = 0.5523  # 用三段贝塞尔曲线近似四分之一个圆
_SUB_PT = 8.5  # 柱顶数值上方那行小字（如样本数）的字号


def use_chinese_font() -> None:
    """让 matplotlib 能正常显示中文和负号。"""
    plt.rcParams["font.sans-serif"] = CHINESE_FONTS + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def use_report_style() -> None:
    """实验结果图的标准样式：中文字体，加上文字、刻度和边线的颜色。要在建图之前调用。"""
    use_chinese_font()
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": TICK,
            "ytick.color": TICK,
            "axes.edgecolor": RULE,
            "axes.linewidth": 0.8,
        }
    )


def save_figure(fig, path, dpi: int = 150) -> None:
    """保存图片并关闭画布，路径的父目录不存在时自动创建。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def load_icon(name: str, variant: str = "color") -> np.ndarray:
    """读取一个模型图标（RGBA）。name、variant 是 reports/assets/model_icons/ 下的文件名和目录名。"""
    return plt.imread(ICON_DIR / variant / f"{name}.png")


def _place_image(
    ax,
    image: np.ndarray,
    xy: tuple[float, float],
    *,
    xcoords: str,
    ycoords: str,
    ha: str,
    va: str,
    dx: float,
    dy: float,
    size: float,
) -> None:
    """把一张正方形的 RGBA 图放在 (x, y) 旁边，边长是 size 磅。坐标系和对齐方式的写法见 add_icon。"""
    # zoom 的单位是"磅 / 像素"，图的边长因此恒为 size 磅，不随保存时的 dpi 变化
    icon = OffsetImage(image, zoom=size / image.shape[0], interpolation="lanczos")
    ax.add_artist(
        AnnotationBbox(
            icon,
            xy,
            xycoords=(xcoords, ycoords),
            xybox=(dx, dy),
            # 不指定 boxcoords 的话，xybox 会被按与 xy 相同的坐标系解释；这里要的是相对 xy 偏移多少磅
            boxcoords="offset points",
            box_alignment=(_ALIGN[ha], _ALIGN[va]),
            frameon=False,
            pad=0,
        )
    )


def add_icon(
    ax,
    name: str,
    xy: tuple[float, float],
    *,
    xcoords: str = "data",
    ycoords: str = "data",
    ha: str = "center",
    va: str = "bottom",
    dx: float = 0.0,
    dy: float = 0.0,
    size: float = 26.0,
    variant: str = "color",
) -> None:
    """把模型图标放在 (x, y) 旁边。

    x、y 按各自的坐标系取值（写法同 annotate 的 xycoords，例如 "data"、"axes fraction"）；
    ha、va 是图标相对该点的对齐方式，dx、dy 是在此之上再偏移多少磅；size 是图标边长（磅），
    不随保存时的 dpi 变化。
    """
    _place_image(
        ax,
        load_icon(name, variant),
        xy,
        xcoords=xcoords,
        ycoords=ycoords,
        ha=ha,
        va=va,
        dx=dx,
        dy=dy,
        size=size,
    )


def load_capability(name: str) -> np.ndarray:
    """读取一个能力的角标（RGBA）：CAPABILITIES 里的名字，或 "empty"（没具备的能力处的空圈）。"""
    return plt.imread(CAPABILITY_DIR / "png" / f"{name}.png")


def capability_dot_pt(icon_pt: float) -> float:
    """圆点的边长（磅）：约为图标边长的三成，但不小于 _CAPABILITY_DOT_MIN。"""
    return max(_CAPABILITY_DOT_MIN, round(icon_pt * _CAPABILITY_DOT))


def add_capabilities(
    ax,
    xy: tuple[float, float],
    model_icon: str | None,
    capabilities: Collection[str],
    *,
    icon_pt: float,
    dy: float = 0.0,
    xcoords: str = "data",
    ycoords: str = "data",
) -> float:
    """在 (x, y) 上方放一个系统的图标：模型图标，下面一排"底座圆点"表示它具备哪些能力。

    位置固定是 CAPABILITIES 里的三个，从左到右；具备的能力是亮着的彩色圆点，不具备的是浅灰的空圈。
    model_icon 是模型图标的名字，只画圆点时写 None。返回整叠图标一共占了多少磅（从 xy 往上算），
    调用方据此在柱顶留白。坐标系的写法见 add_icon；对齐方式固定是水平居中、底边贴着 xy 再偏移 dy。
    """
    unknown = set(capabilities) - set(CAPABILITIES)
    if unknown:
        raise ValueError(f"不认识的能力：{sorted(unknown)}；可用的有 {CAPABILITIES}")
    dot = capability_dot_pt(icon_pt)
    for index, name in enumerate(CAPABILITIES):
        _place_image(
            ax,
            load_capability(name if name in capabilities else "empty"),
            xy,
            xcoords=xcoords,
            ycoords=ycoords,
            ha="center",
            va="bottom",
            dx=(index - 1) * dot * _CAPABILITY_SPACING,
            dy=dy,
            size=dot,
        )
    if not model_icon:
        return dot
    # 图标踩在圆点上：圆点贴着 xy，图标在圆点上面
    add_icon(
        ax,
        model_icon,
        xy,
        xcoords=xcoords,
        ycoords=ycoords,
        dy=dy + dot + _CAPABILITY_GAP,
        size=icon_pt,
    )
    return dot + _CAPABILITY_GAP + icon_pt


class _LegendImage(OffsetImage):
    """图例里的角标图片。

    图例画它里面的元素时不做坐标平移，而图例自己的位置要到绘制时才定下来；所以在 draw 里用图例项
    小框的变换 trans，把偏移量换算成画布坐标。
    """

    def __init__(self, image: np.ndarray, side: float, corner, trans):
        super().__init__(image, zoom=side / image.shape[0], interpolation="lanczos")
        self._corner, self._trans = corner, trans

    def draw(self, renderer) -> None:
        self.set_offset(self._trans.transform(self._corner))
        super().draw(renderer)


class _ImageHandler(HandlerBase):
    """图例里用一张图（RGBA 数组）代替色块。"""

    def create_artists(self, legend, handle, xdescent, ydescent, width, height, fontsize, trans):
        return [_LegendImage(handle, height, (xdescent, -ydescent), trans)]


def capability_legend(ax, names: Iterable[str] = CAPABILITIES, **options) -> None:
    """一行图例：每个能力一个角标加名字。ax 一般是一条不画坐标轴的细栏。"""
    names = list(names)
    unknown = set(names) - set(CAPABILITIES)
    if unknown:
        raise ValueError(f"不认识的能力：{sorted(unknown)}；可用的有 {CAPABILITIES}")
    ax.legend(
        [load_capability(name) for name in names],
        [CAPABILITY_NAMES[name] for name in names],
        handler_map={np.ndarray: _ImageHandler()},
        frameon=False,
        handleheight=2.0,
        handlelength=2.0,
        borderaxespad=0.1,
        **{"ncol": len(names), **options},  # 默认横着排成一行
    )


def tint(color: str, amount: float) -> tuple[float, float, float]:
    """把颜色向白色冲淡 amount（0 是原色，1 是纯白）。"""
    rgb = np.array(to_rgb(color))
    return tuple(rgb * (1 - amount) + amount)


def _rounded_top(x0, x1, y0, y1, rx, ry) -> Path:
    """只有上面两个角是圆角的矩形；rx、ry 是圆角在横向、纵向上的半径（数据坐标）。"""
    k = _CURVE
    return Path(
        [
            (x0, y0),
            (x1, y0),
            (x1, y1 - ry),
            (x1, y1 - ry + k * ry),
            (x1 - rx + k * rx, y1),
            (x1 - rx, y1),
            (x0 + rx, y1),
            (x0 + rx - k * rx, y1),
            (x0, y1 - ry + k * ry),
            (x0, y1 - ry),
            (x0, y0),
            (0, 0),
        ],
        [
            Path.MOVETO,
            Path.LINETO,
            Path.LINETO,
            Path.CURVE4,
            Path.CURVE4,
            Path.CURVE4,
            Path.LINETO,
            Path.CURVE4,
            Path.CURVE4,
            Path.CURVE4,
            Path.LINETO,
            Path.CLOSEPOLY,
        ],
    )


def gradient_bar(
    ax,
    x: float,
    top: float,
    color: str,
    bottom: float = 0.0,
    *,
    width: float = 0.5,
    radius: float = 9.0,
    strength: float = 1.0,
) -> None:
    """渐变柱：柱顶是 color，往下越来越淡，顶上两个角是圆的（radius 磅）。

    bottom 是柱子从哪里画起。strength 小于 1 时整根柱子更浅，用来表示"能力较少"的那一档。
    调用前先定好 xlim、ylim：圆角半径按磅换算要用到坐标范围和坐标轴的大小。坐标范围会保持不变。
    """
    fig = ax.figure
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    box = ax.get_window_extent()
    points = 72 / fig.dpi
    per_point = (
        (xlim[1] - xlim[0]) / (box.width * points),
        (ylim[1] - ylim[0]) / (box.height * points),
    )
    left, right = x - width / 2, x + width / 2
    cmap = LinearSegmentedColormap.from_list("bar", [tint(color, 0.84), tint(color, 1 - strength)])
    # imshow 会改坐标范围，所以先画出来，最后把范围设回去
    image = ax.imshow(
        np.linspace(0, 1, 256).reshape(-1, 1),
        extent=[left, right, bottom, top],
        aspect="auto",
        origin="lower",
        cmap=cmap,
        interpolation="bilinear",
        zorder=2,
    )
    shape = _rounded_top(left, right, bottom, top, radius * per_point[0], radius * per_point[1])
    image.set_clip_path(shape, transform=ax.transData)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def ticks_between(low: float, high: float, step: float) -> range:
    """low 到 high 之间 step 的整数倍刻度。

    set_xticks、set_yticks 会把坐标范围撑到包含所有刻度，所以刻度不能越界。
    """
    first = low + (-low) % step
    return range(int(first), math.floor(high) + 1, int(step))


def nice_ceiling(top: float, step: float) -> float:
    """不小于 top 的最小的 step 的整数倍，用来做纵轴刻度的最高处。"""
    return step * math.ceil(top / step)


def standard_axes(
    ax,
    names: list[str],
    low: float,
    top: float,
    ticks,
    suffix: str = "",
    *,
    name_pt: float = 11.0,
) -> None:
    """标准柱状图的坐标轴：横轴一根柱子一个名字，纵轴从 low 到 top、刻度后面带 suffix。"""
    ax.set_xlim(-0.65, len(names) - 0.35)
    ax.set_ylim(low, top)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.set_xticks(np.arange(len(names)), names, fontsize=name_pt, color=INK)
    ax.set_yticks(ticks, [f"{value:g}{suffix}" for value in ticks], fontsize=10, color=MUTED)


def reserve_top(ax, points: float, top: float) -> None:
    """把 y 轴上限设在 top 之上，并留出 points 磅的高度（给柱顶的数值和图标）。"""
    low, _ = ax.get_ylim()
    height = ax.get_window_extent().height * 72 / ax.figure.dpi
    share = points / height  # 这段高度占坐标轴高度的比例
    ax.set_ylim(low, (top - share * low) / (1 - share))


def outlined(lw: float = 1.3) -> dict:
    """画线用的参数：白色线加一圈深色描边，放在深色和浅色的柱子上都看得清。"""
    return {
        "color": "white",
        "lw": lw,
        "zorder": 4,
        "solid_capstyle": "round",
        "path_effects": [pe.Stroke(linewidth=lw + 1.9, foreground="#1F2937")],
    }


def gradient_columns(
    ax,
    values: list[float],
    colors: list[str],
    low: float,
    top: float,
    *,
    fmt: str,
    icons: list[str | None] | None = None,
    capabilities: list[Collection[str]] | None = None,
    whiskers: list[tuple[float, float]] | None = None,
    subs: list[str] | None = None,
    label_pt: float = 11.5,
    icon_pt: float = 24.0,
) -> None:
    """标准柱状图的主体：一列渐变柱，柱顶之上依次是数值、可选的一行小字、图标。

    柱子从 low 画到各自的值，颜色依次是 colors。fmt 是数值的写法；icons 是柱顶的模型图标，
    没有图标的写 None；subs 是数值上方的一行小字（如样本数）。whiskers 给出时是各柱的置信区间，
    画成柱顶的一小段线，数值和图标放在区间上端之上。坐标范围和刻度要先用 standard_axes 定好。

    capabilities 给出时是各柱具备的能力（名字取自 CAPABILITIES），数值上面放的是"底座圆点 + 模型图标"
    （见 add_capabilities），icons 此时是各柱的模型图标。
    """
    if capabilities is not None and len(capabilities) != len(values):
        raise ValueError("capabilities 要和 values 一一对应")
    # 先把版式定下来：渐变柱的圆角半径要用到坐标轴的实际大小，柱顶留白也要按它来算
    ax.figure.tight_layout()
    stack = icon_pt
    if capabilities is not None:
        stack += _CAPABILITY_GAP + capability_dot_pt(icon_pt)
    needed = 7 + (_SUB_PT * 1.4 if subs else 0) + label_pt * 1.3 + 5 + stack
    reserve_top(ax, needed, top)
    xs = np.arange(len(values))
    for x, value, color in zip(xs, values, colors, strict=True):
        gradient_bar(ax, x, value, color, low)
    anchors = [high for _, high in whiskers] if whiskers else values
    for index, (x, value, anchor) in enumerate(zip(xs, values, anchors, strict=True)):
        if whiskers:
            lo, hi = whiskers[index]
            # 竖线两端用平头：圆头会伸出端点半个线宽，比横帽的半厚度还长一点，从帽子底下露出一个小尖
            ax.plot([x, x], [lo, hi], **{**outlined(), "solid_capstyle": "butt"})
            for end in (lo, hi):
                ax.plot([x - 0.04, x + 0.04], [end, end], **outlined(1.1))
        dy = 7.0
        if subs:
            ax.annotate(
                subs[index],
                (x, anchor),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=_SUB_PT,
                color=MUTED,
            )
            dy += _SUB_PT * 1.4
        ax.annotate(
            fmt.format(value),
            (x, anchor),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=label_pt,
            fontweight="bold",
            color=INK,
        )
        above = dy + label_pt * 1.3 + 5  # 底座圆点的底边从这里开始（没有圆点时是图标）
        if capabilities is not None:
            add_capabilities(
                ax,
                (x, anchor),
                icons[index] if icons else None,
                capabilities[index],
                icon_pt=icon_pt,
                dy=above,
            )
        elif icons and icons[index]:
            add_icon(ax, icons[index], (x, anchor), dy=above, size=icon_pt)
