"""绘图的公共设置。"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 无显示环境下出图
import matplotlib.pyplot as plt  # 必须在选择后端之后导入

# 系统里可用的中文字体，依次回退
CHINESE_FONTS = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback"]


def use_chinese_font() -> None:
    """让 matplotlib 能正常显示中文和负号。"""
    plt.rcParams["font.sans-serif"] = CHINESE_FONTS + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def save_figure(fig, path, dpi: int = 150) -> None:
    """保存图片并关闭画布，路径的父目录不存在时自动创建。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
