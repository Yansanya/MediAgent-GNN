# 模型图标

在图表上标识各个模型用的小图标，取自 [Lobe Icons](https://github.com/lobehub/lobe-icons)（MIT 协议，全文见 [LICENSE](./LICENSE)），
对应 npm 包 `@lobehub/icons-static-svg@1.106.0` 和 `@lobehub/icons-static-png@2.12.0`。效果见 [preview.png](./preview.png)。

| 模型 | 文件名 | 说明 |
| --- | --- | --- |
| GPT（OpenAI） | `openai` | 标只有黑白单色 |
| Qwen（通义千问） | `qwen` | |
| DeepSeek | `deepseek` | |
| GLM（Z.ai / 智谱） | `glm` | Z.ai 官方的 "Z" 标，也只有黑白单色；在上游的 slug 是 `zai` |

lobe-icons 里的 `zhipu`、`chatglm`、`qingyan` 是智谱早期的旧标，不是现在的 GLM 官方标，不要用。

三个目录各有一套同样的图标，按图表背景选用：`color/` 是品牌色，`black/` 是单色黑（浅色背景用），`white/` 是单色白（深色背景用）。

每个图标有 `.png`（640×640，透明底）和 `.svg`（矢量）两个文件。PNG 与上游完全一致；SVG 为了能单独当文件使用，改了根节点上的两处属性：宽高由 `1em` 改为 640×640，单色版的填充色由 `currentColor` 固定为 `#000000` 或 `#FFFFFF`。

## 在 matplotlib 柱状图上使用

```python
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

from mediagent_gnn.plotting import save_figure, use_chinese_font

ICON_DIR = Path("reports/assets/model_icons/color")


def add_icon(ax, x, y, png, *, va="bottom", pad_pt=4, size_pt=26, ycoords="data"):
    """在 (x, y) 处放一个模型图标。

    水平居中；va="bottom" 放在该点上方，"top" 放在下方，间距 pad_pt 磅；size_pt 是图标边长（磅）。
    ycoords="axes fraction" 时，y 表示在纵向上占坐标轴高度的比例，可用来把图标放到 x 轴下方。
    """
    img = plt.imread(png)
    # zoom 的单位是"磅 / 像素"，图标边长因此恒为 size_pt 磅，不随保存时的 dpi 变化
    icon = OffsetImage(img, zoom=size_pt / img.shape[0], interpolation="lanczos")
    ax.add_artist(
        AnnotationBbox(
            icon,
            (x, y),
            xycoords=("data", ycoords),
            xybox=(0, pad_pt if va == "bottom" else -pad_pt),
            boxcoords="offset points",  # 不指定的话，xybox 会被按与 xy 相同的坐标系解释
            box_alignment=(0.5, 0 if va == "bottom" else 1),
            frameon=False,
            pad=0,
        )
    )


use_chinese_font()
models = {
    "GPT-4o": "openai",
    "Qwen2.5-72B": "qwen",
    "DeepSeek-V3": "deepseek",
    "GLM-4-Plus": "glm",
}
scores = {"GPT-4o": 78.2, "Qwen2.5-72B": 74.5, "DeepSeek-V3": 76.1, "GLM-4-Plus": 73.8}  # 换成实验结果

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(models.keys(), scores.values(), width=0.6)
ax.set_ylim(0, 100)  # 顶端要留出放图标的空间
for bar, name in zip(bars, models.values()):
    add_icon(ax, bar.get_x() + bar.get_width() / 2, bar.get_height(), ICON_DIR / f"{name}.png")
save_figure(fig, Path("reports/experiments/accuracy.png"))
```

要把图标放到 x 轴下方当标签用，把上面以 `for bar, name in` 开头的两行循环换成：

```python
size_pt = 26
ax.tick_params(axis="x", pad=size_pt + 12)  # 把模型名往下挪，给图标让位
for x, name in enumerate(models.values()):
    add_icon(ax, x, 0, ICON_DIR / f"{name}.png", va="top", ycoords="axes fraction", size_pt=size_pt)
```
