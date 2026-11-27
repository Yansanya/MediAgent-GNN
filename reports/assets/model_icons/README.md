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

把图标放到图上的函数是 `mediagent_gnn.plotting` 里的 `add_icon`：

```python
from pathlib import Path

import matplotlib.pyplot as plt

from mediagent_gnn.plotting import add_icon, save_figure, use_chinese_font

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
    add_icon(ax, name, (bar.get_x() + bar.get_width() / 2, bar.get_height()), dy=4, size=26)
save_figure(fig, Path("reports/experiments/accuracy.png"))
```

要把图标放到 x 轴下方当标签用，把上面以 `for bar, name in` 开头的两行循环换成：

```python
size = 26
ax.tick_params(axis="x", pad=size + 12)  # 把模型名往下挪，给图标让位
for x, name in enumerate(models.values()):
    add_icon(ax, name, (x, 0), ycoords="axes fraction", va="top", dy=-4, size=size)
```

`add_icon(ax, name, xy, ...)` 的参数：

- `name`：图标文件名，如 `"qwen"`；`variant` 选目录，默认 `"color"`。
- `xy`：放图标的点；`xcoords`、`ycoords` 是它各自的坐标系，写法同 `annotate` 的 `xycoords`。
- `ha`、`va`：图标相对这个点的对齐方式。
- `dx`、`dy`：在此之上再偏移多少磅。
- `size`：图标边长（磅），不随保存时的 dpi 变化。

项目里 `scripts/plot_results.py` 画的实验结果图用的就是这些图标。
