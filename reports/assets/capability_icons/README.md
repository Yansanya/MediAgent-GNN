# 能力角标

比较不同系统时，用来表示"这个系统具备哪些能力"的小圆点。模型图标回答"是哪个模型"（见 [model_icons](../model_icons/)），
这里的角标回答"加了什么"：放在模型图标下方，从左到右固定三个位置，具备的能力是亮着的彩色角标，
不具备的是浅灰的空圈（`empty`）。

| 能力 | 文件名 | 图形 | 来源 |
| --- | --- | --- | --- |
| 图谱检索 | `kg` | 书 + 放大镜 | Lucide 的 `book-search`，ISC 协议 |
| GNN | `gnn` | 三层网络 | 本项目自己画的 |
| 反思校验 | `reflection` | 闪光 | Phosphor 的 `sparkle`，MIT 协议 |

表里的顺序也是能力加入系统的先后。配色是绿、橙、紫，和模型图标的蓝、黑区分得开；在红绿色盲的模拟下，
三种颜色仍然分得开。每个角标是同一种颜色由浅到深的渐变（左上浅、右下深），和柱子的渐变是同一个思路。

## 文件

- `png/`：做好的角标，512×512，透明底，绘图时直接用。
- `svg/`：白色的图形本身（矢量源文件）。角标的圆底不在这里，是做 PNG 时加上去的。
- `LICENSE-lucide.txt`、`LICENSE-phosphor.txt`：两个开源图标的协议全文。

相对上游的改动：两个开源图标改成了白色；Lucide 的线条由 2 加粗到 2.4，缩到圆点那么小时才看得清。

重做 PNG 时的参数：白圈占直径的 6%，图形占圆底直径的 62%，渐变从左上到右下。

| 能力 | 渐变的浅端 | 渐变的深端 |
| --- | --- | --- |
| 图谱检索 | `#34D399` | `#047857` |
| GNN | `#FBBF24` | `#C2410C` |
| 反思校验 | `#A78BFA` | `#6D28D9` |

空圈是 `#D1D5DB` 的细线，大小和角标的圆底一致。

## 在图里使用

函数在 `mediagent_gnn.plotting` 里：

- `add_capabilities(ax, xy, 模型图标名, 具备的能力, icon_pt=...)`：在 `xy` 上方放"模型图标 + 底座圆点"。
- `capability_legend(ax)`：图例，每个能力一个角标加名字，横着排成一行。
- `gradient_columns(..., icons=..., capabilities=...)`：画标准柱状图时，每根柱顶直接用这套图标；
  `capabilities` 是每根柱子具备的能力，名字取自 `CAPABILITIES`。

```python
import matplotlib.pyplot as plt

from mediagent_gnn.plotting import add_capabilities, use_report_style

use_report_style()
fig, ax = plt.subplots()
add_capabilities(ax, (0, 0), "qwen", ["kg", "gnn"], icon_pt=36)  # Qwen 的图标，下面亮着图谱检索和 GNN 两个圆点
fig.savefig("system.png", bbox_inches="tight")
```
