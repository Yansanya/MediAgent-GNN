"""绘图的公共设置：模型图标和标准柱状图。"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgb
from matplotlib.path import Path

from mediagent_gnn.plotting import (
    CAPABILITIES,
    add_capabilities,
    add_icon,
    capability_dot_pt,
    capability_legend,
    color_legend,
    difference_columns,
    figure_header,
    figure_with_header,
    gradient_bar,
    gradient_columns,
    load_capability,
    load_icon,
    nice_ceiling,
    reserve_top,
    signed,
    standard_axes,
    ticks_between,
    two_level_labels,
)


def _display_y(ax, value: float) -> float:
    """数据坐标里的 y 换成画布坐标。"""
    return ax.transData.transform((0, value))[1]


def _curved_vertices(ax, image) -> np.ndarray:
    """柱子裁剪路径里圆角那几段的顶点（画布坐标）。"""
    path = image.get_clip_path().get_fully_transformed_path()
    return path.vertices[path.codes == Path.CURVE4]


def test_icon_is_drawn_with_the_requested_side_in_points():
    fig, ax = plt.subplots(figsize=(4, 3))
    add_icon(ax, "qwen", (0, 0), size=20)
    fig.canvas.draw()

    (box,) = ax.artists
    x0, y0, x1, y1 = box.offsetbox.get_window_extent(fig.canvas.get_renderer()).extents
    points_per_pixel = 72 / fig.dpi
    assert (x1 - x0) * points_per_pixel == pytest.approx(20)
    assert (y1 - y0) * points_per_pixel == pytest.approx(20)


def test_icon_keeps_its_size_when_the_figure_is_saved_at_a_higher_dpi():
    fig, ax = plt.subplots(figsize=(4, 3))
    add_icon(ax, "qwen", (0, 0), size=20)
    fig.canvas.draw()
    side_at_save = None

    def measure(event):
        nonlocal side_at_save
        (box,) = ax.artists
        side_at_save = box.offsetbox.get_window_extent(fig.canvas.get_renderer()).height

    fig.canvas.mpl_connect("draw_event", measure)
    fig.savefig(io.BytesIO(), dpi=300)

    assert side_at_save * 72 / 300 == pytest.approx(20)


def test_alignment_decides_which_corner_of_the_icon_sits_on_the_point():
    fig, (left, right) = plt.subplots(ncols=2, figsize=(6, 3))
    add_icon(left, "qwen", (1.0, 0.5), xcoords="axes fraction", ha="right", va="center")
    add_icon(right, "qwen", (0.0, 0.5), xcoords="axes fraction", ha="left", va="center")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    left_edge = left.get_window_extent(renderer).x1
    assert left.artists[0].offsetbox.get_window_extent(renderer).x1 == pytest.approx(left_edge)
    assert right.artists[0].offsetbox.get_window_extent(renderer).x0 == pytest.approx(
        right.get_window_extent(renderer).x0
    )


def test_load_icon_reads_a_transparent_rgba_image():
    image = load_icon("glm", variant="white")
    assert image.shape == (640, 640, 4)


def test_standard_columns_draw_one_rounded_gradient_bar_per_value():
    _, ax = plt.subplots(figsize=(6, 4))
    standard_axes(ax, ["first", "second"], 0.0, 10.0, range(0, 11, 5))

    gradient_columns(
        ax,
        [3.0, 7.0],
        ["#4D6BFE", "#111827"],
        0.0,
        10.0,
        fmt="{:.1f}M",
        icons=["deepseek", None],
    )

    assert len(ax.images) == 2
    assert all(image.get_clip_path() is not None for image in ax.images)  # 圆角是靠裁剪画出来的
    assert len(ax.artists) == 1  # 只有第一个柱顶有图标
    low, high = ax.get_ylim()
    assert low == 0 and high > 10  # 刻度的最高处之上，留出了数值和图标的高度


def test_whisker_stem_ends_inside_its_caps():
    # 竖线两端是平头，正好结束在横帽里；圆头会伸出横帽之外，在帽子底下露出一个小尖
    _, ax = plt.subplots(figsize=(6, 4))
    standard_axes(ax, ["first"], 0.0, 10.0, range(0, 11, 5))

    gradient_columns(
        ax,
        [5.0],
        ["#4D6BFE"],
        0.0,
        10.0,
        fmt="{:.1f}",
        whiskers=[(4.0, 6.0)],
    )

    stem, *caps = ax.lines
    assert list(stem.get_ydata()) == [4.0, 6.0]
    assert stem.get_solid_capstyle() == "butt"
    assert [list(cap.get_ydata()) for cap in caps] == [[4.0, 4.0], [6.0, 6.0]]
    assert all(cap.get_solid_capstyle() == "round" for cap in caps)


def test_standard_axes_keep_the_axis_between_the_outermost_ticks():
    _, ax = plt.subplots(figsize=(6, 4))

    standard_axes(ax, ["first", "second"], 92.0, 96.0, ticks_between(92, 96, 2), "%")

    # 横轴：左边留得多一些（给纵轴刻度让位），右边到最后一根柱子外侧为止
    assert ax.get_xlim() == (-0.65, 2 - 0.35)
    # 纵轴：设置刻度不会把范围撑大
    assert ax.get_ylim() == (92.0, 96.0)
    assert [label.get_text() for label in ax.get_yticklabels()] == ["92%", "94%", "96%"]


def test_reserve_top_leaves_the_requested_height_in_points():
    fig, ax = plt.subplots(figsize=(6, 4))
    standard_axes(ax, ["first", "second"], 0.0, 100.0, range(0, 101, 20))
    height = ax.get_window_extent().height * 72 / fig.dpi

    reserve_top(ax, 50, 100)

    low, high = ax.get_ylim()
    assert low == 0
    assert (high - 100) / (high - low) * height == pytest.approx(50)


def test_ticks_and_ceiling_do_not_go_past_the_top():
    assert list(ticks_between(87, 96, 2)) == [88, 90, 92, 94, 96]
    assert list(ticks_between(92, 96, 2)) == [92, 94, 96]
    assert nice_ceiling(3.18, 1) == 4.0
    assert nice_ceiling(0.86, 0.25) == 1.0


def test_capability_dots_sit_under_the_model_icon_in_a_fixed_row():
    fig, ax = plt.subplots(figsize=(6, 4))
    height = add_capabilities(ax, (0, 0), "qwen", ["kg", "gnn"], icon_pt=36)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels = fig.dpi / 72  # 一磅有多少像素

    *dots, icon = ax.artists
    assert len(dots) == len(CAPABILITIES)  # 不具备的能力也占一个位置
    anchor = ax.transData.transform((0, 0))
    dot = capability_dot_pt(36)
    assert dot == 11
    assert height == dot + 2.5 + 36
    boxes = [artist.offsetbox.get_window_extent(renderer) for artist in dots]
    for box in boxes:  # 一排圆点贴着 xy，模型图标踩在圆点上面
        assert box.y0 == pytest.approx(anchor[1])
        assert box.height / pixels == pytest.approx(dot)
    icon_bottom = icon.offsetbox.get_window_extent(renderer).y0
    assert icon_bottom == pytest.approx(anchor[1] + (dot + 2.5) * pixels)
    centres = [(box.x0 + box.x1) / 2 for box in boxes]
    assert centres[1] == pytest.approx(anchor[0])  # 中间的圆点正对图标中心
    assert centres[0] < centres[1] < centres[2]


def test_dots_alone_do_not_need_a_model_icon():
    _, ax = plt.subplots(figsize=(6, 4))

    height = add_capabilities(ax, (0, 0), None, [], icon_pt=36)

    assert len(ax.artists) == len(CAPABILITIES)
    assert height == capability_dot_pt(36)


def test_capabilities_that_are_not_known_are_rejected():
    _, ax = plt.subplots()

    with pytest.raises(ValueError, match="不认识的能力"):
        add_capabilities(ax, (0, 0), "qwen", ["kg", "telepathy"], icon_pt=36)


def test_standard_columns_put_the_dots_under_each_icon_when_told_what_a_system_can_do():
    plain = plt.subplots(figsize=(6, 4))[1]
    dotted = plt.subplots(figsize=(6, 4))[1]
    for ax in (plain, dotted):
        standard_axes(ax, ["first", "second"], 0.0, 10.0, range(0, 11, 5))
    gradient_columns(
        plain, [3.0, 7.0], ["#4D6BFE"] * 2, 0.0, 10.0, fmt="{:.1f}", icons=["qwen", "qwen"]
    )
    gradient_columns(
        dotted,
        [3.0, 7.0],
        ["#4D6BFE"] * 2,
        0.0,
        10.0,
        fmt="{:.1f}",
        icons=["qwen", "qwen"],
        capabilities=[[], ["kg", "gnn", "reflection"]],
    )

    assert len(plain.artists) == 2  # 每根柱顶只有图标
    assert len(dotted.artists) == 8  # 每根柱顶：图标加三个圆点
    assert dotted.get_ylim()[1] > plain.get_ylim()[1]  # 柱顶多留出了圆点的高度


def test_capabilities_must_match_the_number_of_columns():
    _, ax = plt.subplots()
    standard_axes(ax, ["first", "second"], 0.0, 10.0, range(0, 11, 5))

    with pytest.raises(ValueError, match="一一对应"):
        gradient_columns(
            ax,
            [3.0, 7.0],
            ["#4D6BFE"] * 2,
            0.0,
            10.0,
            fmt="{:.1f}",
            icons=["qwen", "qwen"],
            capabilities=[["kg"]],
        )


def test_capability_legend_names_each_capability():
    fig, ax = plt.subplots()
    ax.axis("off")

    capability_legend(ax)
    fig.canvas.draw()

    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        "图谱检索",
        "GNN",
        "反思校验",
    ]


def test_capability_badges_are_square_images_on_a_transparent_background():
    for name in (*CAPABILITIES, "empty"):
        image = load_capability(name)
        assert image.shape == (512, 512, 4)
        assert image[..., 3].min() == 0


def test_columns_can_be_placed_anywhere_and_drawn_narrower():
    _, ax = plt.subplots(figsize=(8, 3))
    standard_axes(ax, ["", "", ""], 0.0, 10.0, range(0, 11, 5))

    gradient_columns(
        ax, [3.0, 5.0, 7.0], ["#4D6BFE"] * 3, 0.0, 10.0, fmt="{:.1f}", xs=[0.0, 0.8, 4.0], width=0.4
    )

    extents = [image.get_extent() for image in ax.images]
    assert [(x0 + x1) / 2 for x0, x1, _, _ in extents] == pytest.approx([0.0, 0.8, 4.0])
    assert all(x1 - x0 == pytest.approx(0.4) for x0, x1, _, _ in extents)


def test_columns_without_icons_do_not_reserve_room_for_one():
    plain, with_icon = plt.subplots(figsize=(6, 4))[1], plt.subplots(figsize=(6, 4))[1]
    for ax in (plain, with_icon):
        standard_axes(ax, ["first"], 0.0, 10.0, range(0, 11, 5))
    gradient_columns(plain, [5.0], ["#4D6BFE"], 0.0, 10.0, fmt="{:.1f}")
    gradient_columns(with_icon, [5.0], ["#4D6BFE"], 0.0, 10.0, fmt="{:.1f}", icons=["qwen"])

    assert plain.get_ylim()[1] < with_icon.get_ylim()[1]  # 没有图标时，柱顶之上只留数值的位置
    assert not plain.artists


def test_the_value_can_be_written_by_a_function():
    _, ax = plt.subplots(figsize=(6, 4))
    standard_axes(ax, ["a", "b"], 0.0, 10.0, range(0, 11, 5))

    gradient_columns(ax, [0.06, 5.0], ["#4D6BFE"] * 2, 0.0, 10.0, fmt=lambda value: f"{value:.2f}%")

    assert [text.get_text() for text in ax.texts] == ["0.06%", "5.00%"]


def test_a_negative_difference_hangs_down_with_rounded_bottom_corners():
    _, ax = plt.subplots(figsize=(6, 4))
    ax.set_ylim(-2, 2)

    difference_columns(ax, [0.5, -0.5, 0.0], [-0.2, -1.2, 0.0], [1.0, 0.1, 0.0], ["#4D6BFE"] * 3)

    up, down = ax.images  # 差值是 0 的那根不画柱子
    assert tuple(up.get_extent()[2:]) == (0.0, pytest.approx(0.5))
    assert tuple(down.get_extent()[2:]) == (pytest.approx(-0.5), 0.0)
    middle = (_display_y(ax, -0.5) + _display_y(ax, 0.5)) / 2
    assert (_curved_vertices(ax, up)[:, 1] > middle).all()  # 向上的柱子圆角在上
    assert (_curved_vertices(ax, down)[:, 1] < middle).all()  # 向下的柱子圆角在下
    # 数值标在区间的外侧：正的在上、负的在下；两头相同的区间不画
    labelled = [(text.get_text(), text.xy[1], text.get_va()) for text in ax.texts]
    assert labelled == [("+0.5", 1.0, "bottom"), ("-0.5", -1.2, "top"), ("0.0", 0.0, "bottom")]
    assert len(ax.lines) == 6  # 两段区间，各是竖线加两撮横帽


def test_a_very_short_or_narrow_bar_gets_corners_to_match():
    _, ax = plt.subplots(figsize=(6, 4))
    ax.set_xlim(-1, 2)
    ax.set_ylim(0, 100)

    gradient_bar(ax, 0, 1.0, "#4D6BFE", 0.0, width=0.5)  # 高度不到 9 磅
    gradient_bar(ax, 1, 60.0, "#4D6BFE", 0.0, width=0.1)  # 宽度不到 18 磅

    short, narrow = ax.images
    ys = short.get_clip_path().get_fully_transformed_path().vertices[:-1, 1]  # 末尾是闭合用的占位点
    assert ys.min() == pytest.approx(_display_y(ax, 0.0))  # 圆角不会伸到柱子外面去
    assert ys.max() == pytest.approx(_display_y(ax, 1.0))
    xs = narrow.get_clip_path().get_fully_transformed_path().vertices[:-1, 0]
    assert xs.max() - xs.min() == pytest.approx(
        ax.transData.transform((0.05, 0))[0] - ax.transData.transform((-0.05, 0))[0]
    )


def test_two_level_labels_name_each_bar_and_each_group():
    _, ax = plt.subplots(figsize=(8, 3))
    standard_axes(ax, [""] * 5, 0.0, 1.0, [0, 1])

    two_level_labels(ax, [("甲", [(0, "a"), (1, "b")]), ("乙", [(3, "")])])

    texts = {text.get_text(): text for text in ax.texts if text.get_text()}
    assert sorted(texts) == ["a", "b", "乙", "甲"]  # 两个人的名字各写一次；空名字不写
    assert (texts["甲"].xy[0], texts["乙"].xy[0]) == (0.5, 3.0)  # 组名写在组的中点
    assert texts["a"].xy[0] == 0 and texts["b"].xy[0] == 1
    assert ax.get_xlim() == (-0.65, 5 - 0.35)  # 标签写在轴外，坐标范围不变
    assert ax.get_xticks().size == 0


def test_a_figure_with_header_keeps_the_title_strip_above_the_panels():
    fig, header, panels = figure_with_header(2, 3, (12, 6))
    figure_header(header, "标题")

    assert len(panels) == 6 and not header.axison
    assert [text.get_text() for text in header.texts] == ["标题"]
    assert header.get_legend() is None
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    strip = header.get_window_extent(renderer)
    edges = [panel.get_window_extent(renderer) for panel in panels]
    assert strip.y0 >= max(edge.y1 for edge in edges)
    assert (strip.x0, strip.x1) == pytest.approx((edges[0].x0, edges[-1].x1))  # 横贯整个宽度


def test_the_header_can_carry_the_capability_legend():
    _, header, _ = figure_with_header(1, 1, (6, 4))

    figure_header(header, "标题", legend=capability_legend)

    assert [text.get_text() for text in header.get_legend().get_texts()] == [
        "图谱检索",
        "GNN",
        "反思校验",
    ]


def test_color_legend_shows_little_gradient_bars():
    _, ax = plt.subplots()
    ax.axis("off")

    color_legend(ax, [("现行打分", "#059669"), ("GNN", "#EA580C")], loc="center")

    legend = ax.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["现行打分", "GNN"]
    green, orange = (handle.get_data() for handle in legend.legend_handles)
    assert green.shape == (64, 64, 4) and orange.shape == (64, 64, 4)
    assert green[2, 2, 3] == 0.0 and green[63, 32, 3] == 1.0  # 只有顶上两个角是透明的
    assert tuple(green[0, 32, :3]) == pytest.approx(to_rgb("#059669"))  # 最上面一行是本色
    assert tuple(green[63, 32, :3]) != pytest.approx(to_rgb("#059669"))  # 往下变浅


def test_difference_text_has_a_sign_unless_it_rounds_to_zero():
    assert signed(1.26) == "+1.3"
    assert signed(-2.5) == "-2.5"
    assert signed(-0.04) == "0.0"
