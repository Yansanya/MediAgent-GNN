"""绘图的公共设置：模型图标和标准柱状图。"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import pytest

from mediagent_gnn.plotting import (
    CAPABILITIES,
    add_capabilities,
    add_icon,
    capability_dot_pt,
    capability_legend,
    gradient_columns,
    load_capability,
    load_icon,
    nice_ceiling,
    reserve_top,
    standard_axes,
    ticks_between,
)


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
