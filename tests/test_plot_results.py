"""实验结果绘图脚本：纯函数，以及总表的版式（只建图，不落盘）。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "plot_results.py"


@pytest.fixture(scope="module")
def plot():
    # scripts/ 不是包，按文件路径加载；脚本里有 dataclass，加载前要先把它登记到 sys.modules
    spec = importlib.util.spec_from_file_location("plot_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_models_are_styled_in_config_order_with_their_own_brand(plot):
    config = {
        "gateway-qwen": {"model": "Qwen3.8-Flash-Next"},
        "gateway-glm": {"model": "GLM-5.3-Flash"},
        "gateway-deepseek": {"model": "DeepSeek-V4.1-Flash"},
    }

    models = plot.styled_models(["gateway-deepseek", "gateway-glm", "gateway-qwen"], config)

    assert [(m.key, m.icon) for m in models] == [
        ("gateway-qwen", "qwen"),
        ("gateway-glm", "glm"),
        ("gateway-deepseek", "deepseek"),
    ]
    assert len({m.color for m in models}) == 3


def test_models_without_an_icon_or_sharing_a_brand_color_get_a_fallback(plot):
    config = {
        "a": {"model": "GLM-5.3-Flash"},
        "b": {"model": "GPT-4o"},  # 它的标也是黑色的
        "c": {"model": "别的模型"},  # 没有对应的图标
    }

    models = plot.styled_models(["d", "c", "b", "a"], config)  # d 没登记在配置里

    assert [m.key for m in models] == ["a", "b", "c", "d"]  # 没登记的排在最后
    assert [m.icon for m in models] == ["glm", "openai", None, None]
    assert len({m.color for m in models}) == 4  # 同一种颜色不给两个模型用
    assert models[3].name == "d"


def test_difference_note_names_the_significant_pairs(plot):
    names = {"a": "甲", "b": "乙", "c": "丙"}

    def pair(first, second, difference, ci95):
        return {
            "first": first,
            "second": second,
            "endorse_difference": difference,
            "endorse_ci95": ci95,
        }

    pairs = [
        pair("a", "b", 0.02, [-0.004, 0.044]),  # 区间含 0
        pair("a", "c", 0.046, [0.022, 0.07]),
        pair("b", "c", 0.026, [0.0, 0.054]),  # 下限正好是 0，也不算显著
    ]

    note = plot._difference_note(pairs, names)

    assert note == "配对自助法，认可错误率之差：丙 比 甲 高 4.6 个百分点（95% 置信区间 2.2 ～ 7.0）"
    # 差值是后者减前者：这里后者（甲）低 4.6 个百分点
    reverse = plot._difference_note([pair("c", "a", -0.046, [-0.07, -0.022])], names)
    assert (
        reverse
        == "配对自助法，认可错误率之差：丙 比 甲 高 4.6 个百分点（95% 置信区间 -7.0 ～ -2.2）"
    )
    assert "都不显著" in plot._difference_note(pairs[:1], names)


def test_error_rates_come_with_their_interval_and_the_counts(plot):
    models = plot.styled_models(["a", "b"], {"a": {"model": "DeepSeek-X"}, "b": {"model": "GLM-X"}})
    runs = {
        "a": {
            "metrics": {
                "fact_check": {
                    "endorse_false": 35,
                    "endorse_false_rate": 0.07,
                    "n_false": 500,
                    "false_alarm": 34,
                    "false_alarm_rate": 0.068,
                    "n_true": 500,
                }
            }
        },
        "b": {
            "metrics": {
                "fact_check": {
                    "endorse_false": 0,
                    "endorse_false_rate": 0.0,
                    "n_false": 500,
                    "false_alarm": 28,
                    "false_alarm_rate": 0.056,
                    "n_true": 500,
                }
            }
        },
    }

    stats = plot._error_rates(runs, models)

    endorse, alarm = stats[0]
    assert (endorse[0], endorse[3]) == (pytest.approx(7.0), "35 / 500 条")
    assert endorse[1] < 7.0 < endorse[2]  # 置信区间夹着比例
    assert (alarm[0], alarm[3]) == (pytest.approx(6.8), "34 / 500 条")
    # 一条都没认可：比例和区间下限都是 0，但上限不是 0（500 条都没认可，不代表真实比例为 0）
    assert stats[1][0][:2] == (0.0, 0.0) and stats[1][0][2] > 0


def test_error_rates_are_left_out_when_a_kind_has_no_statements(plot):
    models = plot.styled_models(["a"], {"a": {"model": "DeepSeek-X"}})
    runs = {
        "a": {
            "metrics": {
                "fact_check": {
                    "endorse_false": 0,
                    "endorse_false_rate": None,
                    "n_false": 0,
                    "false_alarm": 28,
                    "false_alarm_rate": 0.056,
                    "n_true": 500,
                }
            }
        }
    }

    assert plot._error_rates(runs, models) is None


def test_cost_is_in_millions_of_tokens_and_minutes(plot):
    metrics = {
        "usage": {"prompt_tokens": 1_500_000, "completion_tokens": 500_000},
        "wall_time_s": 120.0,
    }

    assert plot._cost(metrics) == (2.0, 2.0)


def test_cost_axis_gets_at_most_four_ticks(plot):
    # 0.86 → 0, 0.25, 0.5, 0.75, 1；3.18 → 0 到 4；17.6 → 0 到 20；63.2 → 0 到 80
    assert [plot._nice_step(top) for top in (0.86, 3.18, 17.6, 63.2)] == [0.25, 1, 5, 20]


def test_common_datasets_come_first(plot):
    runs = {"other": {}, "fact_check": {}, "medqa_mcq": {}}

    assert plot._datasets(runs) == ["medqa_mcq", "fact_check", "other"]


def test_table_icons_form_one_column_level_with_their_names(plot, monkeypatch):
    # 模型名长短不一，图标不能跟着名字的左边缘走：固定在最左边一列，并且与名字同高
    drawn = []

    def keep(fig, filename):  # 只建图，不落盘
        drawn.append(fig)
        return filename

    monkeypatch.setattr(plot, "_save", keep)
    plot.use_report_style()
    models = plot.styled_models(
        ["a", "b"], {"a": {"model": "DeepSeek-V4.1-Flash"}, "b": {"model": "GLM-5.3-Flash"}}
    )
    metrics = {
        "accuracy": 0.9,
        "accuracy_ci95": [0.88, 0.92],
        "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 500_000},
        "wall_time_s": 60.0,
    }
    runs = {"medqa_mcq": {"a": {"metrics": metrics}, "b": {"metrics": metrics}}}

    plot.plot_table(runs, models, "说明")

    fig = drawn[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    names = [text for text in ax.texts if text.get_text() in {model.name for model in models}]
    icons = [box.offsetbox.get_window_extent(renderer) for box in ax.artists]
    boxes = [text.get_window_extent(renderer) for text in names]
    (header,) = [text for text in ax.texts if text.get_text() == "模型"]
    plt.close(fig)

    assert [text.get_text() for text in names] == [model.name for model in models]
    assert len(icons) == len(models)
    assert all(icon.x0 == pytest.approx(icons[0].x0) for icon in icons)  # 左边缘对齐成一列
    for icon, box in zip(icons, boxes, strict=True):
        assert (icon.y0 + icon.y1) / 2 == pytest.approx((box.y0 + box.y1) / 2)  # 与名字同高
        assert icon.x1 < box.x0  # 在名字左边
    assert header.get_horizontalalignment() == "left"
    assert header.get_position()[0] == names[0].get_position()[0]  # 表头在名字正上方


def test_systems_are_numbered_in_config_order_and_get_dots_from_their_tools(plot, tmp_path):
    path = tmp_path / "systems.toml"
    path.write_text(
        "[systems.baseline]\ntools = []\nreflection = false\n\n"
        '[systems.kg]\ntools = ["kg_search", "kg_disease", "kg_screen"]\nreflection = false\n\n'
        '[systems.kg_gnn]\ntools = ["kg_search", "gnn_rank"]\nreflection = false\n\n'
        "[systems.reflect]\ntools = []\nreflection = true\n",
        encoding="utf-8",
    )

    systems = plot.styled_systems(["kg_gnn", "baseline", "other", "kg"], path)

    assert [(s.key, s.mark, s.label) for s in systems] == [
        ("baseline", "\u2460", "\u2460 \u7eaf LLM"),
        ("kg", "\u2461", "\u2461 + \u56fe\u8c31\u68c0\u7d22"),
        ("kg_gnn", "\u2462", "\u2462 + GNN"),
        ("other", "other", "other"),  # 没登记的系统排在最后，原样用名字
    ]
    assert [s.capabilities for s in systems] == [(), ("kg",), ("kg", "gnn"), ()]
    assert plot.styled_systems(["reflect"], path)[0].capabilities == ("reflection",)
    assert plot.tool_order(path) == ["kg_search", "kg_disease", "kg_screen", "gnn_rank"]


def test_only_models_with_two_complete_systems_are_compared(plot):
    latest = {}
    for model, system, datasets in (
        ("full", "baseline", ("a", "b")),
        ("full", "kg", ("a", "b")),
        ("full", "kg_gnn", ("a",)),  # 只跑了一个评测集，不算
        ("solo", "baseline", ("a", "b")),  # 只有一个系统，没有可比的
        ("partial", "baseline", ("a",)),
        ("partial", "kg", ("a", "b")),
        ("partial", "kg_gnn", ("a", "b")),
    ):
        for dataset in datasets:
            latest[(model, system, dataset)] = {"run_id": f"{model}-{system}-{dataset}"}

    selected = plot.select_models(latest)

    assert set(selected) == {"full", "partial"}
    assert set(selected["full"]) == {"baseline", "kg"}
    assert set(selected["partial"]) == {"kg", "kg_gnn"}
    assert set(selected["partial"]["kg"]) == {"a", "b"}


def test_tool_use_counts_tasks_not_calls(plot, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    rows = [
        {"task_id": "1", "tool_calls": {"kg_search": 2}},  # 同一道题调了两次，只算一道
        {"task_id": "2", "tool_calls": {"kg_search": 1, "kg_disease": 1}},
        {"task_id": "3", "tool_calls": {}},
    ]
    (run / "trajectories.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    assert plot.tool_counts({"run_id": "run"}, tmp_path) == {"kg_search": 2, "kg_disease": 1}
    assert plot.tool_counts({"run_id": "gone"}, tmp_path) is None


def test_system_accuracy_carries_the_model_icon_and_dots_on_every_bar(plot, monkeypatch):
    drawn = []
    monkeypatch.setattr(plot, "_save", lambda fig, filename: drawn.append(fig) or filename)
    plot.use_report_style()
    model = plot.Model("m", "Qwen-X", "qwen", "#082DFF")
    systems = [
        plot.System("baseline", "\u2460", "\u2460 \u7eaf LLM", ()),
        plot.System("kg_gnn", "\u2462", "\u2462 + GNN", ("kg", "gnn")),
    ]
    metrics = {"accuracy": 0.9, "accuracy_ci95": [0.88, 0.92]}
    by_system = {system.key: {"d": {"metrics": metrics}} for system in systems}

    plot.plot_system_accuracy(model, "d", by_system, systems)

    header, ax = drawn[0].axes
    assert [text.get_text() for text in header.texts] == ["Qwen-X"]
    assert header.get_legend() is not None  # 能力圆点的图例
    assert [t.get_text() for t in ax.get_xticklabels()] == [s.label for s in systems]
    assert len(ax.artists) == 2 * (1 + 3)  # 每根柱顶：图标加三个圆点
