"""GNN 消融的绘图脚本：读结果、横轴的排法和图下说明里的纯函数。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "plot_gnn.py"


@pytest.fixture(scope="module")
def plot():
    # scripts/ 不是包，按文件路径加载
    spec = importlib.util.spec_from_file_location("plot_gnn", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_a_layer_panel_lists_the_families_in_order_and_skips_what_is_missing(plot):
    rows = {"gat-l2": 1, "gcn-l2": 1, "sage-max-l2": 1, "gcn-l3": 1}

    shown = plot.structural(rows, "2")

    assert shown == [
        ("gcn-l2", "GCN", "#2563EB"),
        ("sage-max-l2", "最大", "#134E4A"),
        ("gat-l2", "GAT", "#EA580C"),
    ]
    assert plot.structural(rows, "1") == []


def test_the_hidden_figure_groups_gcn_and_gat_by_layer_and_sage_by_aggregation(plot):
    owners = [
        "gat-l1",
        "gcn-l1",
        "gcn-l2",
        "gcn-l3",
        "gcn-l4",
        "sage-mean-l2",
        "sage-sum-l2",
        "sage-max-l2",
        "gat-l2",
        "gat-l3",
        "gat-l4",
    ]

    assert plot.sorted_owners(owners) == [
        "gcn-l1",
        "gcn-l2",
        "gcn-l3",
        "gcn-l4",
        "sage-mean-l2",
        "sage-sum-l2",
        "sage-max-l2",
        "gat-l1",
        "gat-l2",
        "gat-l3",
        "gat-l4",
    ]

    groups = plot.hidden_groups(plot.sorted_owners(owners))

    assert [title for title, _ in groups] == ["GCN", "GraphSAGE", "GAT"]
    assert [[name for _, name in slots] for _, slots in groups] == [
        ["1 层", "2 层", "3 层", "4 层"],
        ["平均", "求和", "最大"],
        ["1 层", "2 层", "3 层", "4 层"],
    ]
    centres = [centre for _, slots in groups for centre, _ in slots]
    assert centres == sorted(centres)
    within = plot.PAIR_STEP + 0.5  # 一对柱子的宽度，加上对与对之间的半格
    assert centres[1] - centres[0] == pytest.approx(within)
    assert centres[4] - centres[3] == pytest.approx(within + plot.GROUP_GAP)  # 换族时多空出一截


def test_the_average_is_taken_before_turning_into_percent(plot):
    # 同 scripts/gnn_ablation.py 写表时的算法：先平均再乘 100，四舍五入的结果才和报告一样
    result = {"written": {"written-1": {"gnn": {"hit1": 0.1}}, "split-10": {"gnn": {"hit1": 0.2}}}}

    assert plot.averaged(result, "gnn", "hit1") == pytest.approx(15.0)
    assert plot.averaged({"written": {}}, "gnn", "hit1") is None  # 一种查询都没有


def _row(plot, correct: int, calls: tuple[int, int] = (1, 0)):
    return plot.QaRow([(89.4, 88.3, 90.4), (21.2, 17.8, 25.0), (12.0, 9.4, 15.1)], calls, correct)


def test_the_note_says_when_every_config_is_identical(plot):
    same = plot.qa_note({"gcn-l1": _row(plot, 3063), "gat-l2": _row(plot, 3063)}, _row(plot, 3063))

    assert same == (
        "2 个配置里 gnn_rank 被调用的次数都一样：选择题 1 次、陈述核对 0 次；三项成绩完全相同，"
        "部署的模型的全量运行也是这样"
    )
    # 部署的模型少对一道：准确率随之不同，说明里点出差在哪
    deployed = plot.QaRow(
        [(89.38, 88.3, 90.36), (21.2, 17.8, 25.0), (12.0, 9.4, 15.1)], (1, 0), 3062
    )
    off_by_one = plot.qa_note({"gcn-l1": _row(plot, 3063)}, deployed)
    assert off_by_one.endswith(
        "三项成绩完全相同；部署的模型的全量运行比它们少对 1 道选择题（答对 3,062 道，这些配置是 3,063 道）"
    )


def test_the_note_tells_configs_apart_when_they_differ(plot):
    other = plot.QaRow([(89.0, 88.0, 90.0), (21.2, 17.8, 25.0), (12.0, 9.4, 15.1)], (2, 0), 3050)

    assert plot.qa_note({"gcn-l1": _row(plot, 3063), "gat-l2": other}, None) == (
        "各配置里 gnn_rank 被调用的次数（选择题 / 陈述核对）：gcn-l1 1 / 0；gat-l2 2 / 0；各配置的成绩不完全相同"
    )
    assert plot.qa_note(
        {"gcn-l1": _row(plot, 3063, (0, 0)), "gat-l2": _row(plot, 3063, (1, 0))}, None
    ).endswith("gat-l2 1 / 0；三项成绩完全相同")


def test_records_are_read_in_time_order(plot, tmp_path):
    for name, value in (("20260101-000000-a", 1), ("20260101-000005-b", 2)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(
            json.dumps({"n_tasks": value}), encoding="utf-8"
        )

    assert [record["n_tasks"] for record in plot.records(tmp_path)] == [1, 2]
