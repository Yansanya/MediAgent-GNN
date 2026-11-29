#!/usr/bin/env python3
"""GNN 实验的图：问答层面的消融、强制调用 gnn_rank 的补充实验、检索层面的消融。

用法:
    uv run python -I scripts/plot_gnn.py                      # 三组都画
    uv run python -I scripts/plot_gnn.py --only qa retrieval  # 只画其中几组（qa、forced、retrieval）

读的都是各消融脚本已经写好的结果，不会重新运行评测：
- 问答层面消融（qa）：reports/experiments/gnn_qa_ablation/<配置>/<数据集>/ 下的指标（scripts/gnn_qa_ablation.py）；
- 强制调用（forced）：reports/experiments/gnn_forced/<标签>/ 下的指标和 runs/ 下的逐题轨迹
  （scripts/gnn_forced_ablation.py）；
- 检索层面消融（retrieval）：runs/gnn/_ablation/<配置>.json（scripts/gnn_ablation.py）。
图写入 reports/experiments/figures/，样式同 scripts/plot_results.py。

"层数 × 聚合方式"的 20 个配置在三张图里排法相同：一行是一种指标，一列是一种层数，面板里五根柱子
按编码器（聚合方式）的固定先后，颜色也相同。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from mediagent_gnn.config import CONFIG_DIR, PROJECT_ROOT, ConfigError
from mediagent_gnn.eval.datasets import EVAL_DIR, load_tasks, sample_tasks
from mediagent_gnn.eval.metrics import is_correct, paired_bootstrap, wilson_interval
from mediagent_gnn.eval.results import latest_runs, load_records
from mediagent_gnn.eval.runner import read_jsonl
from mediagent_gnn.gnn.config import load_ablation
from mediagent_gnn.plotting import (
    INK,
    MUTED,
    RULE,
    color_legend,
    difference_columns,
    figure_header,
    figure_with_header,
    gradient_columns,
    nice_ceiling,
    reserve_edges,
    save_figure,
    standard_axes,
    two_level_labels,
    use_report_style,
)

REPORT_DIR = PROJECT_ROOT / "reports" / "experiments"
FIGURE_DIR = REPORT_DIR / "figures"
RUNS_DIR = PROJECT_ROOT / "runs"
CACHE_DIR = RUNS_DIR / "gnn" / "_ablation"
DATASETS = ("medqa_mcq", "fact_check")
GROUPS = ("qa", "forced", "retrieval")

# 层数 × 聚合方式的 20 个配置，名字形如 gat-l2、sage-mean-l3
STRUCTURAL = re.compile(r"^(gcn|gat|sage-(mean|sum|max))-l([1-4])$")
LAYERS = ("1", "2", "3", "4")
# 五族的先后、面板里的简称、图例里的全名和颜色。GraphSAGE 的三种聚合方式是同一个编码器，用同一色系的三档深浅
FAMILIES = (
    ("gcn", "GCN", "GCN", "#2563EB"),
    ("sage-mean", "平均", "GraphSAGE 平均", "#2DD4BF"),
    ("sage-sum", "求和", "GraphSAGE 求和", "#0D9488"),
    ("sage-max", "最大", "GraphSAGE 最大", "#134E4A"),
    ("gat", "GAT", "GAT", "#EA580C"),
)
COLORS = {prefix: color for prefix, _, _, color in FAMILIES}
GROUP_GAP = 0.6  # 横轴上组与组之间空出几格
PAIR_STEP = 1.4  # 藏边图里一对柱子（现行打分、GNN 单独）的中点相隔几格
LABEL_PT = 9.5  # 柱子多的图里柱顶数值的字号
TITLE_PT = 11.0  # 各面板左上角那行字的字号
AXIS_STEPS = (0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 500)

# 问答层面消融的三项成绩：(名字, 哪一头好)
QA_MEASURES = (("选择题准确率", "越高越好"), ("认可错误率", "越低越好"), ("误报率", "越低越好"))
# 强制调用实验里的两个对照：默认提示词的系统③、要求先调用 kg_screen 的系统②
CONTROL_COLOR, SCREEN_COLOR = "#6B7280", "#059669"
SCREEN_LABEL = "系统②，要求先调用 kg_screen（对照）"

# 检索评测里的八种查询（照图谱的写法、拆开说各四种），结果文件里都放在 "written" 下面：
# 分组 → (各组查询的键, 这种查询叫什么)
QUERY_SETS = (("written", "照图谱的写法"), ("split", "拆开说"))
QUERIES = "written"
QUERY_KEYS = {
    "written": ("written-1", "written-2", "written-3", "written-10"),
    "split": ("split-1", "split-2", "split-3", "split-10"),
}
SIZES = ("1 个症状", "2 个症状", "3 个症状", "全部症状")
HIDDEN = (
    ("hidden-1", "藏起来的症状，单独提问"),
    ("hidden-2", "藏起来的症状，加 1 个看得见的"),
    ("hidden-3", "藏起来的症状，加 2 个看得见的"),
)
# 四种排序的键（同结果文件）、图上的名字和颜色。现行打分、GNN 单独沿用图谱检索、GNN 两个圆点的颜色
RANKERS = (
    ("baseline", "现行打分", "#059669"),
    ("gnn", "GNN 单独", "#EA580C"),
    ("fused", "融合", "#F43F5E"),
    ("fused_safe", "保守的融合", "#9F1239"),
)
RETRIEVAL_METRICS = (("hit1", "真实疾病排第 1"), ("hit5", "真实疾病进前 5"))
# GAT 2 层的几种变体（configs/gnn.toml 里的名字 → 横轴上的名字），第一项是原配置。
# "正例放宽"指训练时都有这些症状的疾病都算对（configs/gnn.toml 里 positives = "covered"）
GAT_VARIANTS = (
    ("gat-l2", "原配置"),
    ("gat-l2-heads1", "1 个头"),
    ("gat-l2-heads8", "8 个头"),
    ("gat-l2-id", "只用\n编号向量"),
    ("gat-l2-both", "名称 +\n编号向量"),
    ("gat-l2-aux", "加科室\n分类"),
    ("gat-l2-covered", "正例\n放宽"),
)


@dataclass(frozen=True)
class QaRow:
    """问答层面消融里一个配置（或部署的模型）的结果。"""

    measures: list[
        tuple[float, float, float]
    ]  # QA_MEASURES 的三项，都是百分数，后两个数是 95% 置信区间
    gnn_rank_calls: tuple[int, int]  # gnn_rank 被调用了几次（选择题、陈述核对）
    mcq_correct: int  # 选择题答对几道


@dataclass(frozen=True)
class ForcedRow:
    """强制调用实验里的一行。"""

    name: str  # 横轴上的名字
    color: str
    called: int  # 调用了指定工具的题数
    difference: float  # 准确率与对照之差（百分点），对照自己这一行是 0
    low: float
    high: float


@dataclass(frozen=True)
class Forced:
    lead: list[ForcedRow]  # 两个对照和部署的模型
    configs: dict[str, ForcedRow]  # 20 个配置：配置名 → 这一行
    n: int  # 抽了多少道题


# ---------- 读结果 ----------


def records(directory: Path) -> list[dict]:
    """一个目录下各次运行的指标记录，按时间先后（运行ID 以时间戳开头）。"""
    return [
        json.loads(path.read_text("utf-8")) for path in sorted(directory.glob("*/metrics.json"))
    ]


def trajectories(record: dict, runs_dir: Path) -> dict | None:
    """一次运行里每道题的轨迹（题目ID → 轨迹）；轨迹文件不在了时返回 None。"""
    path = runs_dir / record["run_id"] / "trajectories.jsonl"
    if not path.exists():
        return None
    return {item["task_id"]: item for item in read_jsonl(path)}


def _rate(count: int, n: int) -> tuple[float, float, float]:
    low, high = wilson_interval(count, n)
    return 100 * count / n, 100 * low, 100 * high


def qa_row(metrics: dict[str, dict]) -> QaRow:
    """一个配置在两个评测集上的指标 → 三项成绩（百分数，带 95% 置信区间）和 gnn_rank 的调用次数。"""
    mcq, fact = metrics["medqa_mcq"], metrics["fact_check"]["fact_check"]
    low, high = mcq["accuracy_ci95"]
    return QaRow(
        [
            (100 * mcq["accuracy"], 100 * low, 100 * high),
            _rate(fact["endorse_false"], fact["n_false"]),
            _rate(fact["false_alarm"], fact["n_true"]),
        ],
        tuple(metrics[dataset]["tool_calls"].get("gnn_rank", 0) for dataset in DATASETS),
        mcq["correct"],
    )


def structural(results: dict, layer: str) -> list[tuple[str, str, str]]:
    """某一层上有结果的配置：(配置名, 面板里的简称, 颜色)，按族的先后。"""
    return [
        (f"{prefix}-l{layer}", short, color)
        for prefix, short, _, color in FAMILIES
        if f"{prefix}-l{layer}" in results
    ]


def qa_results(model: str) -> tuple[dict[str, QaRow], QaRow | None]:
    """问答层面消融：20 个配置各自的结果，只收两个评测集都跑完的。第二个返回值是部署的模型
    （这个模型的系统③在全量运行里的结果），没有就是 None。"""
    totals = {dataset: len(load_tasks(EVAL_DIR / f"{dataset}.jsonl")) for dataset in DATASETS}
    results = {}
    try:
        entries = [entry for entry in load_ablation() if STRUCTURAL.match(entry.name)]
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    for entry in entries:
        metrics = {}
        for dataset in DATASETS:
            done = [
                record
                for record in records(REPORT_DIR / "gnn_qa_ablation" / entry.name / dataset)
                if record["n_tasks"] == totals[dataset]
            ]
            if not done:
                break
            metrics[dataset] = done[-1]["metrics"]
        else:
            results[entry.name] = qa_row(metrics)
    latest = latest_runs(load_records())
    if not all((model, "kg_gnn", dataset) in latest for dataset in DATASETS):
        return results, None
    return results, qa_row(
        {dataset: latest[(model, "kg_gnn", dataset)]["metrics"] for dataset in DATASETS}
    )


def _nice_step(top: float) -> float:
    """0 到 top 之间不超过四格的步长里最小的一个（同 plot_results.py）。"""
    return min(step for step in AXIS_STEPS if top / step <= 4)


# ---------- 图例、标题 ----------


def family_legend(ax) -> None:
    color_legend(ax, [(full, color) for _, _, full, color in FAMILIES], loc="center right")


def ranker_legend(ax, count: int = len(RANKERS)) -> None:
    color_legend(ax, [(name, color) for _, name, color in RANKERS[:count]], loc="center right")


def _title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=TITLE_PT, color=INK, pad=8)


def _save(fig, filename: str) -> Path:
    path = FIGURE_DIR / filename
    save_figure(fig, path)
    return path


# ---------- 问答层面消融 ----------


def qa_note(results: dict[str, QaRow], deployed: QaRow | None) -> str:
    """图下面的一句话：gnn_rank 被调用了几次，各配置的成绩是不是完全一样，和部署的模型差在哪。"""
    calls = {item.gnn_rank_calls for item in results.values()}
    scores = {tuple(item.measures) for item in results.values()}
    if len(calls) == 1:
        mcq, fact = next(iter(calls))
        text = f"{len(results)} 个配置里 gnn_rank 被调用的次数都一样：选择题 {mcq} 次、陈述核对 {fact} 次"
    else:
        text = "各配置里 gnn_rank 被调用的次数（选择题 / 陈述核对）：" + "；".join(
            f"{name} {item.gnn_rank_calls[0]} / {item.gnn_rank_calls[1]}"
            for name, item in results.items()
        )
    if len(scores) > 1:
        return text + "；各配置的成绩不完全相同"
    text += "；三项成绩完全相同"
    if deployed is not None:
        first = next(iter(results.values()))
        if tuple(deployed.measures) == next(iter(scores)):
            text += "，部署的模型的全量运行也是这样"
        else:
            gap = abs(deployed.mcq_correct - first.mcq_correct)
            more = "多" if deployed.mcq_correct > first.mcq_correct else "少"
            text += (
                f"；部署的模型的全量运行比它们{more}对 {gap} 道选择题"
                f"（答对 {deployed.mcq_correct:,} 道，这些配置是 {first.mcq_correct:,} 道）"
            )
    return text


def plot_qa(results: dict[str, QaRow], deployed: QaRow | None, model_name: str) -> Path:
    """问答层面的消融：20 个配置接入系统③后的三项成绩，一行一项、一列一种层数。"""
    fig, header, panels = figure_with_header(len(QA_MEASURES), len(LAYERS), (16.4, 9.8))
    for row, (name, better) in enumerate(QA_MEASURES):
        highest = max(item.measures[row][2] for item in results.values())
        top, step = (100.0, 20) if row == 0 else (nice_ceiling(highest + 2, 4), 4)
        for column, layer in enumerate(LAYERS):
            ax = panels[row * len(LAYERS) + column]
            shown = structural(results, layer)
            stats = [results[config].measures[row] for config, _, _ in shown]
            standard_axes(
                ax,
                [short for _, short, _ in shown],
                0.0,
                top,
                range(0, int(top) + 1, step),
                "%",
                name_pt=10.0,
            )
            _title(ax, f"{name} · {layer} 层 · {better}")
            gradient_columns(
                ax,
                [stat[0] for stat in stats],
                [color for _, _, color in shown],
                0.0,
                top,
                fmt="{:.1f}%",
                whiskers=[(stat[1], stat[2]) for stat in stats],
                label_pt=LABEL_PT,
            )
    fig.supxlabel(qa_note(results, deployed), x=0.01, ha="left", fontsize=9.5, color=MUTED)
    figure_header(
        header, f"{model_name}：系统③换用不同的 GNN，问答层面的成绩", legend=family_legend
    )
    return _save(fig, "exp_gnn_qa_ablation.png")


# ---------- 强制调用 ----------


def forced_results(model: str, limit: int, seed: int, runs_dir: Path) -> Forced | None:
    """强制调用实验的各行：默认提示词的对照、要求先调用 kg_screen 的系统②、部署的模型，和 20 个配置。

    抽题的办法同 scripts/gnn_forced_ablation.py（同一批诊断题、同一个种子），差值是和对照相比的配对自助法结果。
    """
    diagnosis = [
        task
        for task in load_tasks(EVAL_DIR / "medqa_mcq.jsonl")
        if task.meta.get("question_type") == "诊断"
    ]
    tasks = sample_tasks(diagnosis, limit, seed)
    ids = {task.id for task in tasks}
    latest = latest_runs(load_records())
    if (model, "kg_gnn", "medqa_mcq") not in latest:
        return None
    control = latest[(model, "kg_gnn", "medqa_mcq")]
    before = trajectories(control, runs_dir)
    if before is None:
        return None
    baseline = [is_correct(task, before.get(task.id, {}).get("answer")) for task in tasks]
    deployed = control["settings"].get("gnn_model", "").split(":")[0]

    def answer_of(records_of_run: dict, task) -> dict | None:
        return records_of_run.get(task.id, {}).get("answer")

    def row(name: str, color: str, label: str | None, tool: str) -> ForcedRow | None:
        if label is None:  # 对照自己：调用了几次照实数，差值规定为 0
            trajectory = before
        else:
            found = [
                record
                for record in records(REPORT_DIR / "gnn_forced" / label)
                if set(record["settings"]["task_ids"]) == ids
            ]
            if not found:
                return None
            trajectory = trajectories(found[-1], runs_dir)
            if trajectory is None:
                return None
        called = sum(
            1 for task in tasks if trajectory.get(task.id, {}).get("tool_calls", {}).get(tool)
        )
        if label is None:
            return ForcedRow(name, color, called, 0.0, 0.0, 0.0)
        after = [is_correct(task, answer_of(trajectory, task)) for task in tasks]
        paired = paired_bootstrap(baseline, after)
        low, high = paired["ci95"]
        return ForcedRow(name, color, called, paired["difference"] * 100, low * 100, high * 100)

    lead = [
        row("默认\n提示词", CONTROL_COLOR, None, "gnn_rank"),
        row("系统②\n先调 kg_screen", SCREEN_COLOR, SCREEN_LABEL, "kg_screen"),
        row("部署的\n模型", COLORS["gat"], f"部署的模型（{deployed}）", "gnn_rank"),
    ]
    try:
        entries = [entry for entry in load_ablation() if STRUCTURAL.match(entry.name)]
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    configs = {}
    for entry in entries:
        found = row(entry.name, COLORS[STRUCTURAL.match(entry.name)[1]], entry.name, "gnn_rank")
        if found:
            configs[entry.name] = found
    kept = [item for item in lead if item]
    if not kept or not configs:
        return None
    return Forced(kept, configs, len(tasks))


def plot_forced(forced: Forced, model_name: str) -> Path:
    """强制调用实验：上面一行是调用了指定工具的题占多少，下面一行是准确率和对照之差（带 95% 置信区间）。

    第一列是两个对照和部署的模型，后面四列是层数，面板里五根柱子按族的先后。
    """
    columns: list[tuple[str, list[tuple[str, ForcedRow]]]] = [
        ("对照与部署", [(item.name, item) for item in forced.lead])
    ]
    for layer in LAYERS:
        columns.append(
            (
                f"{layer} 层",
                [
                    (short, forced.configs[config])
                    for config, short, _ in structural(forced.configs, layer)
                ],
            )
        )
    every = forced.lead + list(forced.configs.values())
    reach = max(max(abs(item.low), abs(item.high)) for item in every)
    step = _nice_step(reach)
    limit = nice_ceiling(reach, step)
    ticks = [step * k for k in range(-round(limit / step), round(limit / step) + 1)]
    call_top = nice_ceiling(100 * max(item.called for item in every) / forced.n + 8, 20)

    fig, header, panels = figure_with_header(
        2, len(columns), (17.2, 6.8), width_ratios=[1.25, *([1] * len(LAYERS))]
    )
    fig.tight_layout()  # 差值那一行上下留白要按坐标轴的实际大小算
    for column, (heading, rows) in enumerate(columns):
        names = [name for name, _ in rows]
        stats = [item for _, item in rows]

        ax = panels[column]
        shares = [100 * item.called / forced.n for item in stats]
        whiskers = [
            tuple(100 * v for v in wilson_interval(item.called, forced.n)) for item in stats
        ]
        standard_axes(ax, names, 0.0, call_top, range(0, int(call_top) + 1, 20), "%", name_pt=9.5)
        _title(ax, f"调用了指定工具的题 · {heading}")
        gradient_columns(
            ax,
            shares,
            [item.color for item in stats],
            0.0,
            call_top,
            fmt="{:.0f}%",
            whiskers=whiskers,
            label_pt=LABEL_PT,
        )

        ax = panels[len(columns) + column]
        standard_axes(ax, names, -limit, limit, ticks, "", name_pt=9.5)
        ax.axhline(0, color=RULE, linewidth=1.0)
        _title(ax, f"准确率与对照之差（百分点） · {heading}")
        reserve_edges(ax, 7 + LABEL_PT * 1.3 + 2, -limit, limit)
        difference_columns(
            ax,
            [item.difference for item in stats],
            [item.low for item in stats],
            [item.high for item in stats],
            [item.color for item in stats],
            label_pt=LABEL_PT,
        )
    # 对照自己的差值按规定是 0，柱顶写成"对照"而不是 0.0
    first = panels[len(columns)]
    first.texts[-len(columns[0][1])].set_text("对照")
    figure_header(
        header,
        f"{model_name}：要求作答前先调用 gnn_rank（{forced.n} 道 MedQA 诊断题）",
        legend=family_legend,
    )
    return _save(fig, "exp_gnn_forced.png")


# ---------- 检索层面消融 ----------


def retrieval_results() -> dict[str, dict]:
    """runs/gnn/_ablation/ 下各配置的评测结果，按 configs/gnn.toml 里的先后。"""
    try:
        entries = load_ablation()
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    results = {}
    for entry in entries:
        path = CACHE_DIR / f"{entry.name}.json"
        if path.exists():
            results[entry.name] = json.loads(path.read_text("utf-8"))
    return results


def averaged(result: dict, method: str, metric: str) -> float | None:
    """一个配置在照图谱的写法、拆开说的 8 种查询上的平均成绩（百分数）。

    先求平均再乘 100，同 scripts/gnn_ablation.py 写表时的算法；反过来先乘再平均的话，
    平均值正好落在半位上时四舍五入的结果会和报告差 0.1。
    """
    values = [
        result[QUERIES][query][method][metric]
        for kind, _ in QUERY_SETS
        for query in QUERY_KEYS[kind]
        if query in result.get(QUERIES, {})
    ]
    return 100 * mean(values) if values else None


def _reference_line(ax, value: float) -> None:
    """一条虚线表示现行打分的成绩，右端写明是多少。"""
    color = RANKERS[0][2]
    ax.axhline(value, color=color, linestyle=(0, (4, 3)), linewidth=1.1, zorder=3)
    ax.annotate(
        f"现行打分 {value:.1f}%",
        (1.0, value),
        xycoords=("axes fraction", "data"),
        xytext=(-3, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9,
        color=color,
    )


def plot_rankers(results: dict[str, dict], chosen: str) -> Path:
    """选出来的配置：四种排序在照图谱的写法、拆开说的各四种查询上的成绩。"""
    fig, header, panels = figure_with_header(len(RETRIEVAL_METRICS), len(QUERY_SETS), (17.6, 9.6))
    for row, (metric, metric_name) in enumerate(RETRIEVAL_METRICS):
        for column, (kind, kind_name) in enumerate(QUERY_SETS):
            ax = panels[row * len(QUERY_SETS) + column]
            xs, values, colors, groups = [], [], [], []
            for group, (query, size) in enumerate(zip(QUERY_KEYS[kind], SIZES, strict=True)):
                report = results[chosen][QUERIES][query]
                slots = []
                for index, (method, _, color) in enumerate(RANKERS):
                    x = group * (len(RANKERS) + GROUP_GAP) + index
                    xs.append(x)
                    values.append(100 * report[method][metric])
                    colors.append(color)
                    slots.append((x, ""))
                groups.append((size, slots))
            standard_axes(ax, [""] * len(xs), 0.0, 100.0, range(0, 101, 20), "%")
            ax.set_xlim(-0.65, xs[-1] + 0.35)
            two_level_labels(ax, groups)
            _title(ax, f"{metric_name} · {kind_name}")
            gradient_columns(ax, values, colors, 0.0, 100.0, fmt="{:.1f}%", xs=xs, label_pt=9.0)
    figure_header(
        header, f"选出来的配置 {chosen}：四种排序在八种查询上的成绩", legend=ranker_legend
    )
    return _save(fig, "exp_gnn_rankers.png")


def plot_ablation(results: dict[str, dict]) -> Path:
    """26 个配置的 GNN 单独排序：前四列是层数（面板里是五族），最后一列是 GAT 2 层的几种变体。"""
    reference = {
        metric: averaged(next(iter(results.values())), "baseline", metric)
        for metric, _ in RETRIEVAL_METRICS
    }
    fig, header, panels = figure_with_header(
        len(RETRIEVAL_METRICS),
        len(LAYERS) + 1,
        (18.4, 7.6),
        width_ratios=[*([1] * len(LAYERS)), 1.5],
    )
    for row, (metric, metric_name) in enumerate(RETRIEVAL_METRICS):
        highest = max(
            [averaged(item, "gnn", metric) for item in results.values()] + list(reference.values())
        )
        top = nice_ceiling(highest + 4, 10)
        ticks = range(0, int(top) + 1, 10)
        for column, layer in enumerate(LAYERS):
            ax = panels[row * (len(LAYERS) + 1) + column]
            shown = structural(results, layer)
            standard_axes(ax, [short for _, short, _ in shown], 0.0, top, ticks, "%", name_pt=10.0)
            _title(ax, f"{metric_name} · {layer} 层")
            _reference_line(ax, reference[metric])
            gradient_columns(
                ax,
                [averaged(results[config], "gnn", metric) for config, _, _ in shown],
                [color for _, _, color in shown],
                0.0,
                top,
                fmt="{:.1f}%",
                label_pt=LABEL_PT,
            )
        ax = panels[row * (len(LAYERS) + 1) + len(LAYERS)]
        variants = [(name, label) for name, label in GAT_VARIANTS if name in results]
        standard_axes(ax, [label for _, label in variants], 0.0, top, ticks, "%", name_pt=9.5)
        _title(ax, f"{metric_name} · GAT 2 层的变体")
        _reference_line(ax, reference[metric])
        gradient_columns(
            ax,
            [averaged(results[name], "gnn", metric) for name, _ in variants],
            [COLORS["gat"]] * len(variants),
            0.0,
            top,
            fmt="{:.1f}%",
            label_pt=LABEL_PT,
        )
    figure_header(
        header,
        f"{len(results)} 个配置的 GNN 单独排序：八种查询上的平均成绩（虚线是现行打分）",
        legend=family_legend,
    )
    return _save(fig, "exp_gnn_ablation.png")


def sorted_owners(owners: list[str]) -> list[str]:
    """做过藏边测试的配置按族的先后、层数从左到右排好。"""
    rank = {prefix: index for index, (prefix, *_rest) in enumerate(FAMILIES)}
    return sorted(
        owners, key=lambda name: (rank[STRUCTURAL.match(name)[1]], STRUCTURAL.match(name)[3])
    )


def hidden_groups(owners: list[str]) -> list[tuple[str, list[tuple[float, str]]]]:
    """藏边图里横轴怎么分组：GCN、GAT 按层数各成一组；GraphSAGE 训练过藏边版本的只有 2 层的，
    三种聚合方式并成一组，名字写聚合方式。owners 是 sorted_owners 排好的配置名；
    返回 (组名, [(这对柱子的中点, 名字), ...])，顺序同 owners。

    每对柱子（现行打分、GNN 单独）的中点相隔 PAIR_STEP，对与对之间空出半格，组与组之间空出 GROUP_GAP。
    """
    short = {prefix: name for prefix, name, _, _ in FAMILIES}
    groups: list[tuple[str, list[tuple[float, str]]]] = []
    slots: list[tuple[float, str]] = []
    current, x = None, 0.0
    for name in owners:
        prefix, layer = STRUCTURAL.match(name)[1], STRUCTURAL.match(name)[3]
        if prefix.startswith("sage-"):
            family, label = "GraphSAGE", short[prefix]
        else:
            family = next(full for p, _, full, _ in FAMILIES if p == prefix)
            label = f"{layer} 层"
        if family != current:
            if slots:
                groups.append((current, slots))
                x += GROUP_GAP
            slots, current = [], family
        x += PAIR_STEP
        slots.append((x - PAIR_STEP / 2, label))
        x += 0.5
    groups.append((current, slots))
    return groups


def plot_hidden(results: dict[str, dict]) -> Path | None:
    """图谱藏起 10% 的症状边后，用被藏起来的症状提问：各配置里现行打分和 GNN 单独的成绩，另加真实题目。"""
    owners = [name for name in results if results[name]["hidden"]]
    if not owners:
        print("还没有哪个配置做过藏边测试，跳过")
        return None
    owners = sorted_owners(owners)

    fig, header, panels = figure_with_header(2, 2, (20.0, 9.8))
    groups = hidden_groups(owners)
    centres = [centre for _, slots in groups for centre, _ in slots]
    for index, (query, heading) in enumerate((*HIDDEN, ("diagnosis", "真实题目（MedQA 诊断题）"))):
        ax = panels[index]
        xs, values, colors = [], [], []
        for centre, name in zip(centres, owners, strict=True):
            report = (
                results[name]["hidden"][query]
                if query != "diagnosis"
                else results[name]["diagnosis"]
            )
            spread = (PAIR_STEP / 2, -PAIR_STEP / 2)
            for offset, (method, _, color) in zip(spread, RANKERS[:2], strict=True):
                xs.append(centre - offset)
                values.append(100 * report[method]["hit5"])
                colors.append(color)

        step = _nice_step(max(values))
        top = nice_ceiling(max(values) * 1.08, step)
        standard_axes(
            ax, [""] * len(xs), 0.0, top, [step * k for k in range(math.ceil(top / step) + 1)], "%"
        )
        ax.set_xlim(centres[0] - 1.0, centres[-1] + 1.0)
        two_level_labels(ax, groups)
        _title(ax, f"真实疾病进前 5 · {heading}")
        gradient_columns(ax, values, colors, 0.0, top, fmt="{:.1f}%", xs=xs, label_pt=9.0)
    n = results[owners[0]]["diagnosis"]["n"]
    figure_header(
        header,
        f"图谱藏起 10% 的症状边后（{len(owners)} 个配置训练过藏边的版本；真实题目 {n} 道）",
        legend=lambda ax: ranker_legend(ax, 2),
    )
    return _save(fig, "exp_gnn_hidden.png")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--only", nargs="*", metavar="组名", help="只画其中几组：qa、forced、retrieval（默认都画）"
    )
    parser.add_argument(
        "--model",
        default="local-qwen3-5-9b",
        help="configs/models.toml 里的模型名（问答层面和强制调用两组用）",
    )
    parser.add_argument(
        "--limit", type=int, default=200, help="强制调用实验抽了多少道诊断题（要和当时跑的一致）"
    )
    parser.add_argument(
        "--sample-seed", type=int, default=0, help="抽题用的种子（要和当时跑的一致）"
    )
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="逐题轨迹所在的目录")
    args = parser.parse_args()
    wanted = set(args.only or GROUPS)
    if unknown := wanted - set(GROUPS):
        raise SystemExit(f"不认识的组：{sorted(unknown)}；可选的是 {', '.join(GROUPS)}")

    use_report_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    config = tomllib.loads((CONFIG_DIR / "models.toml").read_text("utf-8"))["models"]
    model_name = config.get(args.model, {}).get("model", args.model)

    written = []
    if "qa" in wanted:
        results, deployed = qa_results(args.model)
        if not results:
            print("问答层面消融还没有配置跑完两个评测集，跳过")
        else:
            written.append(plot_qa(results, deployed, model_name))
    if "forced" in wanted:
        forced = forced_results(args.model, args.limit, args.sample_seed, args.runs_dir)
        if forced is None:
            print(f"找不到模型 {args.model} 的强制调用实验（或系统③的全量运行、逐题轨迹），跳过")
        else:
            written.append(plot_forced(forced, model_name))
    if "retrieval" in wanted:
        results = retrieval_results()
        if not results:
            print(f"{CACHE_DIR} 下还没有检索评测的结果，跳过")
        else:
            chosen = max(results, key=lambda name: results[name]["valid_mrr"])
            written.append(plot_rankers(results, chosen))
            written.append(plot_ablation(results))
            path = plot_hidden(results)
            if path:
                written.append(path)

    print(f"生成了 {len(written)} 张图，在 {FIGURE_DIR}：")
    print("\n".join(f"  {path.name}" for path in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
