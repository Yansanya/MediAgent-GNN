#!/usr/bin/env python3
"""把各次运行的指标画成图：准确率、幻觉指标、成本，以及一张总表。

用法:
    uv run python -I scripts/plot_results.py [--system baseline]      # 横轴是各模型，画其中一个系统
    uv run python -I scripts/plot_results.py --compare-systems        # 横轴是各系统（①②③…），每个模型一套

与 scripts/collect_results.py 读同一批运行记录：同一模型、系统、数据集有多次运行时取最新的一次。
图写入 reports/experiments/figures/，用的是 mediagent_gnn.plotting 里的标准样式（渐变柱，柱顶标
数值和图标），模型图标来自 reports/assets/model_icons/。

陈述核对图下方的差值说明要用到逐题答案，需要 runs/ 下还留着这些运行的轨迹，并且评测集此后
没有被重新构建过；不具备这个条件时只省略这句话，图照常生成。
"""

from __future__ import annotations

import argparse
import math
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from mediagent_gnn.config import CONFIG_DIR, PROJECT_ROOT
from mediagent_gnn.eval.cross import Run, analyze, load_answers
from mediagent_gnn.eval.datasets import EVAL_DIR, file_sha256, load_tasks
from mediagent_gnn.eval.metrics import is_correct, paired_bootstrap, wilson_interval
from mediagent_gnn.eval.results import DATASET_NAMES, REPORT_DIR, latest_runs, load_records
from mediagent_gnn.eval.runner import read_jsonl
from mediagent_gnn.plotting import (
    CAPABILITY_NAMES,
    INK,
    MUTED,
    RULE,
    add_icon,
    capability_legend,
    difference_columns,
    figure_header,
    figure_with_header,
    gradient_columns,
    nice_ceiling,
    reserve_edges,
    save_figure,
    standard_axes,
    ticks_between,
    two_level_labels,
    use_report_style,
)

RUNS_DIR = PROJECT_ROOT / "runs"
FIGURE_DIR = PROJECT_ROOT / "reports" / "experiments" / "figures"

SYSTEM_NAMES = {"baseline": "系统①（纯 LLM）"}
# 各系统在横轴上的序号，按 configs/systems.toml 里的先后
MARKS = "①②③④⑤⑥⑦⑧⑨"
# 每种能力在系统配置里对应的工具；反思校验没有工具，看 reflection 这一项
CAPABILITY_TOOLS = (("kg", "kg_search"), ("gnn", "gnn_rank"))

# 总表里模型一列的版式（横坐标是坐标轴宽度的比例）：最左边是一列对齐的图标，右边是左对齐的模型名
ICON_X, NAME_X = 0.009, 0.04

# 模型名里的关键词 → (图标名, 品牌色)
BRANDS = {
    "deepseek": ("deepseek", "#4D6BFE"),
    "glm": ("glm", "#111827"),
    "qwen": ("qwen", "#082DFF"),
    "gpt": ("openai", "#111827"),
    "openai": ("openai", "#111827"),
}
FALLBACK_COLORS = ("#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3")

# 准确率图单独成图，柱顶的数值和图标比别的图里大一号
ACCURACY_LABEL_PT = 13.0
ACCURACY_ICON_PT = 30.0

# 纵轴刻度的候选步长：取让刻度不超过四格的最大的一个
AXIS_STEPS = (0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 500)

# 陈述核对的两类错误：(图上的名字, 一句话解释, 记录里数量的键, 比例的键, 总数的键)
ERROR_RATES = (
    (
        "认可错误率",
        "错误陈述被判为正确，越低越好",
        "endorse_false",
        "endorse_false_rate",
        "n_false",
    ),
    ("误报率", "正确陈述被判为错误，越低越好", "false_alarm", "false_alarm_rate", "n_true"),
)


@dataclass(frozen=True)
class Model:
    """一个模型在图里的样子。key 是 configs/models.toml 和运行记录里的名字。"""

    key: str
    name: str  # 模型名
    icon: str | None  # 图标文件名；没有对应图标时为 None
    color: str  # 品牌色


def styled_models(keys: list[str], config: dict[str, dict]) -> list[Model]:
    """按配置里的顺序给模型配图标和颜色；同一种颜色只给一个模型用。

    config 是 configs/models.toml 里 models 一节；没登记在里面的模型排在最后。
    """
    ordered = [key for key in config if key in keys] + sorted(set(keys) - set(config))
    models, used = [], set()
    for index, key in enumerate(ordered):
        name = config.get(key, {}).get("model", key)
        icon, brand = next(
            (value for word, value in BRANDS.items() if word in name.lower()), (None, None)
        )
        if brand and brand not in used:
            color = brand
        else:
            color = FALLBACK_COLORS[index % len(FALLBACK_COLORS)]
        used.add(color)
        models.append(Model(key, name, icon, color))
    return models


def select_runs(system: str) -> dict[str, dict[str, dict]]:
    """数据集 → 模型 → 运行记录，只含指定系统的。"""
    selected: dict[str, dict[str, dict]] = defaultdict(dict)
    for (model, run_system, dataset), record in latest_runs(load_records()).items():
        if run_system == system:
            selected[dataset][model] = record
    return selected


def load_per_question(
    runs_by_model: dict[str, dict], models: list[Model], dataset: str, runs_dir: Path
) -> tuple[dict, dict[str, dict]] | None:
    """逐题分析要用的题目和各次运行提交的答案；运行目录不在了或评测集变过时返回 None。"""
    dataset_file = EVAL_DIR / f"{dataset}.jsonl"
    if not dataset_file.exists():
        print(f"找不到评测集 {dataset_file}，跳过 {dataset} 的逐题分析")
        return None
    answers = {}
    for model in models:
        record = runs_by_model[model.key]
        run_dir = runs_dir / record["run_id"]
        if record["settings"]["dataset_sha256"] != file_sha256(dataset_file):
            print(f"运行之后评测集被重新构建过，跳过 {dataset} 的逐题分析")
            return None
        if not (run_dir / "trajectories.jsonl").exists():
            print(f"找不到 {run_dir / 'trajectories.jsonl'}，跳过 {dataset} 的逐题分析")
            return None
        answers[model.key] = load_answers(run_dir)
    tasks = {task.id: task for task in load_tasks(dataset_file)}
    shared = set.intersection(*(set(answer) for answer in answers.values()))
    return {task_id: tasks[task_id] for task_id in sorted(shared)}, answers


def _accuracy(metrics: dict | None) -> tuple[float, float, float] | None:
    """准确率及其 95% 置信区间，都是百分数；没有题时为 None。"""
    if not metrics or metrics["accuracy"] is None or not metrics["accuracy_ci95"]:
        return None
    low, high = metrics["accuracy_ci95"]
    return metrics["accuracy"] * 100, low * 100, high * 100


def _cost(metrics: dict) -> tuple[float, float]:
    """token 用量（M，即百万个）和耗时（分钟）。

    算法同 collect_results.py，只是那边的 token 以万为单位。
    """
    usage = metrics["usage"]
    tokens = (usage["prompt_tokens"] + usage["completion_tokens"]) / 1_000_000
    return tokens, metrics["wall_time_s"] / 60


def _error_rates(runs_by_model: dict[str, dict], models: list[Model]) -> list[list[tuple]] | None:
    """陈述核对里各模型的两类错误率。

    每个模型一项；每一项依次对应 ERROR_RATES 里的一类，是 (比例, 置信区间下限, 上限, "数量 / 总数")，
    前三个都是百分数。哪一类没有陈述时返回 None。
    """
    stats = []
    for model in models:
        check = runs_by_model[model.key]["metrics"]["fact_check"]
        row = []
        for _, _, count_key, rate_key, n_key in ERROR_RATES:
            interval = wilson_interval(check[count_key], check[n_key])
            if interval is None:
                return None
            row.append(
                (
                    check[rate_key] * 100,
                    interval[0] * 100,
                    interval[1] * 100,
                    f"{check[count_key]} / {check[n_key]:,} 条",
                )
            )
        stats.append(row)
    return stats


def _datasets(runs: dict[str, dict[str, dict]]) -> list[str]:
    """有运行记录的数据集，常见的两个排在前面。"""
    return list(dict.fromkeys(dataset for dataset in (*DATASET_NAMES, *runs) if dataset in runs))


def _kind(dataset: str) -> str:
    return DATASET_NAMES.get(dataset, dataset).split()[0]


def _nice_step(top: float) -> float:
    """让 0 到 top 之间不超过四格的最大的"整"步长。"""
    return min(step for step in AXIS_STEPS if top / step <= 4)


def _save(fig, filename: str) -> Path:
    """把图存进 FIGURE_DIR，返回路径；main 据此报告这次实际生成了哪些图。"""
    path = FIGURE_DIR / filename
    save_figure(fig, path)
    return path


def plot_accuracy(dataset, runs_by_model, models, *, zoom: bool = False) -> Path:
    """一个评测集的准确率：每个模型一根渐变柱，柱顶标着数值和图标。

    默认纵轴从 0 画起。zoom 为真时从略低于最小置信区间的地方画起，差别看得更清楚，图上会写明起点。
    """
    stats = [_accuracy(runs_by_model[model.key]["metrics"]) for model in models]
    low = math.floor(min(s[1] for s in stats)) - 1 if zoom else 0.0
    top = math.ceil(max(s[2] for s in stats)) + 1 if zoom else 100.0

    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    ticks = range(0, 101, 20) if not zoom else ticks_between(low, top, 2)
    standard_axes(ax, [model.name for model in models], low, top, ticks, "%")
    if zoom:
        ax.text(
            0,
            1.004,
            f"纵轴从 {low:g}% 起",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.5,
            color=MUTED,
        )
    gradient_columns(
        ax,
        [s[0] for s in stats],
        [model.color for model in models],
        low,
        top,
        fmt="{:.1f}%",
        icons=[model.icon for model in models],
        whiskers=[(s[1], s[2]) for s in stats],
        label_pt=ACCURACY_LABEL_PT,
        icon_pt=ACCURACY_ICON_PT,
    )
    return _save(fig, f"exp_accuracy_{dataset}{'_zoom' if zoom else ''}.png")


def plot_cost(dataset, runs_by_model, models) -> Path:
    """一个评测集的成本：token 用量（M）和耗时（min）各是一张渐变柱状图，数值后面直接带单位。"""
    costs = [_cost(runs_by_model[model.key]["metrics"]) for model in models]
    measures = [
        ("token 用量（M）", "{:.2f}M", [tokens for tokens, _ in costs]),
        ("耗时（min）", "{:.1f} min", [minutes for _, minutes in costs]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    for ax, (name, fmt, values) in zip(axes, measures, strict=True):
        step = _nice_step(max(values))
        ceiling = nice_ceiling(max(values), step)
        ticks = [step * k for k in range(math.ceil(ceiling / step) + 1)]
        standard_axes(ax, [model.name for model in models], 0.0, ceiling, ticks, name_pt=10.0)
        ax.set_title(name, loc="left", fontsize=12, color=INK)
        gradient_columns(
            ax,
            values,
            [model.color for model in models],
            0.0,
            ceiling,
            fmt=fmt,
            icons=[model.icon for model in models],
        )
    return _save(fig, f"exp_cost_{dataset}.png")


def _difference_note(pairs: list[dict], names: dict[str, str]) -> str:
    """认可错误率两两之差里，置信区间不含 0 的那些写成一句话；都不显著时也说明一下。"""
    clear = []
    for pair in pairs:
        low, high = pair["endorse_ci95"]
        difference = pair["endorse_difference"]
        if low <= 0 <= high:
            continue
        higher, lower = (
            (pair["second"], pair["first"]) if difference > 0 else (pair["first"], pair["second"])
        )
        clear.append(
            f"{names[higher]} 比 {names[lower]} 高 {abs(difference) * 100:.1f} 个百分点"
            f"（95% 置信区间 {low * 100:.1f} ～ {high * 100:.1f}）"
        )
    if not clear:
        return "配对自助法：认可错误率的两两之差都不显著（95% 置信区间含 0）"
    return "配对自助法，认可错误率之差：" + "；".join(clear)


def plot_fact_check_errors(runs_by_model, models, difference: str | None) -> Path | None:
    """陈述核对的两类错误率：认可错误率和误报率各是一张渐变柱状图，都越低越好。

    difference 是配对自助法给出的差值说明，有就写在图的下方。
    """
    stats = _error_rates(runs_by_model, models)
    if stats is None:
        print("陈述核对里没有错误陈述或正确陈述，跳过两类错误率的图")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    for index, (ax, (name, meaning, *_)) in enumerate(zip(axes, ERROR_RATES, strict=True)):
        rates, lows, highs, counts = (
            list(column) for column in zip(*(row[index] for row in stats), strict=True)
        )
        ceiling = nice_ceiling(max(highs), 4)
        standard_axes(
            ax,
            [model.name for model in models],
            0.0,
            ceiling,
            range(0, int(ceiling) + 1, 4),
            "%",
            name_pt=10.0,
        )
        ax.set_title(name, loc="left", fontsize=12, color=INK, pad=20)
        ax.annotate(
            meaning,
            (0, 1.0),
            xycoords="axes fraction",
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=9.5,
            color=MUTED,
        )
        gradient_columns(
            ax,
            rates,
            [model.color for model in models],
            0.0,
            ceiling,
            fmt="{:.1f}%",
            icons=[model.icon for model in models],
            whiskers=list(zip(lows, highs, strict=True)),
            subs=counts,
        )
    if difference:
        # 显著的差值不止一句时一句一行，免得超出图宽被截掉
        fig.supxlabel(
            difference.replace("；", "；\n"), x=0.01, ha="left", fontsize=9.5, color=MUTED
        )
    return _save(fig, "exp_fact_check_errors.png")


def _accuracy_cell(metrics: dict) -> tuple[str, str, float | None]:
    accuracy = _accuracy(metrics)
    if not accuracy:
        return "—", "", None
    return f"{accuracy[0]:.1f}%", f"{accuracy[1]:.1f} – {accuracy[2]:.1f}", accuracy[0]


def _rate_cell(metrics: dict, count_key: str, rate_key: str, n_key: str) -> tuple[str, str, float]:
    check = metrics["fact_check"]
    return (
        f"{check[rate_key] * 100:.1f}%",
        f"{check[count_key]} / {check[n_key]:,} 条",
        check[rate_key] * 100,
    )


def _cost_cell(metrics: dict, index: int, fmt: str) -> tuple[str, str, float]:
    value = _cost(metrics)[index]
    return fmt.format(value), "", value


def plot_table(runs, models: list[Model], note: str) -> Path:
    """把关键数字排成一张表：每行一个模型，各列里最好的数加粗。"""
    datasets = _datasets(runs)
    columns = []  # (类别, 指标, 取值函数, 哪一头更好)
    for dataset in datasets:
        columns.append(
            (
                _kind(dataset),
                "准确率",
                lambda m, d=dataset: _accuracy_cell(runs[d][m.key]["metrics"]),
                "max",
            )
        )
    for label, count_key, rate_key, n_key in (
        ("认可错误率 ↓", "endorse_false", "endorse_false_rate", "n_false"),
        ("误报率 ↓", "false_alarm", "false_alarm_rate", "n_true"),
    ):
        if "fact_check" in runs:
            columns.append(
                (
                    "陈述核对",
                    label,
                    lambda m, c=count_key, r=rate_key, n=n_key: _rate_cell(
                        runs["fact_check"][m.key]["metrics"], c, r, n
                    ),
                    "min",
                )
            )
    for dataset in datasets:
        for index, fmt, label in ((0, "{:.2f}", "token 用量（M）"), (1, "{:.1f}", "耗时（min）")):
            columns.append(
                (
                    _kind(dataset),
                    label,
                    lambda m, d=dataset, i=index, f=fmt: _cost_cell(
                        runs[d][m.key]["metrics"], i, f
                    ),
                    "min",
                )
            )

    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    header_h = 0.26
    row_h = (1 - header_h) / len(models)
    model_w = 0.2
    col_w = (1 - model_w) / len(columns)
    ax.add_patch(Rectangle((0, 1 - header_h), 1, header_h, color="#F3F4F6", linewidth=0))
    ax.text(
        NAME_X,
        1 - header_h / 2,
        "模型",
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold",
    )
    for ci, (kind, label, value_of, better) in enumerate(columns):
        x = model_w + col_w * (ci + 0.5)
        values = [value_of(model) for model in models]
        scores = [value[2] for value in values if value[2] is not None]
        best = (max if better == "max" else min)(scores) if scores else None
        ax.text(x, 1 - header_h * 0.29, kind, ha="center", va="center", fontsize=8.5, color=MUTED)
        ax.text(
            x,
            1 - header_h * 0.72,
            label,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
        )
        for ri, (main, sub, value) in enumerate(values):
            y0 = 1 - header_h - row_h * (ri + 1)
            ax.text(
                x,
                y0 + row_h * (0.62 if sub else 0.5),
                main,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold" if value is not None and value == best else "normal",
            )
            if sub:
                ax.text(
                    x, y0 + row_h * 0.27, sub, ha="center", va="center", fontsize=8, color=MUTED
                )
    for ri, model in enumerate(models):
        y0 = 1 - header_h - row_h * (ri + 1)
        if ri % 2 == 0:
            ax.add_patch(Rectangle((0, y0), 1, row_h, color="#FAFAFA", linewidth=0))
        ax.plot([0, 1], [y0, y0], color=RULE, linewidth=0.6)
        # 图标在最左边单独成一列，各行对齐、与模型名同高；名字左对齐，长短不一不影响图标的位置
        ax.text(NAME_X, y0 + row_h / 2, model.name, ha="left", va="center", fontsize=10.5)
        if model.icon:
            add_icon(
                ax,
                model.icon,
                (ICON_X, y0 + row_h / 2),
                xcoords="axes fraction",
                ha="left",
                va="center",
                size=22.0,
            )
    fig.suptitle("关键数字一览", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.supxlabel(
        f"{note} · 加粗的是各列里最好的数；准确率下方是 95% 置信区间",
        x=0.01,
        ha="left",
        fontsize=8.5,
        color=MUTED,
    )
    return _save(fig, "exp_table.png")


# ---------- 同一个模型上比较各个系统 ----------


@dataclass(frozen=True)
class System:
    """一个系统在图里的样子。key 是 configs/systems.toml 和运行记录里的名字。"""

    key: str
    mark: str  # 序号，如 "②"
    label: str  # 横轴上的名字，如 "② + 图谱检索"
    capabilities: tuple[str, ...]  # 具备的能力，是底座圆点的名字


@dataclass(frozen=True)
class Contrast:
    """差值图里的一个面板：相邻两个系统在某个指标上的差。"""

    title: str
    better: str  # 越高越好 / 越低越好
    rows: list[tuple[str, float, float, float]]  # ("② − ①", 差值, 置信区间下限, 上限)，都是百分点


def _systems_config(path: Path) -> dict[str, dict]:
    return tomllib.loads(path.read_text("utf-8"))["systems"] if path.exists() else {}


def styled_systems(keys: list[str], path: Path = CONFIG_DIR / "systems.toml") -> list[System]:
    """按 configs/systems.toml 里的先后给系统编号，并由它拿到的工具得出具备的能力。

    横轴上的名字写它最新加上的那个能力（如 "② + 图谱检索"），什么都没加的是 "① 纯 LLM"。
    不在配置文件里的系统排在最后，原样用名字、不编号。
    """
    config = _systems_config(path)
    ordered = [key for key in config if key in keys] + sorted(set(keys) - set(config))
    styled = []
    for index, key in enumerate(ordered):
        setting = config.get(key, {})
        capabilities = tuple(
            name for name, tool in CAPABILITY_TOOLS if tool in setting.get("tools", [])
        )
        if setting.get("reflection"):
            capabilities += ("reflection",)
        mark = MARKS[index]
        if key not in config:
            styled.append(System(key, key, key, ()))
        elif capabilities:
            styled.append(
                System(key, mark, f"{mark} + {CAPABILITY_NAMES[capabilities[-1]]}", capabilities)
            )
        else:
            styled.append(System(key, mark, f"{mark} 纯 LLM", ()))
    return styled


def tool_order(path: Path = CONFIG_DIR / "systems.toml") -> list[str]:
    """各工具的先后：按 configs/systems.toml 里第一次出现的顺序。"""
    return list(
        dict.fromkeys(
            tool for setting in _systems_config(path).values() for tool in setting.get("tools", [])
        )
    )


def select_models(
    latest: dict[tuple[str, str, str], dict],
) -> dict[str, dict[str, dict[str, dict]]]:
    """把最新的一次运行按模型整理：模型 → 系统 → 数据集。

    每个模型只留跑遍了它所有数据集的系统；这样的系统至少要有两个才收进来，否则没有可比的。
    """
    seen: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for (model, system, dataset), record in latest.items():
        seen[model][system][dataset] = record
    selected = {}
    for model, by_system in seen.items():
        datasets = {dataset for runs in by_system.values() for dataset in runs}
        full = {system: runs for system, runs in by_system.items() if len(runs) == len(datasets)}
        if len(full) >= 2:
            selected[model] = full
    return selected


def _system_style(model: Model, systems: list[System]) -> tuple[list, list, list]:
    """各系统柱子的颜色、柱顶的模型图标、底座圆点：同一个模型，颜色和图标都一样，靠圆点区分系统。"""
    return (
        [model.color] * len(systems),
        [model.icon] * len(systems),
        [system.capabilities for system in systems],
    )


def plot_system_accuracy(
    model,
    dataset,
    by_system: dict[str, dict[str, dict]],
    systems: list[System],
    *,
    zoom: bool = False,
) -> Path:
    """同一模型上各系统在一个评测集的准确率：每个系统一根渐变柱，柱顶是数值、模型图标和底座圆点。

    默认纵轴从 0 画起。zoom 为真时从略低于最小置信区间的地方画起，图上会写明起点。
    """
    stats = [_accuracy(by_system[system.key][dataset]["metrics"]) for system in systems]
    low = math.floor(min(s[1] for s in stats)) - 1 if zoom else 0.0
    top = math.ceil(max(s[2] for s in stats)) + 1 if zoom else 100.0
    colors, icons, capabilities = _system_style(model, systems)

    fig, header, (ax,) = figure_with_header(1, 1, (6.4, 5.4))
    standard_axes(
        ax,
        [system.label for system in systems],
        low,
        top,
        range(0, 101, 20) if not zoom else ticks_between(low, top, 2),
        "%",
    )
    if zoom:
        ax.text(
            0,
            1.0,
            f"纵轴从 {low:g}% 起",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.5,
            color=MUTED,
        )
    gradient_columns(
        ax,
        [s[0] for s in stats],
        colors,
        low,
        top,
        fmt="{:.1f}%",
        icons=icons,
        capabilities=capabilities,
        whiskers=[(s[1], s[2]) for s in stats],
        label_pt=ACCURACY_LABEL_PT,
        icon_pt=ACCURACY_ICON_PT,
    )
    figure_header(header, model.name, legend=capability_legend)
    return _save(fig, f"exp_systems_{model.key}_accuracy_{dataset}{'_zoom' if zoom else ''}.png")


def plot_system_cost(
    model, dataset, by_system: dict[str, dict[str, dict]], systems: list[System]
) -> Path:
    """同一模型上各系统在一个评测集的成本：token 用量（M）和耗时（min）各是一张渐变柱状图。"""
    costs = [_cost(by_system[system.key][dataset]["metrics"]) for system in systems]
    measures = [
        ("token 用量（M）", "{:.2f}M", [tokens for tokens, _ in costs]),
        ("耗时（min）", "{:.1f} min", [minutes for _, minutes in costs]),
    ]
    colors, icons, capabilities = _system_style(model, systems)

    fig, header, axes = figure_with_header(1, 2, (11.6, 5.4))
    for ax, (name, fmt, values) in zip(axes, measures, strict=True):
        step = _nice_step(max(values))
        ceiling = nice_ceiling(max(values), step)
        ticks = [step * k for k in range(math.ceil(ceiling / step) + 1)]
        standard_axes(ax, [system.label for system in systems], 0.0, ceiling, ticks, name_pt=10.0)
        ax.set_title(name, loc="left", fontsize=12, color=INK)
        gradient_columns(
            ax,
            values,
            colors,
            0.0,
            ceiling,
            fmt=fmt,
            icons=icons,
            capabilities=capabilities,
        )
    figure_header(header, model.name, legend=capability_legend)
    return _save(fig, f"exp_systems_{model.key}_cost_{dataset}.png")


def _correct(task, run) -> bool:
    return is_correct(task, run.get(task.id))


def _verdict(wanted: str):
    """一次运行把题判成 wanted 的 0/1 结果；没提交算没有。"""
    return lambda task, run: bool(run.get(task.id)) and run[task.id]["verdict"] == wanted


def _contrast(label: str, selected: list, before: dict, after: dict, outcome) -> tuple:
    """后一次运行减前一次：同一批题上某个 0/1 结果之差和 95% 置信区间，单位是百分点。"""
    result = paired_bootstrap(
        [outcome(task, before) for task in selected], [outcome(task, after) for task in selected]
    )
    low, high = result["ci95"]
    return label, result["difference"] * 100, low * 100, high * 100


def _system_rows(
    pairs: list[tuple[System, System]], selected: list, answers: dict, outcome
) -> list[tuple]:
    """相邻两个系统两两之差（后一个减前一个），一个指标的面板里一对系统一行。"""
    return [
        _contrast(
            f"{second.mark} − {first.mark}",
            selected,
            answers[first.key],
            answers[second.key],
            outcome,
        )
        for first, second in pairs
    ]


def system_contrasts(
    by_system: dict[str, dict[str, dict]], systems: list[System], runs_dir: Path
) -> list[Contrast] | None:
    """相邻两个系统（后一个减前一个）之差：各评测集的准确率，陈述核对再加上两类错误率。

    差是同一批题上配对自助法算出来的，带 95% 置信区间，单位是百分点。要用到逐题答案，
    哪一步不具备条件（运行目录不在了、评测集变过）就返回 None。
    """
    pairs = list(pairwise(systems))
    datasets = _datasets(dict.fromkeys(dataset for runs in by_system.values() for dataset in runs))
    contrasts = []
    for dataset in datasets:
        runs = {system.key: by_system[system.key][dataset] for system in systems}
        loaded = load_per_question(runs, systems, dataset, runs_dir)
        if loaded is None:
            return None
        tasks, answers = loaded
        ordered = list(tasks.values())
        contrasts.append(
            Contrast(
                f"{_kind(dataset)}准确率",
                "越高越好",
                _system_rows(pairs, ordered, answers, _correct),
            )
        )
        if ordered[0].task_type == "fact_check":
            # 认可错误率：错误陈述被判成正确；误报率：正确陈述被判成错误
            for title, gold, wanted in (("认可错误率", "错误", "正确"), ("误报率", "正确", "错误")):
                selected = [task for task in ordered if task.gold["verdict"] == gold]
                contrasts.append(
                    Contrast(
                        title, "越低越好", _system_rows(pairs, selected, answers, _verdict(wanted))
                    )
                )
    return contrasts


def _endorse_pairs(contrasts: list[Contrast]) -> list[dict]:
    """认可错误率那一面板，写成 _difference_note 认的格式。"""
    for contrast in contrasts:
        if contrast.title == "认可错误率":
            return [
                {
                    "first": label.split(" − ")[0],
                    "second": label.split(" − ")[1],
                    "endorse_difference": value / 100,
                    "endorse_ci95": [low / 100, high / 100],
                }
                for label, value, low, high in contrast.rows
            ]
    return []


def plot_system_errors(
    model, by_system: dict[str, dict[str, dict]], systems: list[System], difference: str | None
) -> Path | None:
    """同一模型上各系统在陈述核对里的两类错误率：认可错误率和误报率各是一张渐变柱状图，都越低越好。

    difference 是配对自助法给出的差值说明，有就写在图的下方。
    """
    stats = _error_rates(
        {system.key: by_system[system.key]["fact_check"] for system in systems}, systems
    )
    if stats is None:
        print("陈述核对里没有错误陈述或正确陈述，跳过两类错误率的图")
        return None
    colors, icons, capabilities = _system_style(model, systems)

    fig, header, axes = figure_with_header(1, 2, (11.6, 5.4))
    for index, (ax, (name, meaning, *_)) in enumerate(zip(axes, ERROR_RATES, strict=True)):
        rates, lows, highs, counts = (
            list(column) for column in zip(*(row[index] for row in stats), strict=True)
        )
        ceiling = nice_ceiling(max(highs), 4)
        standard_axes(
            ax,
            [system.label for system in systems],
            0.0,
            ceiling,
            range(0, int(ceiling) + 1, 4),
            "%",
            name_pt=10.0,
        )
        ax.set_title(name, loc="left", fontsize=12, color=INK, pad=20)
        ax.annotate(
            meaning,
            (0, 1.0),
            xycoords="axes fraction",
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=9.5,
            color=MUTED,
        )
        gradient_columns(
            ax,
            rates,
            colors,
            0.0,
            ceiling,
            fmt="{:.1f}%",
            icons=icons,
            capabilities=capabilities,
            whiskers=list(zip(lows, highs, strict=True)),
            subs=counts,
        )
    if difference:
        fig.supxlabel(
            difference.replace("；", "；\n"), x=0.01, ha="left", fontsize=9.5, color=MUTED
        )
    figure_header(header, model.name, legend=capability_legend)
    return _save(fig, f"exp_systems_{model.key}_fact_check_errors.png")


def plot_system_difference(model, contrasts: list[Contrast]) -> Path:
    """相邻两个系统之差，每个指标一张：柱子从 0 画起，正的向上、负的向下，带 95% 置信区间。"""
    fig, header, axes = figure_with_header(1, len(contrasts), (4.2 * len(contrasts), 5.4))
    fig.tight_layout()  # 上下留白要按坐标轴的实际大小算，先把版式定下来
    bound = max(abs(side) for c in contrasts for _, _, low, high in c.rows for side in (low, high))
    step = _nice_step(bound)
    limit = nice_ceiling(bound, step)
    ticks = [step * k for k in range(-round(limit / step), round(limit / step) + 1)]
    for ax, contrast in zip(axes, contrasts, strict=True):
        standard_axes(ax, [row[0] for row in contrast.rows], -limit, limit, ticks, "", name_pt=12.0)
        ax.axhline(0, color=RULE, linewidth=1.0)
        ax.set_title(contrast.title, loc="left", fontsize=12, color=INK, pad=20)
        ax.annotate(
            f"{contrast.better} · 单位是百分点",
            (0, 1.0),
            xycoords="axes fraction",
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=9.5,
            color=MUTED,
        )
        reserve_edges(ax, 7 + 11.5 * 1.3 + 2, -limit, limit)
        difference_columns(
            ax,
            [row[1] for row in contrast.rows],
            [row[2] for row in contrast.rows],
            [row[3] for row in contrast.rows],
            [model.color] * len(contrast.rows),
        )
    figure_header(header, model.name)
    return _save(fig, f"exp_systems_{model.key}_difference.png")


def tool_counts(record: dict, runs_dir: Path) -> dict[str, int] | None:
    """一次运行里用到了各个工具的题数（同一道题用几次都只算一道）；轨迹不在了时返回 None。"""
    path = runs_dir / record["run_id"] / "trajectories.jsonl"
    if not path.exists():
        return None
    counts = Counter()
    for item in read_jsonl(path):
        counts.update(item.get("tool_calls", {}).keys())  # 数的是题，不是调用次数
    return dict(counts)


def plot_system_tool_use(
    model, dataset, by_system: dict[str, dict[str, dict]], systems: list[System], runs_dir: Path
) -> Path | None:
    """同一模型上各系统在一个评测集里的工具用量：用到每个工具的题占多少。

    横轴按系统分组，组里一根柱子一个工具；没用过工具的系统（如纯 LLM）不占位置。
    """
    counts = {}
    for system in systems:
        found = tool_counts(by_system[system.key][dataset], runs_dir)
        if found is None:
            print(
                f"找不到 {by_system[system.key][dataset]['run_id']} 的轨迹，跳过 {dataset} 的工具用量图"
            )
            return None
        if found:
            counts[system.key] = found
    if not counts:
        print(f"各系统在 {dataset} 上都没有调用过工具，跳过工具用量图")
        return None
    known = tool_order()
    tools = [tool for tool in known if any(tool in found for found in counts.values())]
    tools += sorted({tool for found in counts.values() for tool in found} - set(known))

    xs, values, whiskers, subs, groups = [], [], [], [], []
    x = 0.0
    for system in systems:
        if system.key not in counts:
            continue
        n = by_system[system.key][dataset]["n_tasks"]
        slots = []
        for tool in tools:
            if tool not in counts[system.key]:
                continue
            low, high = wilson_interval(counts[system.key][tool], n)
            xs.append(x)
            values.append(100 * counts[system.key][tool] / n)
            whiskers.append((100 * low, 100 * high))
            subs.append(f"{counts[system.key][tool]:,} / {n:,} 题")
            slots.append((x, tool))
            x += 1
        groups.append((system.label, slots))
        x += 0.5  # 组与组之间空出半格

    fig, header, (ax,) = figure_with_header(1, 1, (0.9 * len(xs) + 3.8, 5.6))
    fig.tight_layout()
    step = _nice_step(max(high for _, high in whiskers))
    ceiling = nice_ceiling(max(high for _, high in whiskers), step)
    ticks = [step * k for k in range(math.ceil(ceiling / step) + 1)]
    standard_axes(ax, [""] * len(xs), 0.0, ceiling, ticks, "%")
    ax.set_xlim(-0.65, xs[-1] + 0.35)
    two_level_labels(ax, groups)
    gradient_columns(
        ax,
        values,
        [model.color] * len(xs),
        0.0,
        ceiling,
        fmt=lambda value: f"{value:.2f}%" if value < 1 else f"{value:.1f}%",
        whiskers=whiskers,
        subs=subs,
        xs=xs,
        label_pt=9.5,
    )
    figure_header(header, model.name)
    return _save(fig, f"exp_systems_{model.key}_tool_use_{dataset}.png")


def compare_systems(only: list[str] | None, runs_dir: Path) -> int:
    """同一个模型上比较各个系统：每个至少跑过两个系统的模型各出一套图。"""
    by_model = select_models(latest_runs(load_records()))
    if only:
        by_model = {model: runs for model, runs in by_model.items() if model in only}
    if not by_model:
        raise SystemExit(f"{REPORT_DIR} 下还没有哪个模型在两个以上的系统上跑过完整的评测集")
    config = tomllib.loads((CONFIG_DIR / "models.toml").read_text("utf-8"))["models"]

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for model in styled_models(sorted(by_model), config):
        by_system = by_model[model.key]
        systems = styled_systems(list(by_system))
        datasets = _datasets(
            dict.fromkeys(dataset for runs in by_system.values() for dataset in runs)
        )
        print(f"{model.name}：{'、'.join(system.label for system in systems)}")

        written = [
            plot_system_accuracy(model, dataset, by_system, systems, zoom=zoom)
            for dataset in datasets
            for zoom in (False, True)
        ]
        written += [plot_system_cost(model, dataset, by_system, systems) for dataset in datasets]

        # 差值和工具用量要用到逐题轨迹：运行目录不在了或评测集变过，就只少这两类图
        contrasts = system_contrasts(by_system, systems, runs_dir)
        if contrasts:
            written.append(plot_system_difference(model, contrasts))
        if "fact_check" in by_system[systems[0].key]:
            difference = (
                _difference_note(_endorse_pairs(contrasts), {s.mark: s.label for s in systems})
                if contrasts
                else None
            )
            path = plot_system_errors(model, by_system, systems, difference)
            if path:
                written.append(path)
        for dataset in datasets:
            path = plot_system_tool_use(model, dataset, by_system, systems, runs_dir)
            if path:
                written.append(path)

        print(f"生成了 {len(written)} 张图：")
        print("\n".join(f"  {path.name}" for path in written))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--system", default="baseline", help="画哪个系统的结果（默认 baseline）")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="逐题轨迹所在的目录")
    parser.add_argument(
        "--compare-systems",
        action="store_true",
        help="换个方向比较：同一个模型上，各系统（①②③…）各一根柱子",
    )
    parser.add_argument(
        "--model",
        nargs="*",
        metavar="名字",
        help="配合 --compare-systems：只画这些模型（默认都画）",
    )
    args = parser.parse_args()

    use_report_style()
    if args.compare_systems:
        return compare_systems(args.model, args.runs_dir)

    runs = select_runs(args.system)
    if not runs:
        raise SystemExit(f"{REPORT_DIR} 下还没有系统 {args.system} 的运行记录")
    everywhere = set.intersection(*(set(by_model) for by_model in runs.values()))
    config = tomllib.loads((CONFIG_DIR / "models.toml").read_text("utf-8"))["models"]
    models = styled_models(sorted(everywhere), config)
    partial = sorted(set().union(*(set(by_model) for by_model in runs.values())) - everywhere)
    if partial:
        print(f"这些模型只在部分数据集上有 {args.system} 的运行，没有画进去：{', '.join(partial)}")
    if len(models) < 2:
        raise SystemExit("至少要有两个模型在每个数据集上都有运行记录，才有可比的图")

    note = f"{SYSTEM_NAMES.get(args.system, args.system)} · 各模型取最新的一次运行"
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    written = [
        plot_accuracy(dataset, runs[dataset], models, zoom=zoom)
        for dataset in runs
        for zoom in (False, True)
    ]
    written += [plot_cost(dataset, runs[dataset], models) for dataset in runs]

    # 陈述核对图下方的差值说明要用到逐题答案：运行目录不在了或评测集变过，就只省略这句话
    if "fact_check" in runs:
        difference = None
        loaded = load_per_question(runs["fact_check"], models, "fact_check", args.runs_dir)
        if loaded:
            tasks, answers = loaded
            analysis = analyze(
                tasks,
                [Run(runs["fact_check"][m.key]["run_id"], m.key, answers[m.key]) for m in models],
            )
            difference = _difference_note(analysis["pairs"], {m.key: m.name for m in models})
        path = plot_fact_check_errors(runs["fact_check"], models, difference)
        if path:
            written.append(path)

    written.append(plot_table(runs, models, note))

    print(f"生成了 {len(written)} 张图，在 {FIGURE_DIR}：")
    print("\n".join(f"  {path.name}" for path in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
