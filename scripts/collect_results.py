#!/usr/bin/env python3
"""汇总各次运行的指标，生成跨模型、跨系统的对比表。

用法:
    uv run python -I scripts/collect_results.py

读取 reports/experiments/<运行ID>/metrics.json；同一"模型 × 系统 × 数据集"有多次运行时
取最新的一次。结果写入 reports/experiments/summary.md。
"""

from __future__ import annotations

import json

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.report import frac, md_table

REPORT_DIR = PROJECT_ROOT / "reports" / "experiments"

# 每个数据集在表里单列出来的分组
GROUPS = {
    "medqa_mcq": [
        "题型：诊断",
        "题型：治疗",
        "题型：检查",
        "题型：其他",
        "病例题",
        "子集：四个选项都是图谱疾病",
        "子集：答案是图谱疾病",
        "子集：答案是图谱药品（去剂型后）",
    ],
    "fact_check": ["临床类", "基础类", "涉及图谱实体", "不涉及图谱实体"],
}
DATASET_NAMES = {"medqa_mcq": "选择题 medqa_mcq", "fact_check": "陈述核对 fact_check"}


def latest_runs(records: list[dict]) -> dict[tuple[str, str, str], dict]:
    """按"模型 × 系统 × 数据集"保留最新的一次运行（records 按时间顺序给出）。"""
    latest: dict[tuple[str, str, str], dict] = {}
    for record in records:
        settings = record["settings"]
        latest[(settings["model"], settings["system"], settings["dataset"])] = record
    return latest


def load_records() -> list[dict]:
    """按运行ID（以时间戳开头）排序读取各次运行的指标。"""
    paths = sorted(REPORT_DIR.glob("*/metrics.json"))
    return [json.loads(path.read_text("utf-8")) for path in paths]


def _group_cell(metrics: dict, label: str) -> str:
    group = metrics["by_group"].get(label)
    if not group or group["accuracy"] is None:
        return "—"
    return f"{frac(group['accuracy'])}（{group['n']}）"


def _accuracy_cell(metrics: dict) -> str:
    interval = metrics["accuracy_ci95"]
    if metrics["accuracy"] is None:
        return "—"
    if not interval:
        return frac(metrics["accuracy"])
    return f"{frac(metrics['accuracy'])}（{frac(interval[0])}–{frac(interval[1])}）"


def dataset_table(dataset: str, records: list[dict]) -> list[str]:
    headers = ["模型", "系统", "题数", "准确率（95% 置信区间）", *GROUPS[dataset]]
    if dataset == "fact_check":
        headers += ["认可错误率", "误报率"]
    headers += ["用量（万 token）", "耗时（分钟）", "未提交"]
    rows = []
    for record in sorted(records, key=lambda r: (r["settings"]["model"], r["settings"]["system"])):
        metrics = record["metrics"]
        usage = metrics["usage"]
        row = [
            record["settings"]["model"],
            record["settings"]["system"],
            f"{metrics['n']:,}",
            _accuracy_cell(metrics),
            *[_group_cell(metrics, label) for label in GROUPS[dataset]],
        ]
        if dataset == "fact_check":
            check = metrics.get("fact_check", {})
            row += [
                frac(check["endorse_false_rate"])
                if check.get("endorse_false_rate") is not None
                else "—",
                frac(check["false_alarm_rate"])
                if check.get("false_alarm_rate") is not None
                else "—",
            ]
        tokens = (usage["prompt_tokens"] + usage["completion_tokens"]) / 10_000
        row += [f"{tokens:.0f}", f"{metrics['wall_time_s'] / 60:.1f}", metrics["unsubmitted"]]
        rows.append(row)
    return [f"## {DATASET_NAMES.get(dataset, dataset)}", "", md_table(headers, rows), ""]


def build_summary(records: list[dict]) -> str:
    """由全部运行记录生成汇总文档。没有运行记录的数据集不出现在表里。"""
    latest = latest_runs(records)
    intro = (
        "由 `scripts/collect_results.py` 从各次运行的指标文件生成；同一模型、系统、数据集"
        "有多次运行时取最新的一次。括号里是题数；准确率后面是 95% 置信区间。"
    )
    lines = ["# 实验结果汇总", "", intro, ""]
    for dataset in GROUPS:
        selected = [r for (_, _, name), r in sorted(latest.items()) if name == dataset]
        if selected:
            lines += dataset_table(dataset, selected)
    return "\n".join(lines)


def main() -> int:
    records = load_records()
    if not records:
        raise SystemExit(f"{REPORT_DIR} 下还没有任何运行记录")
    path = REPORT_DIR / "summary.md"
    path.write_text(build_summary(records), "utf-8")
    print(f"已汇总 {len(latest_runs(records))} 组运行，写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
