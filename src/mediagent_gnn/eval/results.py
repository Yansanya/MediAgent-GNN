"""各次运行的指标记录（reports/experiments/<运行ID>/metrics.json）的读取与选取。"""

from __future__ import annotations

import json

from mediagent_gnn.config import PROJECT_ROOT

REPORT_DIR = PROJECT_ROOT / "reports" / "experiments"

# 每个数据集在对比表里单列出来的分组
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
