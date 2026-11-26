#!/usr/bin/env python3
"""逐题交叉分析：同一评测集上的多次运行，看它们在哪里一致、在哪里不同。

用法:
    uv run python -I scripts/cross_analysis.py <运行ID> <运行ID> [<运行ID> ...]

同一系统换模型时，看哪些题所有模型都答错、哪些错误陈述所有模型都认可；
同一模型换系统时，看加了图谱之后哪些题被改对、哪些被改错。

汇总表写入 reports/experiments/cross_analysis/<数据集>.md（入库）；
逐题明细（题目内容、各次运行的答案与理由）写入 runs/_analysis/<数据集>.json（不入库）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.eval.cross import (
    Run,
    analyze,
    disagreement_cases,
    load_answers,
    report_markdown,
    run_labels,
)
from mediagent_gnn.eval.datasets import EVAL_DIR, file_sha256, load_tasks

REPORT_DIR = PROJECT_ROOT / "reports" / "experiments" / "cross_analysis"


def load_runs(run_ids: list[str], runs_dir: Path) -> tuple[list[dict], list[dict]]:
    """读取各次运行的设定与逐题答案。几次运行用的评测集必须是同一个文件。"""
    settings, answers = [], []
    for run_id in run_ids:
        config_file = runs_dir / run_id / "config.json"
        if not config_file.exists():
            raise SystemExit(f"找不到运行 {run_id}（{config_file} 不存在）")
        settings.append(json.loads(config_file.read_text("utf-8"))["settings"])
        answers.append(load_answers(runs_dir / run_id))
    versions = {(setting["dataset"], setting["dataset_sha256"]) for setting in settings}
    if len(versions) != 1:
        raise SystemExit("几次运行用的评测集不是同一个文件（数据集或哈希不同），不能直接比较")
    return settings, answers


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_ids", nargs="+", metavar="运行ID")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs")
    args = parser.parse_args()

    settings, answers = load_runs(args.run_ids, args.runs_dir)
    dataset = settings[0]["dataset"]
    dataset_file = EVAL_DIR / f"{dataset}.jsonl"
    if not dataset_file.exists():
        raise SystemExit(f"找不到评测集 {dataset_file}，请先运行 scripts/build_eval_sets.py")
    if any(setting["dataset_sha256"] != file_sha256(dataset_file) for setting in settings):
        raise SystemExit("评测集在这些运行之后被重新构建过，题目可能变了，不能直接比较")

    all_tasks = {task.id: task for task in load_tasks(dataset_file)}
    shared = sorted(set.intersection(*(set(answer) for answer in answers)))
    if not shared:
        raise SystemExit("几次运行没有共有的题")
    tasks = {task_id: all_tasks[task_id] for task_id in shared}
    runs = [
        Run(run_id, label, answer)
        for run_id, label, answer in zip(
            args.run_ids, run_labels(settings, args.run_ids), answers, strict=True
        )
    ]
    analysis = analyze(tasks, runs)
    cases = disagreement_cases(analysis, tasks, runs)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_file = REPORT_DIR / f"{dataset}.md"
    report_file.write_text(report_markdown(analysis, dataset, args.run_ids, cases), "utf-8")
    detail_dir = args.runs_dir / "_analysis"
    detail_dir.mkdir(parents=True, exist_ok=True)
    detail_file = detail_dir / f"{dataset}.json"
    detail_file.write_text(json.dumps(cases, ensure_ascii=False, indent=1), "utf-8")

    note = "" if len(shared) == len(all_tasks) else f"（评测集共 {len(all_tasks):,} 道）"
    print(
        f"比较了 {len(runs)} 次运行共有的 {len(shared):,} 道题{note}。"
        f"汇总在 {report_file}，逐题明细在 {detail_file}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
