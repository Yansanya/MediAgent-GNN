#!/usr/bin/env python3
"""问答层面的消融：GNN 的层数、聚合方式各不相同的配置分别接入 Agent（系统③），跑两个评测集，
看问答准确率和认可错误率。用法:
    uv run python -I scripts/gnn_qa_ablation.py                        # 两个评测集都跑，再写汇总表
    uv run python -I scripts/gnn_qa_ablation.py --only gat-l2 gcn-l3    # 只跑这些配置
    uv run python -I scripts/gnn_qa_ablation.py --report-only          # 不运行评测，只用已有的结果写表

需要本地模型服务已经启动（scripts/serve_local_model.sh）。做的是 configs/gnn.toml 里层数 × 聚合方式的
20 个配置（名字形如 gcn-l2、sage-mean-l3、gat-l4）。每个配置调用 scripts/run_eval.py，指标放在
reports/experiments/gnn_qa_ablation/<配置名>/<数据集>/ 下，不混进 reports/experiments/summary.md；
轨迹和响应缓存仍然在 runs/ 下，和其它运行共用缓存：没调用 gnn_rank 的题在各配置下的对话完全相同，
不会重复请求。汇总表写入 reports/experiments/gnn_qa_ablation.md。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT, ConfigError
from mediagent_gnn.eval.datasets import EVAL_DIR, load_tasks
from mediagent_gnn.eval.metrics import is_correct, paired_bootstrap
from mediagent_gnn.eval.runner import read_jsonl
from mediagent_gnn.gnn.config import load_ablation
from mediagent_gnn.gnn.rank import EMBEDDINGS_FILE, GNN_DIR
from mediagent_gnn.report import frac, md_table

DATASETS = ("medqa_mcq", "fact_check")
STRUCTURAL = re.compile(r"^(gcn|gat|sage-(mean|sum|max))-l[1-4]$")  # 层数 × 聚合方式的 20 个配置
REPORT_DIR = PROJECT_ROOT / "reports" / "experiments" / "gnn_qa_ablation"
REPORT_FILE = REPORT_DIR.with_suffix(".md")
MAIN_REPORT_DIR = PROJECT_ROOT / "reports" / "experiments"
RUNS_DIR = PROJECT_ROOT / "runs"


def latest_record(directory: Path, model: str, system: str, dataset: str) -> dict | None:
    """reports/experiments/ 下这个模型、这个系统在该数据集上最新的一次运行
    （运行ID 带时间戳，按路径排序就是按时间）。"""
    wanted = []
    for path in sorted(directory.glob("*/metrics.json")):
        record = json.loads(path.read_text("utf-8"))
        settings = record["settings"]
        if (settings["model"], settings["system"], settings["dataset"]) == (model, system, dataset):
            wanted.append(record)
    return wanted[-1] if wanted else None


def trajectories_of(record: dict) -> dict:
    """一次运行里每道题的轨迹。"""
    path = RUNS_DIR / record["run_id"] / "trajectories.jsonl"
    return {item["task_id"]: item for item in read_jsonl(path)}


def finished(directory: Path, n_tasks: int) -> dict | None:
    """这个目录下跑完整套题的最新一次运行；没有就返回 None。"""
    records = [
        json.loads(path.read_text("utf-8"))
        for path in sorted(directory.glob("*/metrics.json"))
        if json.loads(path.read_text("utf-8"))["n_tasks"] == n_tasks
    ]
    return records[-1] if records else None


def run_one(model: str, name: str, dataset: str) -> None:
    command = [
        sys.executable,
        "-I",
        str(PROJECT_ROOT / "scripts" / "run_eval.py"),
        "--model",
        model,
        "--system",
        "kg_gnn",
        "--gnn-model",
        name,
        "--dataset",
        dataset,
        "--report-dir",
        str(REPORT_DIR / name / dataset),
    ]
    print("运行：", " ".join(command[3:]), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def difference(tasks: list, first: dict, second: dict, outcome) -> str:
    """两次运行在同一批题上某个 0/1 结果之差（第二次减第一次）和 95% 置信区间，单位是百分点。"""
    shared = [task for task in tasks if task.id in first and task.id in second]
    if not shared:
        return "—"
    result = paired_bootstrap(
        [outcome(task, first[task.id]) for task in shared],
        [outcome(task, second[task.id]) for task in shared],
    )
    low, high = result["ci95"]
    return f"{result['difference'] * 100:+.1f}（{low * 100:+.1f} ~ {high * 100:+.1f}）"


def correct(task, record) -> bool:
    return is_correct(task, record.get("answer"))


def endorsed(task, record) -> bool:
    answer = record.get("answer")
    return bool(answer) and answer["verdict"] == "正确"


def used(tool: str, records: dict) -> int:
    return sum(1 for record in records.values() if record.get("tool_calls", {}).get(tool))


def tokens_per_task(metrics: dict) -> str:
    usage, n = metrics["usage"], metrics["n"]
    total = sum(usage.get(key, 0) for key in ("prompt_tokens", "completion_tokens"))
    return f"{round(total / n):,}" if n else "—"


HEADERS = [
    "配置",
    "选择题准确率",
    "与系统②之差",
    "认可错误率",
    "与系统②之差",
    "误报率",
    "其中诊断题的准确率",
    "用了 gnn_rank 的题（选择题 / 陈述核对）",
    "用了 kg_screen 的题（选择题 / 陈述核对）",
    "每题 token（选择题 / 陈述核对）",
]


def row(name: str, tasks: dict, reference: dict, metrics: dict, records: dict) -> list:
    """一个配置（或部署的模型）在两个评测集上的指标，以及和系统②相比的差值。
    reference、records、metrics 都是 {数据集: 轨迹或指标}，reference 里可以为 None。"""
    mcq, fact = list(tasks["medqa_mcq"].values()), list(tasks["fact_check"].values())
    false = [task for task in fact if task.gold["verdict"] == "错误"]
    has_reference = all(reference.get(dataset) for dataset in DATASETS)
    rates = metrics["fact_check"]["fact_check"]
    diagnosis = metrics["medqa_mcq"]["by_group"]["题型：诊断"]
    return [
        name,
        frac(metrics["medqa_mcq"]["accuracy"]),
        difference(mcq, reference["medqa_mcq"], records["medqa_mcq"], correct) if has_reference else "—",
        frac(rates["endorse_false_rate"]),
        difference(false, reference["fact_check"], records["fact_check"], endorsed) if has_reference else "—",
        frac(rates["false_alarm_rate"]),
        frac(diagnosis["accuracy"]),
        *[
            f"{used(tool, records['medqa_mcq']):,} / {used(tool, records['fact_check']):,}"
            for tool in ("gnn_rank", "kg_screen")
        ],
        f"{tokens_per_task(metrics['medqa_mcq'])} / {tokens_per_task(metrics['fact_check'])}",
    ]


def build_table(model: str, entries: list) -> list[str]:
    tasks = {
        dataset: {task.id: task for task in load_tasks(EVAL_DIR / f"{dataset}.jsonl")}
        for dataset in DATASETS
    }
    reference = {}
    for dataset in DATASETS:
        record = latest_record(MAIN_REPORT_DIR, model, "kg", dataset)
        if record is None:
            raise SystemExit(f"reports/experiments/ 下找不到模型 {model} 的系统②运行，没法算差值")
        reference[dataset] = trajectories_of(record)
    rows = []
    deployed = {dataset: latest_record(MAIN_REPORT_DIR, model, "kg_gnn", dataset) for dataset in DATASETS}
    if all(deployed.values()):
        rows.append(
            row(
                "部署的模型（" + deployed["fact_check"]["settings"]["gnn_model"].split(":")[0] + "）",
                tasks,
                reference,
                {d: deployed[d]["metrics"] for d in DATASETS},
                {d: trajectories_of(deployed[d]) for d in DATASETS},
            )
        )
    for entry in entries:
        found = {
            dataset: finished(REPORT_DIR / entry.name / dataset, len(tasks[dataset])) for dataset in DATASETS
        }
        if all(found.values()):
            rows.append(
                row(
                    entry.name,
                    tasks,
                    reference,
                    {d: found[d]["metrics"] for d in DATASETS},
                    {d: trajectories_of(found[d]) for d in DATASETS},
                )
            )
    if not rows:
        raise SystemExit("还没有任何配置跑完两个评测集")
    return [
        "# GNN 的问答层面消融",
        "",
        (
            f"由 `scripts/gnn_qa_ablation.py` 生成。模型 `{model}`，系统③（Agent + 图谱检索 + GNN），"
            "各行的配置只是 GNN 的层数或聚合方式不同，提示词和其它工具完全相同。"
            "差值是和同一模型上的系统②相比（系统③减系统②），括号里是配对自助法的 95% 置信区间，"
            "单位是百分点。"
        ),
        "",
        md_table(HEADERS, rows),
        "",
        (
            "配置的含义见 `configs/gnn.toml`："
            + "；".join(f"{entry.name} 是{entry.config.label()}" for entry in entries)
            + "。"
        ),
        "",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="local-qwen3-5-9b", help="configs/models.toml 里的模型名")
    parser.add_argument("--only", nargs="*", metavar="名字", help="只跑这些配置")
    parser.add_argument("--report-only", action="store_true", help="不运行评测，只用已有的结果写表")
    args = parser.parse_args()

    try:
        entries = [entry for entry in load_ablation(only=args.only) if STRUCTURAL.match(entry.name)]
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    counts = {dataset: len(load_tasks(EVAL_DIR / f"{dataset}.jsonl")) for dataset in DATASETS}
    if not args.report_only:
        for entry in entries:
            if not (GNN_DIR / entry.name / EMBEDDINGS_FILE).exists():
                print(f"{entry.name}：还没有训练，先运行 scripts/gnn_ablation.py")
                continue
            for dataset in DATASETS:
                if not finished(REPORT_DIR / entry.name / dataset, counts[dataset]):
                    run_one(args.model, entry.name, dataset)
    lines = build_table(args.model, entries)
    REPORT_FILE.write_text("\n".join(lines) + "\n", "utf-8")
    print(f"写入 {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
