#!/usr/bin/env python3
"""补充实验：让 Agent 在诊断题上确实用 gnn_rank，看 GNN 的层数、聚合方式对答题准确率有没有影响。

用法:
    uv run python -I scripts/gnn_forced_ablation.py                       # 跑全部层数 × 聚合方式的配置
    uv run python -I scripts/gnn_forced_ablation.py --only gat-l2 gcn-l3
    uv run python -I scripts/gnn_forced_ablation.py --report-only         # 不运行评测，只用已有的结果写表

系统③的提示词下模型几乎不主动调用 gnn_rank，所以问答层面的消融看不出配置之间的差别。这里在系统提示词
末尾加一段话，要求诊断题先调用 gnn_rank 再作答（这段话会记进运行设定），在抽出的 N 道 MedQA 诊断题上
把每个配置各跑一遍。两个对照用同样的题：默认提示词的系统③（reports/experiments/ 下那次全量运行在这
部分题上的结果）；以及系统②加上"先调用 kg_screen"的要求，用来区分"查了图谱"和"GNN 推断的候选"。
指标放在 reports/experiments/gnn_forced/<标签>/ 下，汇总表写入 reports/experiments/gnn_forced.md。
需要本地模型服务已经启动。
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT, ConfigError
from mediagent_gnn.eval.datasets import EVAL_DIR, load_tasks, sample_tasks
from mediagent_gnn.eval.metrics import is_correct, paired_bootstrap
from mediagent_gnn.eval.runner import read_jsonl
from mediagent_gnn.gnn.config import load_ablation
from mediagent_gnn.report import frac, md_table

STRUCTURAL = re.compile(r"^(gcn|gat|sage-(mean|sum|max))-l[1-4]$")  # 层数 × 聚合方式的 20 个配置
REPORT_DIR = PROJECT_ROOT / "reports" / "experiments" / "gnn_forced"
REPORT_FILE = PROJECT_ROOT / "reports" / "experiments" / "gnn_forced.md"
MAIN_REPORT_DIR = PROJECT_ROOT / "reports" / "experiments"
RUNS_DIR = PROJECT_ROOT / "runs"
MUST_CALL = (
    "题目描述病人的症状、要求判断是什么诊断时，作答前必须先调用一次 {tool}："
    "把题干里病人的症状用题干里的说法列成数组传给它，再结合它的返回和你的医学知识作答。"
)
CONTROL = "默认提示词的系统③（对照）"
SCREEN = "系统②，要求先调用 kg_screen（对照）"


def records(directory: Path) -> list[dict]:
    """一个目录下各次运行的指标记录，按时间排序。"""
    return [json.loads(path.read_text("utf-8")) for path in sorted(directory.glob("*/metrics.json"))]


def with_trajectories(record: dict) -> dict:
    return {**record, "_answers": {item["task_id"]: item for item in read_jsonl(RUNS_DIR / record["run_id"] / "trajectories.jsonl")}}


def completed(label: str, ids: set[str]) -> dict | None:
    """这个标签下跑的是这批题的最新一次运行；没有就返回 None。"""
    found = [record for record in records(REPORT_DIR / label) if set(record["settings"]["task_ids"]) == ids]
    return with_trajectories(found[-1]) if found else None


def main_run(model: str, system: str) -> dict | None:
    """reports/experiments/ 下这个模型、这个系统在选择题上最新的一次运行。"""
    found = [
        record
        for record in records(MAIN_REPORT_DIR)
        if record["settings"]["model"] == model
        and record["settings"]["system"] == system
        and record["settings"]["dataset"] == "medqa_mcq"
    ]
    return with_trajectories(found[-1]) if found else None


def run(job: tuple, model: str, n: int, seed: int) -> None:
    """job 是 (标签, 系统, 必须调用的工具, GNN 模型名或 None)。"""
    label, system, tool, gnn_model = job
    command = [
        sys.executable, "-I", str(PROJECT_ROOT / "scripts" / "run_eval.py"),
        "--model", model, "--system", system, "--dataset", "medqa_mcq",
        "--only-type", "诊断", "--limit", str(n), "--sample-seed", str(seed),
        "--prompt-extra", MUST_CALL.format(tool=tool),
        "--report-dir", str(REPORT_DIR / label),
    ]
    if gnn_model:
        command += ["--gnn-model", gnn_model]
    log = REPORT_DIR / f"{label}.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(command, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)


def row(label: str, tasks: list, found: dict, control: dict | None, tool: str) -> list:
    def answers(records: dict) -> list:
        return [is_correct(task, records[task.id].get("answer")) for task in tasks if task.id in records]

    trajectory = found["_answers"]
    used = [task for task in tasks if trajectory.get(task.id, {}).get("tool_calls", {}).get(tool)]
    # 准确率按这批题算：对照行取自全量运行，它的总体准确率不是这批题的
    graded = [is_correct(task, trajectory[task.id].get("answer")) for task in tasks if task.id in trajectory]
    cells = [label, f"{len(used)}/{len(tasks)}", frac(sum(graded) / len(graded))]
    if control is None:
        cells.append("—")
    else:
        result = paired_bootstrap(answers(control), answers(trajectory))
        low, high = result["ci95"]
        cells.append(f"{result['difference'] * 100:+.1f}（{low * 100:+.1f} ~ {high * 100:+.1f}）")
    hits = [is_correct(task, trajectory[task.id].get("answer")) for task in used]
    cells.append(frac(sum(hits) / len(hits)) if hits else "—")
    steps = [trajectory[task.id]["llm_calls"] for task in used]
    cells.append(f"{statistics.fmean(steps):.1f}" if steps else "—")
    return cells


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="local-qwen3-5-9b", help="configs/models.toml 里的模型名")
    parser.add_argument("--limit", type=int, default=200, help="抽多少道诊断题")
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--only", nargs="*", metavar="名字", help="只跑这些配置")
    parser.add_argument("--jobs", type=int, default=2, help="同时跑几个")
    parser.add_argument("--report-only", action="store_true", help="不运行评测，只用已有的结果写表")
    args = parser.parse_args()

    try:
        entries = [entry for entry in load_ablation(only=args.only) if STRUCTURAL.match(entry.name)]
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    diagnosis = [task for task in load_tasks(EVAL_DIR / "medqa_mcq.jsonl") if task.meta.get("question_type") == "诊断"]
    tasks = sample_tasks(diagnosis, args.limit, args.sample_seed)
    ids = {task.id for task in tasks}

    control = main_run(args.model, "kg_gnn")
    if control is None:
        raise SystemExit("reports/experiments/ 下找不到系统③在选择题上的运行，先跑全量的系统③")
    deployed = control["settings"].get("gnn_model", "").split(":")[0]
    jobs = [(SCREEN, "kg", "kg_screen", None), (f"部署的模型（{deployed}）", "kg_gnn", "gnn_rank", deployed)]
    jobs += [(entry.name, "kg_gnn", "gnn_rank", entry.name) for entry in entries]
    pending = [job for job in jobs if completed(job[0], ids) is None]
    if args.report_only:
        if pending:
            print(f"还没跑的：{'、'.join(job[0] for job in pending)}")
    elif pending:
        print(f"要跑 {len(pending)} 个，同时跑 {args.jobs} 个", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda job: run(job, args.model, args.limit, args.sample_seed), pending))

    rows = [row(CONTROL, tasks, control, None, "gnn_rank")]
    for job in jobs:
        found = completed(job[0], ids)
        if found:
            rows.append(row(job[0], tasks, found, control["_answers"], job[2]))
    lines = [
        "# 强制先调用 gnn_rank 时的答题准确率",
        "",
        (
            f"由 `scripts/gnn_forced_ablation.py` 生成。模型 `{args.model}`，从 MedQA 的 {len(diagnosis)} 道诊断题里"
            f"固定种子抽 {len(tasks)} 道。第一行是默认提示词的系统③在全量运行里在这部分题上的结果；"
            "其余各行都在系统提示词末尾加了一段话，要求作答前先调用指定的工具。"
            "差值是和第一行相比（配对自助法的 95% 置信区间，单位是百分点）。"
        ),
        "",
        md_table(
            ["配置", "调用了工具的题", "准确率", "与对照之差", "调用了工具的题里的准确率", "这些题的平均步数"],
            rows,
        ),
        "",
        (
            "配置的含义见 `configs/gnn.toml`："
            + "；".join(f"{entry.name} 是{entry.config.label()}" for entry in entries)
            + "。"
        ),
        "",
    ]
    REPORT_FILE.write_text("\n".join(lines) + "\n", "utf-8")
    print(f"写入 {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
