#!/usr/bin/env python3
"""看一次运行里 Agent 是怎么用工具的：调用率、步数、工具报错、语义匹配，并打印若干条轨迹。

用法:
    uv run python -I scripts/run_diagnostics.py <运行ID> [--samples 6] [--only 全部|答对|答错]

读取 runs/<运行ID>/ 下的轨迹（不入库）。只读，不改任何东西。
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.eval.datasets import EVAL_DIR, load_tasks
from mediagent_gnn.eval.metrics import is_correct
from mediagent_gnn.eval.runner import read_jsonl
from mediagent_gnn.report import frac

ONLY = {"全部": None, "答对": True, "答错": False}


def task_label(task) -> str:
    if task.task_type == "mcq":
        return task.meta.get("question_type", "?")
    return "陈述核对"


def usage_report(tasks: dict, trajectories: list[dict]) -> None:
    used = [r for r in trajectories if r.get("tool_calls")]
    unused = [r for r in trajectories if not r.get("tool_calls")]
    print(
        f"共 {len(trajectories)} 条轨迹；用了图谱工具的 {len(used)} 条（{frac(len(used) / len(trajectories))}）"
    )
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in trajectories:
        label = task_label(tasks[record["task_id"]])
        by_type[label][0] += 1
        by_type[label][1] += bool(record.get("tool_calls"))
    print(
        "  按题型：", {label: f"{hit}/{total}" for label, (total, hit) in sorted(by_type.items())}
    )

    def accuracy(records: list[dict]) -> str:
        correct = sum(is_correct(tasks[r["task_id"]], r.get("answer")) for r in records)
        return f"{correct}/{len(records)}" + (
            f"（{frac(correct / len(records))}）" if records else ""
        )

    print(f"  用了工具的答对：{accuracy(used)}；没用工具的答对：{accuracy(unused)}")
    steps = [r["llm_calls"] for r in trajectories]
    calls = [sum(r["tool_calls"].values()) for r in used]
    print(
        f"  每题步数：中位数 {statistics.median(steps)}，最大 {max(steps)}；步数分布 {dict(sorted(Counter(steps).items()))}"
    )
    if used:
        chars = [r.get("tool_chars", 0) for r in used]
        print(
            f"  用了工具的题：平均调用 {statistics.mean(calls):.2f} 次，"
            f"每题收到的工具返回中位数 {statistics.median(chars):.0f} 字符、最大 {max(chars):,} 字符"
        )
    names = Counter()
    for record in used:
        names.update(record["tool_calls"])
    print("  各工具调用次数：", dict(sorted(names.items())))

    errors: Counter = Counter()
    semantic = not_found = withheld = rejected = 0
    for record in trajectories:
        rejected += len(record.get("rejections", []))
        for step in record["steps"]:
            for item in step["tool_results"]:
                result = item.get("result")
                withheld += bool(item.get("withheld"))
                if isinstance(result, dict):
                    text = json.dumps(result, ensure_ascii=False)
                    errors[item["name"]] += "error" in result
                    semantic += text.count('"matched_by": "语义相近"')
                    not_found += "图谱里没有找到" in text
    print(
        f"  工具报错 {sum(errors.values())} 次 {dict(errors) or ''}；没查到 {not_found} 次；"
        f"语义匹配 {semantic} 次；因上限没发出 {withheld} 次；答案被驳回 {rejected} 次；"
        f"轨迹异常 {sum(1 for r in trajectories if r.get('error'))} 条；"
        f"没提交答案 {sum(1 for r in trajectories if r.get('unsubmitted'))} 条"
    )


def show(tasks: dict, record: dict, width: int = 220) -> None:
    task = tasks[record["task_id"]]
    correct = is_correct(task, record.get("answer"))
    print("\n" + "=" * 100)
    if task.task_type == "mcq":
        print(
            f"[{task.id}] 题型 {task_label(task)} | {'答对' if correct else '答错'} | 步数 {record['llm_calls']}"
        )
        print("题干：", task.input["question"][:width])
        for letter, text in sorted(task.input["options"].items()):
            print(f"   {letter}. {text[:80]}")
        print("标准答案：", task.gold["answer_key"], task.gold["answer_text"][:60])
    else:
        print(f"[{task.id}] | {'答对' if correct else '答错'} | 步数 {record['llm_calls']}")
        print("说法：", (task.input.get("topic") or "") + "：" + task.input["statement"])
        print("标准答案：", task.gold["verdict"])
    for number, step in enumerate(record["steps"], 1):
        print(
            f"  第 {number} 步（输出 {step['usage'].get('completion_tokens')} token{forced if (forced := '，强制' if step.get('forced') else '') else ''}）"
        )
        for item in step["tool_results"]:
            arguments = json.dumps(item["arguments"], ensure_ascii=False)
            result = item.get("result")
            summary = (
                "（没有发给模型：超过上限）"
                if item.get("withheld")
                else "（跳过）"
                if item.get("skipped")
                else json.dumps(result, ensure_ascii=False)
                if result is not None
                else ""
            )
            print(f"    {item['name']} {arguments[:width]}")
            if summary:
                print(f"      -> {summary[:width]}{'…' if len(summary) > width else ''}")
    answer = record.get("answer") or {}
    print("  最终答案：", {k: v for k, v in answer.items() if k != "reasoning"})
    print("  推理：", answer.get("reasoning", "")[: 2 * width])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_id")
    parser.add_argument("--samples", type=int, default=6, help="打印几条轨迹")
    parser.add_argument("--only", choices=ONLY, default="全部", help="只看答对的、答错的，还是都看")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs")
    args = parser.parse_args()

    run_dir = args.runs_dir / args.run_id
    settings = json.loads((run_dir / "config.json").read_text("utf-8"))["settings"]
    tasks = {task.id: task for task in load_tasks(EVAL_DIR / f"{settings['dataset']}.jsonl")}
    trajectories = read_jsonl(run_dir / "trajectories.jsonl")
    print(
        f"运行 {args.run_id}：模型 {settings['model']}，系统 {settings['system']}，数据集 {settings['dataset']}"
    )
    usage_report(tasks, trajectories)
    wanted = ONLY[args.only]
    picked = [
        record
        for record in trajectories
        if record.get("tool_calls")
        and (wanted is None or is_correct(tasks[record["task_id"]], record.get("answer")) is wanted)
    ]
    if not args.samples or not picked:
        print(f"\n（用了工具的轨迹共 {len(picked)} 条，没有打印）")
        return 0
    step_size = max(1, len(picked) // args.samples)
    for record in picked[::step_size][: args.samples]:
        show(tasks, record)
    print(
        f"\n（从用了工具的 {len(picked)} 条里等间隔打印了 {min(args.samples, len(picked[::step_size]))} 条）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
