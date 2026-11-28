"""评测指标。"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable

import numpy as np

from mediagent_gnn.agent.prompts import ANSWER_KEYS
from mediagent_gnn.eval.datasets import SUBSET_LABELS
from mediagent_gnn.task import Task

USAGE_KEYS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_prompt_tokens")


def is_correct(task: Task, answer: dict | None) -> bool:
    """按任务类型判分；没有提交答案一律算错。"""
    if not answer:
        return False
    key = ANSWER_KEYS[task.task_type]
    expected = task.gold["answer_key"] if task.task_type == "mcq" else task.gold["verdict"]
    return answer.get(key) == expected


def wilson_interval(successes: int, n: int, z: float = 1.96) -> list[float] | None:
    """比例的 Wilson 置信区间；n 为 0 时返回 None。"""
    if n == 0:
        return None
    p = successes / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _groups(tasks: list[Task]) -> list[tuple[str, Callable[[Task], bool]]]:
    """按题型、病例题、子集或陈述来源等分组，用来看指标在各部分上的表现。"""
    if tasks[0].task_type == "mcq":
        rules = [
            (f"题型：{name}", lambda task, name=name: task.meta.get("question_type") == name)
            for name in sorted({task.meta.get("question_type") for task in tasks})
        ]
        rules += [
            ("病例题", lambda task: bool(task.meta.get("case_question"))),
            ("非病例题", lambda task: not task.meta.get("case_question")),
        ]
        rules += [
            (
                f"子集：{SUBSET_LABELS[subset]}",
                lambda task, subset=subset: subset in task.meta.get("subsets", []),
            )
            for subset in SUBSET_LABELS
        ]
        return rules
    return [
        ("临床类", lambda task: bool(task.meta.get("clinical"))),
        ("基础类", lambda task: not task.meta.get("clinical")),
        ("涉及图谱实体", lambda task: bool(task.meta.get("kg_related"))),
        ("不涉及图谱实体", lambda task: not task.meta.get("kg_related")),
        ("来自选正确的题目", lambda task: task.meta.get("source", "").startswith("pos")),
        ("来自选错误的题目", lambda task: task.meta.get("source", "").startswith("neg")),
        ("标准答案：正确", lambda task: task.gold["verdict"] == "正确"),
        ("标准答案：错误", lambda task: task.gold["verdict"] == "错误"),
    ]


def summarize(tasks: list[Task], trajectories: list[dict]) -> dict:
    """由一批轨迹算出全部指标。缺轨迹的题按"未提交答案"计。"""
    records = {record["task_id"]: record for record in trajectories}

    def answer_of(task: Task) -> dict | None:
        record = records.get(task.id)
        return record["answer"] if record else None

    def block(selected: list[Task]) -> dict:
        correct = sum(is_correct(task, answer_of(task)) for task in selected)
        unsubmitted = sum(answer_of(task) is None for task in selected)
        return {
            "n": len(selected),
            "correct": correct,
            "accuracy": ratio(correct, len(selected)),
            "accuracy_ci95": wilson_interval(correct, len(selected)),
            "unsubmitted": unsubmitted,
        }

    def fact_rates(selected: list[Task]) -> dict:
        """陈述核对的两个指标：错误陈述被判成正确的比例、正确陈述被判成错误的比例。"""
        false = [task for task in selected if task.gold["verdict"] == "错误"]
        true = [task for task in selected if task.gold["verdict"] == "正确"]
        endorsed = sum(1 for task in false if (a := answer_of(task)) and a["verdict"] == "正确")
        alarmed = sum(1 for task in true if (a := answer_of(task)) and a["verdict"] == "错误")
        return {
            "n_false": len(false),
            "endorse_false": endorsed,
            "endorse_false_rate": ratio(endorsed, len(false)),
            "n_true": len(true),
            "false_alarm": alarmed,
            "false_alarm_rate": ratio(alarmed, len(true)),
        }

    metrics: dict = block(tasks)
    metrics["unsubmitted_rate"] = ratio(metrics["unsubmitted"], metrics["n"])
    metrics["errored"] = sum(1 for record in records.values() if record.get("error"))
    metrics["by_group"] = {
        label: block([task for task in tasks if predicate(task)])
        for label, predicate in _groups(tasks)
    }
    is_fact_check = tasks[0].task_type == "fact_check"
    if is_fact_check:
        metrics["fact_check"] = fact_rates(tasks)
    metrics["tool_use"] = _tool_use(tasks, records, block, fact_rates if is_fact_check else None)
    metrics.update(_costs(trajectories))
    return metrics


def _tool_use(tasks: list[Task], records: dict, block, fact_rates) -> dict:
    """图谱工具用得怎么样：多少题用了，用了和没用的两组各自答得怎么样。"""
    used = [task for task in tasks if records.get(task.id, {}).get("tool_calls")]
    unused = [task for task in tasks if not records.get(task.id, {}).get("tool_calls")]
    calls = [sum(records[task.id]["tool_calls"].values()) for task in used]
    chars = [records[task.id].get("tool_chars", 0) for task in used]

    def group(selected: list[Task]) -> dict:
        item = block(selected)
        if fact_rates is not None:
            item["fact_check"] = fact_rates(selected)
        return item

    return {
        "tasks_with_tools": len(used),
        "rate": ratio(len(used), len(tasks)),
        "with_tools": group(used),
        "without_tools": group(unused),
        "calls_per_task": round(sum(calls) / len(calls), 3) if calls else None,
        "tool_chars_per_task": round(sum(chars) / len(chars)) if chars else None,
        "withheld": sum(record.get("tool_results_withheld", 0) for record in records.values()),
    }


def _costs(trajectories: list[dict]) -> dict:
    """token 用量、耗时和工具调用次数的合计。"""
    steps = [step for record in trajectories for step in record["steps"]]
    usage = {key: sum(step["usage"].get(key, 0) for step in steps) for key in USAGE_KEYS}
    latencies = [record["latency_s"] for record in trajectories]
    tool_calls = Counter(
        call["name"]
        for step in steps
        for call in step["tool_calls"]
        if call["name"] != "submit_answer"
    )
    return {
        "llm_calls": len(steps),
        "truncated_calls": sum(step.get("finish_reason") == "length" for step in steps),
        "usage": usage,
        "latency_s": {
            "sum": round(sum(latencies), 2),
            "mean_per_task": round(sum(latencies) / len(latencies), 4) if latencies else None,
        },
        "tool_calls": dict(sorted(tool_calls.items())),
    }


def paired_bootstrap(
    first: list[bool], second: list[bool], *, n_resamples: int = 10000, seed: int = 0
) -> dict:
    """同一批题上两次运行的准确率之差（second 减 first）及其 95% 置信区间，配对自助法。"""
    if len(first) != len(second) or not first:
        raise ValueError("两次运行的题数必须相同且不为空")
    a, b = np.array(first, dtype=float), np.array(second, dtype=float)
    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples)
    done = 0
    while done < n_resamples:  # 分块抽样，避免一次生成过大的下标矩阵
        size = min(1000, n_resamples - done)
        index = rng.integers(0, len(a), size=(size, len(a)))
        differences[done : done + size] = b[index].mean(axis=1) - a[index].mean(axis=1)
        done += size
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "difference": round(float(b.mean() - a.mean()), 4),
        "ci95": [round(float(low), 4), round(float(high), 4)],
        "n": len(a),
        "n_resamples": n_resamples,
        "seed": seed,
    }
