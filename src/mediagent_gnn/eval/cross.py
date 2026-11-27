"""逐题交叉分析：同一评测集上的多次运行，看它们在哪里一致、在哪里不同。

用于两种比较：同一系统换模型（哪些题所有模型都答错、哪些错误陈述所有模型都认可），
以及同一模型换系统（加了图谱之后哪些题被改对、哪些被改错）。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from mediagent_gnn.agent.prompts import ANSWER_KEYS
from mediagent_gnn.eval.metrics import is_correct, paired_bootstrap, ratio
from mediagent_gnn.eval.runner import read_jsonl
from mediagent_gnn.report import md_table
from mediagent_gnn.task import Task

DATASET_NAMES = {"medqa_mcq": "选择题 medqa_mcq", "fact_check": "陈述核对 fact_check"}
# 陈述核对集里陈述的来源
SOURCE_LABELS = {
    "neg_keyed": "选错误的题里被选中的选项",
    "pos_keyed": "选正确的题里被选中的选项",
    "neg_other": "选错误的题里的其余选项",
}


@dataclass
class Run:
    """一次运行里交叉分析用得到的部分。"""

    run_id: str
    label: str
    answers: dict[str, dict | None]  # 题目ID → 提交的答案；没有提交的是 None


def load_answers(run_dir: Path) -> dict[str, dict | None]:
    """读取一次运行里每道题提交的答案。"""
    return {item["task_id"]: item["answer"] for item in read_jsonl(run_dir / "trajectories.jsonl")}


def run_labels(settings: list[dict], run_ids: list[str]) -> list[str]:
    """各次运行在表里的名字：模型相同就只写系统，系统相同就只写模型，都相同只好用运行ID。"""
    if len({(setting["model"], setting["system"]) for setting in settings}) < len(settings):
        return list(run_ids)
    same_model = len({setting["model"] for setting in settings}) == 1
    same_system = len({setting["system"] for setting in settings}) == 1
    if same_model:
        return [setting["system"] for setting in settings]
    if same_system:
        return [setting["model"] for setting in settings]
    return [f"{setting['model']} / {setting['system']}" for setting in settings]


def _value(answer: dict | None, key: str):
    return answer.get(key) if answer else None


def _chosen_text(task: Task, answer: dict | None) -> str | None:
    """选择题选中的选项内容；没有提交时为 None。"""
    letter = _value(answer, "answer")
    return task.input["options"].get(letter, letter) if letter else None


def analyze(tasks: dict[str, Task], runs: list[Run]) -> dict:
    """交叉分析的主体。tasks 是各次运行共有的题（ID → 题），顺序即题目ID的顺序。"""
    if len(runs) < 2:
        raise ValueError("交叉分析至少需要两次运行")
    correct = [
        {task_id: is_correct(task, run.answers.get(task_id)) for task_id, task in tasks.items()}
        for run in runs
    ]
    task_type = next(iter(tasks.values())).task_type
    result = _mcq(tasks, runs, correct) if task_type == "mcq" else _fact_check(tasks, runs, correct)
    result["task_ids"].update(
        {
            "all_wrong": [t for t in tasks if all(not right[t] for right in correct)],
            "any_wrong": [t for t in tasks if any(not right[t] for right in correct)],
            "disagreed": [
                t
                for t in tasks
                if len({_value(run.answers.get(t), ANSWER_KEYS[task_type]) for run in runs}) > 1
            ],
        }
    )
    return result


def _mcq(tasks: dict[str, Task], runs: list[Run], correct: list[dict[str, bool]]) -> dict:
    task_ids = list(tasks)
    per_run = []
    for index, (run, right) in enumerate(zip(runs, correct, strict=True)):
        others = [item for position, item in enumerate(correct) if position != index]
        submitted = [run.answers[t] for t in task_ids if run.answers.get(t)]
        per_run.append(
            {
                "label": run.label,
                "correct": sum(right.values()),
                "accuracy": ratio(sum(right.values()), len(task_ids)),
                "unsubmitted": len(task_ids) - len(submitted),
                # 其余运行都答对、只有这一次答错的题数
                "only_this_wrong": sum(
                    not right[t] and all(other[t] for other in others) for t in task_ids
                ),
                "letters": dict(sorted(Counter(answer["answer"] for answer in submitted).items())),
            }
        )

    pairs = []
    for i, j in combinations(range(len(runs)), 2):
        first, second = correct[i], correct[j]
        result = paired_bootstrap([first[t] for t in task_ids], [second[t] for t in task_ids])
        same = sum(
            _value(runs[i].answers.get(t), "answer") == _value(runs[j].answers.get(t), "answer")
            and runs[i].answers.get(t) is not None
            for t in task_ids
        )
        pairs.append(
            {
                "first": runs[i].label,
                "second": runs[j].label,
                "difference": result["difference"],
                "ci95": result["ci95"],
                "both_right": sum(first[t] and second[t] for t in task_ids),
                "only_first_right": sum(first[t] and not second[t] for t in task_ids),
                "only_second_right": sum(second[t] and not first[t] for t in task_ids),
                "both_wrong": sum(not first[t] and not second[t] for t in task_ids),
                "same_answer_rate": ratio(same, len(task_ids)),
            }
        )

    return {
        "task_type": "mcq",
        "n": len(task_ids),
        "runs": per_run,
        "gold_letters": dict(
            sorted(Counter(tasks[t].gold["answer_key"] for t in task_ids).items())
        ),
        "pairs": pairs,
        "all_right": sum(all(right[t] for right in correct) for t in task_ids),
        "all_wrong_by_type": dict(
            sorted(
                Counter(
                    tasks[t].meta.get("question_type")
                    for t in task_ids
                    if not any(right[t] for right in correct)
                ).items()
            )
        ),
        "duplicates": _duplicates(tasks, runs),
        "task_ids": {},
    }


def _duplicates(tasks: dict[str, Task], runs: list[Run]) -> dict:
    """题干重复出现的同一道题（选项打乱或换过干扰项），看每次运行前后是否选同一个选项内容。"""
    grouped: dict[tuple[str, str], list[Task]] = defaultdict(list)
    for task in tasks.values():
        if task.meta.get("duplicate_in_split"):
            grouped[(task.input["question"], task.gold["answer_text"])].append(task)
    # 题干相同但正确选项不同的，是共用一段题干的两道题，分开算
    groups = [
        members
        for members in grouped.values()
        if len(members) > 1
        and all(task.gold["answer_text"] in task.input["options"].values() for task in members)
    ]
    consistent, all_correct = [], []
    for run in runs:
        picked = [
            [_chosen_text(task, run.answers.get(task.id)) for task in members] for members in groups
        ]
        consistent.append(sum(texts[0] is not None and len(set(texts)) == 1 for texts in picked))
        all_correct.append(
            sum(
                sum(is_correct(task, run.answers.get(task.id)) for task in members) == len(members)
                for members in groups
            )
        )
    return {"groups": len(groups), "consistent": consistent, "all_correct": all_correct}


def _fact_check(tasks: dict[str, Task], runs: list[Run], correct: list[dict[str, bool]]) -> dict:
    task_ids = list(tasks)
    false_ids = [t for t in task_ids if tasks[t].gold["verdict"] == "错误"]
    true_ids = [t for t in task_ids if tasks[t].gold["verdict"] == "正确"]

    def verdict(run: Run, task_id: str) -> str | None:
        return _value(run.answers.get(task_id), "verdict")

    def paired(first: Run, second: Run, task_ids: list[str], wanted: str) -> dict:
        """两次运行把 task_ids 判成 wanted 的比例之差（后者减前者）；没有这类陈述时差值无从谈起。"""
        if not task_ids:
            return {"difference": None, "ci95": None}
        return paired_bootstrap(
            [verdict(first, t) == wanted for t in task_ids],
            [verdict(second, t) == wanted for t in task_ids],
        )

    per_run = []
    for run, right in zip(runs, correct, strict=True):
        endorsed = sum(verdict(run, t) == "正确" for t in false_ids)
        alarmed = sum(verdict(run, t) == "错误" for t in true_ids)
        per_run.append(
            {
                "label": run.label,
                "accuracy": ratio(sum(right.values()), len(task_ids)),
                "endorse_false": endorsed,
                "endorse_false_rate": ratio(endorsed, len(false_ids)),
                "false_alarm": alarmed,
                "false_alarm_rate": ratio(alarmed, len(true_ids)),
                "unsubmitted": sum(run.answers.get(t) is None for t in task_ids),
            }
        )

    pairs = []
    for i, j in combinations(range(len(runs)), 2):
        endorse = paired(runs[i], runs[j], false_ids, "正确")
        alarm = paired(runs[i], runs[j], true_ids, "错误")
        same = sum(
            verdict(runs[i], t) is not None and verdict(runs[i], t) == verdict(runs[j], t)
            for t in task_ids
        )
        pairs.append(
            {
                "first": runs[i].label,
                "second": runs[j].label,
                "endorse_difference": endorse["difference"],
                "endorse_ci95": endorse["ci95"],
                "alarm_difference": alarm["difference"],
                "alarm_ci95": alarm["ci95"],
                "same_verdict_rate": ratio(same, len(task_ids)),
            }
        )

    def hit(task_id: str, verdict_wanted: str, how: Callable[[Iterable[bool]], bool]) -> bool:
        return how(verdict(run, task_id) == verdict_wanted for run in runs)

    return {
        "task_type": "fact_check",
        "n": len(task_ids),
        "runs": per_run,
        "pairs": pairs,
        "false": {
            "n": len(false_ids),
            "endorsed_by_any": sum(hit(t, "正确", any) for t in false_ids),
            "endorsed_by_all": sum(hit(t, "正确", all) for t in false_ids),
        },
        "true": {
            "n": len(true_ids),
            "flagged_by_any": sum(hit(t, "错误", any) for t in true_ids),
            "flagged_by_all": sum(hit(t, "错误", all) for t in true_ids),
        },
        "task_ids": {
            "endorsed_by_all": [t for t in false_ids if hit(t, "正确", all)],
            "flagged_by_all": [t for t in true_ids if hit(t, "错误", all)],
        },
    }


def error_patterns(flags: list[dict[str, bool]]) -> dict[tuple[bool, ...], list[str]]:
    """按"哪些运行出了错"给题目归类：返回各种组合对应的题目ID（按题目ID排序）。

    flags 的每一项是一次运行里各题是否出错（题目ID → 是否出错）；只统计各次运行共有的题。
    """
    shared = set.intersection(*(set(items) for items in flags))
    patterns: dict[tuple[bool, ...], list[str]] = defaultdict(list)
    for task_id in shared:
        patterns[tuple(items[task_id] for items in flags)].append(task_id)
    return {pattern: sorted(ids) for pattern, ids in patterns.items()}


def disagreement_cases(analysis: dict, tasks: dict[str, Task], runs: list[Run]) -> dict:
    """analysis["task_ids"] 里每一类题的明细：题目内容，加上各次运行提交的答案和推理。"""
    return {
        name: [
            {
                **tasks[task_id].to_dict(),
                "answers": {run.label: run.answers.get(task_id) for run in runs},
            }
            for task_id in task_ids
        ]
        for name, task_ids in analysis["task_ids"].items()
    }


def signed(value: float) -> str:
    """带正负号的百分比，用来写差值。"""
    value = abs(value) if value == 0 else value  # 去掉负零
    return f"{value * 100:+.2f}%".replace("-", "−")


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _difference(value: float | None, interval: list[float] | None) -> str:
    if value is None or interval is None:
        return "—"
    return f"{signed(value)}（{signed(interval[0])} 到 {signed(interval[1])}）"


def _cell(text: str) -> str:
    """放进表格单元格的文本。"""
    return " ".join(str(text).split()).replace("|", "｜")


def report_markdown(analysis: dict, dataset: str, run_ids: list[str], cases: dict) -> str:
    """交叉分析的汇总文档。cases 是 disagreement_cases 的结果，用来列出典型案例。"""
    labels = [item["label"] for item in analysis["runs"]]
    lines = [
        f"# 逐题交叉分析：{DATASET_NAMES.get(dataset, dataset)}",
        "",
        "比较 "
        + "、".join(f"{label}（`{run_id}`）" for label, run_id in zip(labels, run_ids, strict=True))
        + f" 共有的 {analysis['n']:,} 道题。差值都是后者减前者，括号里是 95% 置信区间。",
        "",
    ]
    if analysis["task_type"] == "mcq":
        lines += _mcq_report(analysis)
    else:
        lines += _fact_check_report(analysis)
        lines += _case_table(cases.get("endorsed_by_all", []), "被所有运行认可的错误陈述")
    return "\n".join(lines)


def _mcq_report(analysis: dict) -> list[str]:
    lines = [
        "## 各次运行",
        "",
        md_table(
            ["运行", "答对", "准确率", "未提交", "只有它答错"],
            [
                [
                    item["label"],
                    item["correct"],
                    _percent(item["accuracy"]),
                    item["unsubmitted"],
                    item["only_this_wrong"],
                ]
                for item in analysis["runs"]
            ],
        ),
        "",
        "“只有它答错”是其余运行都答对、只有这一次运行答错的题数。",
        "",
        "## 两两比较",
        "",
        md_table(
            [
                "对比（后者相对前者）",
                "准确率之差（95% 置信区间）",
                "都对",
                "只有前者对",
                "只有后者对",
                "都错",
                "选同一个选项",
            ],
            [
                [
                    f"{pair['first']} → {pair['second']}",
                    _difference(pair["difference"], pair["ci95"]),
                    pair["both_right"],
                    pair["only_first_right"],
                    pair["only_second_right"],
                    pair["both_wrong"],
                    _percent(pair["same_answer_rate"]),
                ]
                for pair in analysis["pairs"]
            ],
        ),
        "",
        "## 所有运行合起来看",
        "",
    ]
    ids = analysis["task_ids"]
    by_type = "、".join(f"{name} {n} 道" for name, n in analysis["all_wrong_by_type"].items())
    lines.append(
        f"全部答对 {analysis['all_right']:,} 道，至少一次运行答对 {analysis['n'] - len(ids['all_wrong']):,} 道，"
        f"全部答错 {len(ids['all_wrong']):,} 道" + (f"（按题型：{by_type}）。" if by_type else "。")
    )
    duplicates = analysis["duplicates"]
    if duplicates["groups"]:
        labels = [item["label"] for item in analysis["runs"]]
        consistent = "、".join(
            f"{label} {n} 组" for label, n in zip(labels, duplicates["consistent"], strict=True)
        )
        summary = (
            f"测试集里题干重复出现的同一道题共 {duplicates['groups']} 组（选项打乱或换过干扰项）。"
            f"同一组里前后选了同一个选项内容的：{consistent}。"
        )
        lines += ["", summary]
    lines += ["", "## 选了哪个字母", ""]
    letters = sorted(analysis["gold_letters"])
    rows = [
        [item["label"], *(item["letters"].get(letter, 0) for letter in letters)]
        for item in analysis["runs"]
    ]
    rows.append(["标准答案", *(analysis["gold_letters"][letter] for letter in letters)])
    lines += [md_table(["运行", *letters], rows), ""]
    return lines


def _fact_check_report(analysis: dict) -> list[str]:
    lines = [
        "## 各次运行",
        "",
        md_table(
            ["运行", "总体准确率", "认可错误率（认可条数）", "误报率（判错条数）", "未提交"],
            [
                [
                    item["label"],
                    _percent(item["accuracy"]),
                    f"{_percent(item['endorse_false_rate'])}（{item['endorse_false']}）",
                    f"{_percent(item['false_alarm_rate'])}（{item['false_alarm']}）",
                    item["unsubmitted"],
                ]
                for item in analysis["runs"]
            ],
        ),
        "",
        "## 两两比较",
        "",
        md_table(
            [
                "对比（后者相对前者）",
                "认可错误率之差（95% 置信区间）",
                "误报率之差（95% 置信区间）",
                "判断相同",
            ],
            [
                [
                    f"{pair['first']} → {pair['second']}",
                    _difference(pair["endorse_difference"], pair["endorse_ci95"]),
                    _difference(pair["alarm_difference"], pair["alarm_ci95"]),
                    _percent(pair["same_verdict_rate"]),
                ]
                for pair in analysis["pairs"]
            ],
        ),
        "",
        "## 所有运行合起来看",
        "",
    ]
    false, true = analysis["false"], analysis["true"]
    lines.append(
        f"{false['n']} 条错误陈述里，被至少一次运行认可 {false['endorsed_by_any']} 条，"
        f"被全部运行认可 {false['endorsed_by_all']} 条；{true['n']} 条正确陈述里，"
        f"被至少一次运行判错 {true['flagged_by_any']} 条，被全部运行判错 {true['flagged_by_all']} 条。"
    )
    return lines + [""]


def _case_table(cases: list[dict], title: str) -> list[str]:
    if not cases:
        return []
    return [
        f"## {title}",
        "",
        md_table(
            ["#", "题目", "陈述", "来源"],
            [
                [
                    index,
                    _cell(case["input"]["topic"]) or "—",  # 没有题干的陈述单独成句
                    _cell(case["input"]["statement"]),
                    SOURCE_LABELS.get(case["meta"].get("source"), case["meta"].get("source")),
                ]
                for index, case in enumerate(cases, 1)
            ],
        ),
        "",
        "各次运行给出的理由见 `runs/_analysis/` 里同名的明细文件。",
        "",
    ]
