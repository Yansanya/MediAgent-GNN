"""逐题交叉分析。"""

from __future__ import annotations

from dataclasses import replace

import pytest
from fakes import fact_task, mcq_task

from mediagent_gnn.eval.cross import (
    Run,
    analyze,
    disagreement_cases,
    error_patterns,
    report_markdown,
    run_labels,
    signed,
)


def mcq_tasks(count: int = 5) -> dict:
    return {f"t{i}": mcq_task("B", f"t{i}") for i in range(1, count + 1)}


def run(label: str, field: str, **values: str | None) -> Run:
    """造一次运行：values 是题目ID → 选项字母或判断，None 表示没有提交答案。"""
    answers = {task_id: {field: value} if value else None for task_id, value in values.items()}
    return Run(label, label, answers)


def test_mcq_pair_shows_what_each_run_gets_that_the_other_does_not():
    first = run("甲", "answer", t1="B", t2="A", t3="B", t4="B", t5=None)
    second = run("乙", "answer", t1="B", t2="B", t3="A", t4="B", t5="B")
    analysis = analyze(mcq_tasks(), [first, second])

    assert analysis["n"] == 5
    per_run = [
        (item["correct"], item["unsubmitted"], item["only_this_wrong"]) for item in analysis["runs"]
    ]
    assert per_run == [(3, 1, 2), (4, 0, 1)]  # 甲答错的 t2、t5 乙都对；乙答错的 t3 甲对
    assert [item["letters"] for item in analysis["runs"]] == [{"A": 1, "B": 3}, {"A": 1, "B": 4}]
    (pair,) = analysis["pairs"]
    assert pair["difference"] == 0.2
    assert pair["ci95"][0] <= 0.2 <= pair["ci95"][1]
    assert (pair["both_right"], pair["only_first_right"], pair["only_second_right"]) == (2, 1, 2)
    assert (pair["both_wrong"], pair["same_answer_rate"]) == (0, 0.4)  # 没提交答案的不算选了同一个
    assert analysis["gold_letters"] == {"B": 5}


def test_questions_every_run_gets_wrong():
    tasks = mcq_tasks()
    for name in ("t2", "t5"):
        tasks[name] = replace(tasks[name], meta={"question_type": "治疗"})
    first = run("甲", "answer", t1="A", t2="A", t3="A", t4="B", t5="A")
    second = run("乙", "answer", t1="A", t2="A", t3="B", t4="B", t5="B")
    third = run("丙", "answer", t1="B", t2="A", t3="B", t4="A", t5="B")
    analysis = analyze(tasks, [first, second, third])

    assert analysis["all_right"] == 0  # 每道题都至少有一次运行答错
    assert analysis["task_ids"]["all_wrong"] == ["t2"]
    assert analysis["task_ids"]["any_wrong"] == ["t1", "t2", "t3", "t4", "t5"]
    assert analysis["task_ids"]["disagreed"] == ["t1", "t3", "t4", "t5"]
    assert analysis["all_wrong_by_type"] == {"治疗": 1}
    assert [item["only_this_wrong"] for item in analysis["runs"]] == [2, 0, 1]  # 甲：t3、t5；丙：t4


def test_duplicates_compare_option_content_not_letters():
    options = {"A": "甲", "B": "乙", "C": "丙", "D": "丁"}
    shuffled = {"A": "丁", "B": "甲", "C": "乙", "D": "丙"}  # 同一道题，选项换了位置
    flagged = {"duplicate_in_split": True}

    def variant(task_id, answer_key, item_options, **changes):
        task = replace(
            mcq_task(answer_key, task_id),
            input={"question": "重复的题干", "options": item_options},
            meta=flagged,
        )
        return replace(task, **changes)

    tasks = {
        "t1": variant("t1", "B", options),
        "t2": variant("t2", "C", shuffled),
        "t3": variant("t3", "B", options, gold={"answer_key": "B", "answer_text": "另一个答案"}),
    }
    steady = run("甲", "answer", t1="B", t2="C")  # 两次都选了"乙"
    drifting = run("乙", "answer", t1="B", t2="D")  # 第二次选了"丙"

    duplicates = analyze(tasks, [steady, drifting])["duplicates"]
    # t3 的正确选项和另外两道不一样，不算同一道题
    assert duplicates == {"groups": 1, "consistent": [1, 0], "all_correct": [1, 0]}


def test_fact_check_lists_statements_every_run_endorses():
    tasks = {
        "f1": fact_task("错误", "f1"),
        "f2": fact_task("错误", "f2"),
        "f3": fact_task("错误", "f3"),
        "t1": fact_task("正确", "t1"),
        "t2": fact_task("正确", "t2"),
    }
    first = run("甲", "verdict", f1="正确", f2="错误", f3="错误", t1="正确", t2="正确")
    second = run("乙", "verdict", f1="正确", f2="正确", f3="错误", t1="错误", t2=None)
    analysis = analyze(tasks, [first, second])

    assert analysis["false"] == {"n": 3, "endorsed_by_any": 2, "endorsed_by_all": 1}
    assert analysis["true"] == {"n": 2, "flagged_by_any": 1, "flagged_by_all": 0}
    assert analysis["task_ids"]["endorsed_by_all"] == ["f1"]
    assert analysis["task_ids"]["flagged_by_all"] == []
    rates = [(item["endorse_false_rate"], item["false_alarm_rate"]) for item in analysis["runs"]]
    assert rates == [(round(1 / 3, 4), 0.0), (round(2 / 3, 4), 0.5)]
    (pair,) = analysis["pairs"]
    assert pair["endorse_difference"] == 0.3333
    assert pair["alarm_difference"] == 0.5
    assert pair["same_verdict_rate"] == 0.4


def test_labels_name_only_what_differs():
    def setting(model, system):
        return {"model": model, "system": system}

    ids = ["r1", "r2"]
    assert run_labels([setting("m", "甲"), setting("m", "乙")], ids) == ["甲", "乙"]
    assert run_labels([setting("甲", "s"), setting("乙", "s")], ids) == ["甲", "乙"]
    assert run_labels([setting("甲", "x"), setting("乙", "y")], ids) == ["甲 / x", "乙 / y"]
    assert run_labels([setting("m", "s"), setting("m", "s")], ids) == ids  # 只能靠运行ID区分


def test_signed_difference():
    assert signed(0.0009) == "+0.09%"
    assert signed(-0.007) == "−0.70%"
    assert signed(-0.0) == "+0.00%"


def test_report_names_the_runs_and_lists_endorsed_statements():
    task = replace(
        fact_task("错误", "f1"), input={"topic": "缺铁", "statement": "血清铁升高 | 结合\n力降低"}
    )
    tasks = {"f1": task}
    runs = [run("甲", "verdict", f1="正确"), run("乙", "verdict", f1="正确")]
    analysis = analyze(tasks, runs)

    text = report_markdown(
        analysis, "fact_check", ["r1", "r2"], disagreement_cases(analysis, tasks, runs)
    )

    assert "# 逐题交叉分析：陈述核对 fact_check" in text
    assert "甲（`r1`）、乙（`r2`） 共有的 1 道题" in text
    assert "1 条错误陈述里，被至少一次运行认可 1 条，被全部运行认可 1 条" in text
    assert "## 被所有运行认可的错误陈述" in text
    assert "| 缺铁 | 血清铁升高 ｜ 结合 力降低 | 选正确的题里被选中的选项 |" in text


def test_mcq_report_has_no_statement_table():
    tasks = mcq_tasks()
    runs = [run("甲", "answer", t1="B"), run("乙", "answer", t1="B")]
    analysis = analyze(tasks, runs)

    text = report_markdown(
        analysis, "medqa_mcq", ["r1", "r2"], disagreement_cases(analysis, tasks, runs)
    )

    assert "全部答对 1 道，至少一次运行答对 1 道，全部答错 4 道（按题型：诊断 4 道）。" in text
    assert "被所有运行认可的错误陈述" not in text


def test_at_least_two_runs_are_needed():
    with pytest.raises(ValueError):
        analyze(mcq_tasks(), [run("甲", "answer", t1="B")])


def test_error_patterns_group_tasks_by_which_runs_got_them_wrong():
    first = {"t1": True, "t2": True, "t3": False, "t4": False, "t5": True}
    second = {"t1": True, "t2": False, "t3": False, "t4": True, "t6": True}
    third = {"t1": False, "t2": True, "t3": False, "t4": True}

    # t5、t6 不是三次运行共有的题，不算进来
    assert error_patterns([first, second, third]) == {
        (True, True, False): ["t1"],
        (True, False, True): ["t2"],
        (False, False, False): ["t3"],
        (False, True, True): ["t4"],
    }
