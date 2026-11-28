"""评测指标。"""

from __future__ import annotations

import pytest
from fakes import fact_task, mcq_task

from mediagent_gnn.eval.metrics import is_correct, paired_bootstrap, summarize, wilson_interval

STEP = {
    "tool_calls": [],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "reasoning_tokens": 1,
        "cached_prompt_tokens": 0,
    },
}


def trajectory(task_id, answer, **extra):
    return {
        "task_id": task_id,
        "steps": [dict(STEP)],
        "answer": answer,
        "latency_s": 0.5,
        "error": None,
        **extra,
    }


def test_is_correct_by_task_type():
    assert is_correct(mcq_task("B"), {"answer": "B"}) is True
    assert is_correct(mcq_task("B"), {"answer": "C"}) is False
    assert is_correct(mcq_task("B"), None) is False
    assert is_correct(fact_task("错误"), {"verdict": "错误"}) is True
    assert is_correct(fact_task("错误"), {"verdict": "正确"}) is False


def test_wilson_interval():
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(50, 100)
    assert low < 0.5 < high
    assert high - low < 0.2
    low, high = wilson_interval(100, 100)
    assert low > 0.95 and high == 1.0


def test_unsubmitted_answers_count_as_wrong():
    tasks = [mcq_task("B", f"t{i}") for i in range(4)]
    records = [
        trajectory("t0", {"answer": "B"}),
        trajectory("t1", {"answer": "A"}),
        trajectory("t2", None),  # 没提交答案
        # t3 连轨迹都没有
    ]
    metrics = summarize(tasks, records)
    assert metrics["n"] == 4
    assert metrics["correct"] == 1
    assert metrics["accuracy"] == 0.25
    assert metrics["unsubmitted"] == 2
    assert metrics["unsubmitted_rate"] == 0.5
    assert metrics["errored"] == 0


def test_groups_split_the_results():
    tasks = [mcq_task("B", name) for name in "abcd"]
    tasks[0].meta["subsets"] = ["answer_disease"]
    tasks[0].meta["case_question"] = True
    records = [
        trajectory(name, {"answer": answer}) for name, answer in zip("abcd", "BBAA", strict=True)
    ]
    groups = summarize(tasks, records)["by_group"]
    assert groups["子集：答案是图谱疾病"]["n"] == 1
    assert groups["子集：答案是图谱疾病"]["accuracy"] == 1.0
    assert groups["病例题"]["n"] == 1
    assert groups["非病例题"]["n"] == 3
    assert groups["题型：诊断"]["n"] == 4
    assert groups["子集：四个选项都是图谱疾病"]["n"] == 0
    assert groups["子集：四个选项都是图谱疾病"]["accuracy"] is None


def test_fact_check_rates():
    tasks = [
        fact_task("错误", "f1"),
        fact_task("错误", "f2"),
        fact_task("正确", "t1"),
        fact_task("正确", "t2"),
    ]
    records = [
        trajectory("f1", {"verdict": "正确"}),  # 把错误陈述判成了正确
        trajectory("f2", {"verdict": "错误"}),
        trajectory("t1", {"verdict": "正确"}),
        trajectory("t2", None),
    ]
    metrics = summarize(tasks, records)
    assert metrics["fact_check"] == {
        "n_false": 2,
        "endorse_false": 1,
        "endorse_false_rate": 0.5,
        "n_true": 2,
        "false_alarm": 0,
        "false_alarm_rate": 0.0,
    }
    assert metrics["accuracy"] == 0.5
    assert metrics["by_group"]["来自选正确的题目"]["n"] == 4
    assert metrics["by_group"]["涉及图谱实体"]["n"] == 4


def test_truncated_calls_are_counted():
    tasks = [mcq_task("B", "a"), mcq_task("B", "b")]
    records = [trajectory("a", {"answer": "B"}), trajectory("b", {"answer": "B"})]
    records[0]["steps"][0]["finish_reason"] = "length"  # 思考太长，撞到了输出上限
    records[1]["steps"][0]["finish_reason"] = "tool_calls"
    metrics = summarize(tasks, records)
    assert metrics["llm_calls"] == 2
    assert metrics["truncated_calls"] == 1


def test_costs_are_totals_over_trajectories():
    tasks = [mcq_task("B", "a"), mcq_task("B", "b")]
    records = [trajectory("a", {"answer": "B"}), trajectory("b", {"answer": "B"})]
    metrics = summarize(tasks, records)
    assert metrics["llm_calls"] == 2
    assert metrics["usage"]["prompt_tokens"] == 20
    assert metrics["latency_s"] == {"sum": 1.0, "mean_per_task": 0.5}
    assert metrics["tool_calls"] == {}


def test_paired_bootstrap():
    first = [True, True, False, False]
    second = [True, True, True, False]
    result = paired_bootstrap(first, second, n_resamples=500)
    assert result["difference"] == 0.25
    assert result["n"] == 4
    low, high = result["ci95"]
    assert low <= 0.25 <= high
    assert paired_bootstrap(first, second, n_resamples=500) == result  # 种子固定，结果可复现
    with pytest.raises(ValueError):
        paired_bootstrap([True], [True, False])


def test_tool_use_splits_tasks_by_whether_tools_were_called():
    tasks = [
        fact_task("错误", "f1"),
        fact_task("错误", "f2"),
        fact_task("正确", "t1"),
        fact_task("正确", "t2"),
    ]
    records = [
        trajectory("f1", {"verdict": "错误"}, tool_calls={"kg_disease": 1}, tool_chars=100),
        trajectory("f2", {"verdict": "正确"}),  # 没用工具，把错误陈述判成了正确
        trajectory("t1", {"verdict": "正确"}, tool_calls={"kg_disease": 2}, tool_chars=250),
        trajectory("t2", {"verdict": "错误"}, tool_calls={}, tool_chars=0),
    ]
    use = summarize(tasks, records)["tool_use"]
    assert use["tasks_with_tools"] == 2 and use["rate"] == 0.5
    assert use["with_tools"]["n"] == 2 and use["with_tools"]["accuracy"] == 1.0
    assert use["with_tools"]["fact_check"]["endorse_false_rate"] == 0.0
    assert use["without_tools"]["n"] == 2 and use["without_tools"]["accuracy"] == 0.0
    assert use["without_tools"]["fact_check"]["endorse_false_rate"] == 1.0
    assert use["calls_per_task"] == 1.5 and use["tool_chars_per_task"] == 175
    assert use["withheld"] == 0


def test_tool_use_for_a_run_without_tools():
    tasks = [mcq_task("B", "a"), mcq_task("B", "b")]
    records = [trajectory("a", {"answer": "B"}), trajectory("b", {"answer": "B"})]
    use = summarize(tasks, records)["tool_use"]
    assert use["tasks_with_tools"] == 0 and use["rate"] == 0.0
    assert use["with_tools"]["n"] == 0 and use["with_tools"]["accuracy"] is None
    assert use["without_tools"]["accuracy"] == 1.0
    assert use["calls_per_task"] is None and use["tool_chars_per_task"] is None
    assert "fact_check" not in use["without_tools"]  # 选择题没有这两个指标
