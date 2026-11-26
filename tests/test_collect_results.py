"""结果汇总脚本：只测纯函数，不读真实运行记录。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "collect_results.py"


@pytest.fixture(scope="module")
def collect():
    # scripts/ 不是包，按文件路径加载
    spec = importlib.util.spec_from_file_location("collect_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(model, system, dataset, run_id="20260101-000000", **metrics):
    base = {
        "n": 2,
        "correct": 1,
        "accuracy": 0.5,
        "accuracy_ci95": [0.1, 0.9],
        "unsubmitted": 0,
        "wall_time_s": 120.0,
        "usage": {"prompt_tokens": 150_000, "completion_tokens": 50_000},
        "by_group": {
            "题型：诊断": {
                "n": 1,
                "correct": 1,
                "accuracy": 1.0,
                "accuracy_ci95": [0.2, 1.0],
                "unsubmitted": 0,
            },
            "子集：答案是图谱疾病": {
                "n": 0,
                "correct": 0,
                "accuracy": None,
                "accuracy_ci95": None,
                "unsubmitted": 0,
            },
        },
    }
    base.update(metrics)
    return {
        "run_id": run_id,
        "settings": {"model": model, "system": system, "dataset": dataset},
        "metrics": base,
    }


def test_only_the_latest_run_is_kept_per_model_system_dataset(collect):
    older = record("m", "baseline", "medqa_mcq", "20260101-000000", accuracy=0.1)
    newer = record("m", "baseline", "medqa_mcq", "20260102-000000", accuracy=0.9)
    other = record("m", "kg", "medqa_mcq", "20260101-000000")
    latest = collect.latest_runs([older, newer, other])
    assert set(latest) == {("m", "baseline", "medqa_mcq"), ("m", "kg", "medqa_mcq")}
    assert latest[("m", "baseline", "medqa_mcq")]["metrics"]["accuracy"] == 0.9


def test_summary_shows_accuracy_with_interval_and_group_cells(collect):
    text = collect.build_summary([record("m", "baseline", "medqa_mcq")])
    assert "## 选择题 medqa_mcq" in text
    assert "50.0%（10.0%–90.0%）" in text
    assert "100.0%（1）" in text  # 有题的分组
    assert "20 万" not in text
    assert "| 20 | 2.0 | 0 |" in text  # 20 万 token，2 分钟，未提交 0


def test_datasets_without_runs_are_left_out(collect):
    text = collect.build_summary([record("m", "baseline", "fact_check")])
    assert "陈述核对 fact_check" in text
    assert "选择题 medqa_mcq" not in text


def test_fact_check_columns_show_hallucination_rates(collect):
    metrics = {"fact_check": {"endorse_false_rate": 0.07, "false_alarm_rate": 0.068}}
    text = collect.build_summary([record("m", "baseline", "fact_check", **metrics)])
    assert "认可错误率" in text and "| 7.0% | 6.8% |" in text
