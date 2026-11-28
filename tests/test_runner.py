"""运行器：落盘、续跑、设定不一致时拒绝续跑。不联网。"""

from __future__ import annotations

import dataclasses
import json

import pytest
from fakes import mcq_task

from mediagent_gnn.eval.runner import (
    RunSettings,
    new_run_id,
    read_jsonl,
    run_evaluation,
    write_jsonl,
)


class FakeAgent:
    """每道题都答对，并记下被叫到回答的题。"""

    def __init__(self):
        self.calls = []

    def run(self, task, system_prompt):
        self.calls.append(task.id)
        return {
            "task_id": task.id,
            "steps": [
                {
                    "tool_calls": [{"id": "c", "name": "submit_answer", "arguments": {}}],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 2,
                        "reasoning_tokens": 0,
                        "cached_prompt_tokens": 0,
                    },
                }
            ],
            "answer": {"answer": task.gold["answer_key"]},
            "rejections": [],
            "answer_error": None,
            "unsubmitted": False,
            "error": None,
            "reflection": None,
            "llm_calls": 1,
            "latency_s": 0.01,
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "reasoning_tokens": 0,
                "cached_prompt_tokens": 0,
            },
            "tool_calls": {},
        }


def make_settings(tasks, **overrides):
    settings = RunSettings(
        model="m",
        system="s",
        dataset="d",
        dataset_sha256="abc",
        task_ids=tuple(task.id for task in tasks),
        max_steps=8,
        nudges=1,
        system_prompt="提示词",
    )
    return dataclasses.replace(settings, **overrides) if overrides else settings


def prepare_interrupted_run(run_dir, tasks, trajectories):
    """模拟一次没跑完的运行：写下设定文件和已有的轨迹。"""
    write_jsonl(
        run_dir / "config.json",
        [
            {
                "settings": json.loads(json.dumps(dataclasses.asdict(make_settings(tasks)))),
                "n_tasks": len(tasks),
                "git_commit": "abc",
            }
        ],
    )
    write_jsonl(run_dir / "trajectories.jsonl", trajectories)


def test_writing_no_records_leaves_a_truly_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    write_jsonl(path, [])
    assert path.read_bytes() == b""
    assert read_jsonl(path) == []


def test_run_writes_trajectories_metrics_and_summary(tmp_path):
    tasks = [mcq_task("B", f"t{i}") for i in range(3)]
    run_dir, report_dir = tmp_path / "runs" / "r1", tmp_path / "reports" / "r1"
    metrics = run_evaluation(
        FakeAgent(),
        tasks,
        make_settings(tasks),
        concurrency=2,
        run_dir=run_dir,
        report_dir=report_dir,
    )
    assert metrics["n"] == 3 and metrics["accuracy"] == 1.0
    assert [item["task_id"] for item in read_jsonl(run_dir / "trajectories.jsonl")] == [
        "t0",
        "t1",
        "t2",
    ]
    for directory in (run_dir, report_dir):
        saved = json.loads((directory / "metrics.json").read_text("utf-8"))
        assert saved["run_id"] == "r1"
        assert saved["metrics"]["accuracy"] == 1.0
        assert saved["settings"]["task_ids"] == ["t0", "t1", "t2"]
    summary = (report_dir / "summary.md").read_text("utf-8")
    assert "100.0%" in summary and "模型 `m`" in summary


def test_resume_only_runs_the_missing_tasks(tmp_path):
    tasks = [mcq_task("B", f"t{i}") for i in range(3)]
    run_dir = tmp_path / "runs" / "r1"
    prepare_interrupted_run(run_dir, tasks, [FakeAgent().run(task, "提示词") for task in tasks[:2]])

    agent = FakeAgent()
    metrics = run_evaluation(
        agent,
        tasks,
        make_settings(tasks),
        concurrency=2,
        run_dir=run_dir,
        report_dir=tmp_path / "reports",
        resume=True,
    )
    assert agent.calls == ["t2"]
    assert metrics["n"] == 3 and metrics["accuracy"] == 1.0
    assert len(read_jsonl(run_dir / "trajectories.jsonl")) == 3


def test_resume_reruns_tasks_that_errored(tmp_path):
    tasks = [mcq_task("B", f"t{i}") for i in range(3)]
    run_dir = tmp_path / "runs" / "r1"
    trajectories = [FakeAgent().run(task, "提示词") for task in tasks]
    trajectories[0]["error"] = "APITimeoutError: 请求超时"  # 上次因网络问题没拿到结果
    trajectories[1]["unsubmitted"], trajectories[1]["answer"] = (
        True,
        None,
    )  # 模型自己没作答，算有效结果
    prepare_interrupted_run(run_dir, tasks, trajectories)

    agent = FakeAgent()
    metrics = run_evaluation(
        agent,
        tasks,
        make_settings(tasks),
        concurrency=2,
        run_dir=run_dir,
        report_dir=tmp_path / "reports",
        resume=True,
    )
    assert agent.calls == ["t0"]  # 只重跑出错的那道
    assert metrics["n"] == 3 and metrics["errored"] == 0
    assert metrics["unsubmitted"] == 1


def test_resume_allows_a_different_concurrency(tmp_path):
    tasks = [mcq_task("B", f"t{i}") for i in range(2)]
    run_dir = tmp_path / "runs" / "r1"
    prepare_interrupted_run(run_dir, tasks, [FakeAgent().run(tasks[0], "提示词")])
    metrics = run_evaluation(
        FakeAgent(),
        tasks,
        make_settings(tasks),
        concurrency=16,  # 并发数不影响结果，续跑时可以改
        run_dir=run_dir,
        report_dir=tmp_path / "reports",
        resume=True,
    )
    assert metrics["n"] == 2 and metrics["accuracy"] == 1.0


def test_resume_refuses_when_the_settings_differ(tmp_path):
    tasks = [mcq_task("B", "t0")]
    run_dir = tmp_path / "runs" / "r1"
    prepare_interrupted_run(run_dir, tasks, [FakeAgent().run(tasks[0], "提示词")])
    with pytest.raises(ValueError):
        run_evaluation(
            FakeAgent(),
            tasks,
            make_settings(tasks, max_steps=9),
            concurrency=2,
            run_dir=run_dir,
            report_dir=tmp_path / "reports",
            resume=True,
        )


def test_existing_run_needs_resume(tmp_path):
    tasks = [mcq_task("B", "t0")]
    run_dir = tmp_path / "runs" / "r1"
    run_evaluation(
        FakeAgent(),
        tasks,
        make_settings(tasks),
        concurrency=2,
        run_dir=run_dir,
        report_dir=tmp_path / "reports",
    )
    with pytest.raises(FileExistsError):
        run_evaluation(
            FakeAgent(),
            tasks,
            make_settings(tasks),
            concurrency=2,
            run_dir=run_dir,
            report_dir=tmp_path / "reports",
        )


def test_run_id_names_the_run():
    settings = make_settings([mcq_task()])
    assert new_run_id(settings).endswith("-m-s-d")


def test_resume_tolerates_settings_that_older_runs_did_not_have(tmp_path):
    tasks = [mcq_task("B", f"t{i}") for i in range(2)]
    run_dir = tmp_path / "runs" / "r1"
    prepare_interrupted_run(run_dir, tasks, [FakeAgent().run(tasks[0], "提示词")])
    config = json.loads((run_dir / "config.json").read_text("utf-8"))
    for key in ("tools_sha256", "tool_char_limit"):  # 旧运行的设定里没有这两个字段
        config["settings"].pop(key, None)
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False), "utf-8")

    agent = FakeAgent()
    settings = dataclasses.replace(make_settings(tasks), tools_sha256="abc", tool_char_limit=12_000)
    metrics = run_evaluation(
        agent,
        tasks,
        settings,
        concurrency=2,
        run_dir=run_dir,
        report_dir=tmp_path / "reports",
        resume=True,
    )
    assert agent.calls == ["t1"] and metrics["n"] == 2


def test_resume_refuses_when_the_tool_definitions_changed(tmp_path):
    tasks = [mcq_task("B", f"t{i}") for i in range(2)]
    run_dir = tmp_path / "runs" / "r1"
    prepare_interrupted_run(run_dir, tasks, [FakeAgent().run(tasks[0], "提示词")])
    settings = dataclasses.replace(make_settings(tasks), tools_sha256="工具定义变了")
    with pytest.raises(ValueError, match="不一致"):
        run_evaluation(
            FakeAgent(),
            tasks,
            settings,
            concurrency=2,
            run_dir=run_dir,
            report_dir=tmp_path / "reports",
            resume=True,
        )
