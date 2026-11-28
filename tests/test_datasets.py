"""题目解析、提示词与答案格式、评测集的读写与抽样。不联网。"""

from __future__ import annotations

import pytest
from fakes import fact_task, mcq_task

from mediagent_gnn import medqa as mq
from mediagent_gnn.agent.prompts import (
    GNN_GUIDANCE,
    answer_error,
    answer_schema,
    system_prompt,
    user_message,
)
from mediagent_gnn.agent.tools import SUBMIT_ANSWER, build_registry
from mediagent_gnn.eval.datasets import load_tasks, sample_tasks, write_tasks


@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "关于卵巢形态学特征，说法正确的是（　　）。",
            ("pos", "关于卵巢形态学特征", "正确的是"),
        ),
        ("有关过敏性紫癜的叙述，错误的是（　　）。", ("neg", "有关过敏性紫癜", "错误的是")),
        (
            "急性乳腺炎形成脓肿后行切开引流时，错误的是（　　）。",
            ("neg", "急性乳腺炎形成脓肿后行切开引流时", "错误的是"),
        ),
        ("开放性骨折处理正确的是（　　）。", ("pos", "开放性骨折处理", "正确的是")),
        ("下列哪项是错误的？（　　）。", ("neg", "", "下列哪项是错误的？")),
        ("不符合慢性肺心病心电图表现的是（　　）。", None),  # 去掉提问后语义会变，不用
        ("男，32岁。右上腹疼痛。最可能的诊断是（　　）。", None),  # 不是判断题
        (
            "脑挫裂伤的临床表现中，下列哪项不相符合？（　　）。",
            ("neg", "脑挫裂伤的临床表现", "下列哪项不相符合？"),  # "不相符合"也是选错误的
        ),
        (
            "患者术后出现腹痛、腹胀。哪项处理正确？（　　）。",
            ("pos", "患者术后出现腹痛、腹胀", "哪项处理正确？"),  # "哪项处理"属于提问部分
        ),
    ],
)
def test_split_judgement(question, expected):
    judgement = mq.split_judgement(question)
    if expected is None:
        assert judgement is None
        return
    assert (judgement.polarity, judgement.topic, judgement.ask) == expected


def test_statement_like():
    assert mq.statement_like("用毛刷洗刷创口内污染的骨质") is True
    assert (
        mq.statement_like("维生素B12缺乏会导致巨幼细胞性贫血") is True
    )  # 字母是名词的一部分，不算引用选项
    assert mq.statement_like("以上都不是") is False
    assert mq.statement_like("(A)(B)均正确，(C)(D)均错误的情况都存在") is False
    assert mq.statement_like("身长大于47cm") is False  # 太短，多半依赖题干


def test_system_prompt_only_differs_by_whether_tools_exist():
    without = system_prompt(has_tools=False)
    with_tools = system_prompt(has_tools=True)
    assert "工具" not in without
    assert "submit_answer" in without
    assert with_tools.startswith(without.split("\n")[0])
    assert "图谱里没有的内容不代表错误" in with_tools
    assert "kg_search" in with_tools and "kg_disease" in with_tools
    # 系统③多一段 gnn_rank 的说明，系统②的提示词不变
    with_gnn = system_prompt(has_tools=True, gnn=True)
    assert "gnn_rank" in with_gnn and "gnn_rank" not in with_tools
    assert with_gnn.replace("\n" + GNN_GUIDANCE, "") == with_tools


def test_user_message_by_task_type():
    mcq = user_message(mcq_task())
    assert "测试题干" in mcq and "A. 甲" in mcq and "D. 丁" in mcq
    fact = user_message(fact_task())
    assert "话题：话题" in fact and "说法：一条说法" in fact
    task = fact_task()
    task.input["topic"] = ""  # 没有话题背景时不输出"话题"这一行
    assert "话题" not in user_message(task)


def test_answer_schema_and_validation():
    schema = answer_schema(mcq_task())
    assert schema["required"] == ["answer"]
    assert schema["properties"]["answer"]["enum"] == ["A", "B", "C", "D"]
    assert answer_schema(fact_task())["properties"]["verdict"]["enum"] == ["正确", "错误"]

    assert answer_error(mcq_task(), {"answer": " b "}) is None
    assert answer_error(mcq_task(), {"answer": "E"}) is not None
    assert answer_error(mcq_task(), {}) is not None
    assert answer_error(mcq_task(), "B") is not None
    assert answer_error(fact_task(), {"verdict": "正确 "}) is None
    assert answer_error(fact_task(), {"verdict": "对"}) is not None


def test_registry_always_has_submit_answer():
    registry = build_registry([], answer_schema=answer_schema(mcq_task()))
    assert [tool["function"]["name"] for tool in registry.specs()] == [SUBMIT_ANSWER]
    with pytest.raises(NotImplementedError):
        build_registry(["kg_lookup"], answer_schema=answer_schema(mcq_task()))
    with pytest.raises(ValueError):
        build_registry([SUBMIT_ANSWER], answer_schema=answer_schema(mcq_task()))


def test_write_and_load_roundtrip(tmp_path):
    tasks = [mcq_task("B", "a"), fact_task("错误", "b")]
    path = tmp_path / "eval" / "mixed.jsonl"
    write_tasks(path, tasks)
    assert [task.to_dict() for task in load_tasks(path)] == [task.to_dict() for task in tasks]


def test_sample_tasks_is_reproducible_and_sorted():
    tasks = [mcq_task("B", f"t{i:02d}") for i in range(20)]
    first = sample_tasks(tasks, 5, seed=0)
    assert [task.id for task in first] == [task.id for task in sample_tasks(tasks, 5, seed=0)]
    assert [task.id for task in first] == sorted(task.id for task in first)
    assert sample_tasks(tasks, 5, seed=1) != first
    assert sample_tasks(tasks, None, seed=0) == tasks
    assert sample_tasks(tasks, 50, seed=0) == tasks
