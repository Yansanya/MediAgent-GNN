"""测试用的假 LLM 客户端和造数据的辅助函数。"""

from __future__ import annotations

import copy
import json

from mediagent_gnn.llm.client import Reply, ToolCall
from mediagent_gnn.task import Task

USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "reasoning_tokens": 0,
    "cached_prompt_tokens": 0,
}


def text_reply(content: str) -> Reply:
    return Reply(
        content=content, reasoning="", tool_calls=[], finish_reason="stop", usage=dict(USAGE)
    )


def call_reply(*calls: tuple[str, dict], reasoning: str = "") -> Reply:
    tool_calls = [
        ToolCall(
            id=f"call_{index}",
            name=name,
            arguments=arguments,
            raw_arguments=json.dumps(arguments, ensure_ascii=False),
        )
        for index, (name, arguments) in enumerate(calls, 1)
    ]
    return Reply(
        content="",
        reasoning=reasoning,
        tool_calls=tool_calls,
        finish_reason="tool_calls",
        usage=dict(USAGE),
    )


class FakeClient:
    """按顺序返回预设回复，并记下每次请求的内容。"""

    def __init__(self, *replies: Reply):
        self._replies = list(replies)
        self.requests: list[dict] = []

    def chat(self, messages, *, tools=None, tool_choice=None) -> Reply:
        self.requests.append(
            {"messages": copy.deepcopy(messages), "tools": tools, "tool_choice": tool_choice}
        )
        if not self._replies:
            raise RuntimeError("假客户端没有预设的回复了")
        return self._replies.pop(0)


def mcq_task(answer_key: str = "B", task_id: str = "medqa_mcq/test/0000") -> Task:
    return Task(
        id=task_id,
        dataset="medqa_mcq",
        task_type="mcq",
        input={"question": "测试题干", "options": {"A": "甲", "B": "乙", "C": "丙", "D": "丁"}},
        gold={"answer_key": answer_key, "answer_text": "乙"},
        meta={"question_type": "诊断", "case_question": False, "subsets": []},
    )


def fact_task(verdict: str = "正确", task_id: str = "fact_check/train/00000/A") -> Task:
    return Task(
        id=task_id,
        dataset="fact_check",
        task_type="fact_check",
        input={"topic": "话题", "statement": "一条说法"},
        gold={"verdict": verdict},
        meta={"clinical": True, "kg_related": True, "source": "pos_keyed"},
    )


def write_fake_gnn(directory) -> None:
    """在目录里放一个假的 GNN 模型：几种疾病和一个症状的三维向量，够 gnn_rank 用。
    「腹痛」和「急性阑尾炎」方向相同；图谱没对上的疾病里，「肺炎」和「贫血」与它比较相近，
    所以 gnn_rank 推断的两个候选是这两种。"""
    import numpy as np

    from mediagent_gnn.gnn.rank import save_embeddings

    vectors = {
        "Disease:急性阑尾炎": [1.0, 0.0, 0.0],
        "Disease:慢性阑尾炎": [0.6, 0.8, 0.0],
        "Disease:阑尾炎": [0.0, 1.0, 0.0],
        "Disease:肺炎": [0.8, 0.0, 0.6],
        "Symptom:腹痛": [1.0, 0.0, 0.0],
    }
    vectors["Disease:贫血"] = [0.6, 0.0, 0.8]
    ids = sorted(vectors)
    directory.mkdir(parents=True, exist_ok=True)
    save_embeddings(
        directory / "embeddings.npz",
        ids,
        np.array([vectors[entity] for entity in ids], dtype=np.float32),
        {"format": 1},
    )
    (directory / "config.json").write_text(json.dumps({"name": "fake", "label": "假模型"}), "utf-8")


def echo_tool():
    from mediagent_gnn.agent.tools import Tool

    return Tool(
        name="echo",
        description="原样返回 text",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        handler=lambda arguments: {"text": arguments["text"]},
    )


def make_agent(client, tools=(), reflection=None, **config):
    """用给定的客户端搭一个 Agent；config 是 AgentConfig 的字段。"""
    from mediagent_gnn.agent.core import Agent, AgentConfig
    from mediagent_gnn.agent.prompts import answer_schema
    from mediagent_gnn.agent.tools import build_registry

    def registry_factory(task: Task):
        return build_registry(list(tools), answer_schema=answer_schema(task))

    return Agent(client, registry_factory, config=AgentConfig(**config), reflection=reflection)
