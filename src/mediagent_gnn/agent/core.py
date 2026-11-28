"""Agent 循环：模型通过原生工具调用获取信息，并通过 submit_answer 提交最终答案。"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mediagent_gnn.agent.prompts import answer_error, normalize_answer, user_message
from mediagent_gnn.agent.tools import SUBMIT_ANSWER, ToolRegistry
from mediagent_gnn.llm.client import LLMClient, Reply
from mediagent_gnn.task import Task

FORCED_SUBMIT = {"type": "function", "function": {"name": SUBMIT_ANSWER}}
NUDGE = "请调用 submit_answer 提交最终答案。"
WITHHELD_NOTE = "这道题查到的内容已经够多了，这次调用没有返回内容。请依据已有信息作答。"
SKIPPED_NOTE = "答案需要先修正，这次调用没有执行。"
USAGE_KEYS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_prompt_tokens")

SUBMITTED, REJECTED, CONTINUE = "submitted", "rejected", "continue"


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 8  # 每道题最多调用多少次模型
    nudges: int = 1  # 模型没有调用任何工具时，最多提醒几次
    tool_char_limit: int = 12_000  # 每道题累计发给模型的工具返回最多多少字符，0 表示不限制


class Agent:
    """registry_factory 为每道题生成工具注册表（submit_answer 的参数格式随任务而定）。

    reflection 是可选的反思校验函数：在模型提交答案之后调用，传入 (task, 草稿答案)，
    可以返回 {"note": ..., "answer": 修改后的答案}；返回的 answer 合法时取代草稿。
    """

    def __init__(
        self,
        client: LLMClient,
        registry_factory: Callable[[Task], ToolRegistry],
        config: AgentConfig | None = None,
        reflection: Callable[[Task, dict], dict | None] | None = None,
    ):
        self.client = client
        self.registry_factory = registry_factory
        self.config = config or AgentConfig()
        self.reflection = reflection

    def run(self, task: Task, system_prompt: str) -> dict:
        """回答一道题，返回这道题的完整轨迹。"""
        registry = self.registry_factory(task)
        specs = registry.specs()
        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message(task)},
        ]
        trajectory: dict[str, Any] = {
            "task_id": task.id,
            "steps": [],
            "answer": None,
            "rejections": [],  # 每次被驳回的提交的原因
            "answer_error": None,  # 最终没能提交时，最后一次被驳回的原因
            "unsubmitted": False,
            "error": None,
            "reflection": None,
            "tool_chars": 0,  # 实际发给模型的工具返回一共多少字符
            "tool_results_withheld": 0,  # 因为超过上限没有发给模型的返回有几个
        }
        budget = {
            "left": self.config.tool_char_limit
        }  # Agent 被多个线程共用，每道题的余额不能存在 self 上
        started = time.monotonic()
        nudges_left = self.config.nudges
        force_submit = False
        try:
            for step in range(self.config.max_steps):
                # 用完提醒次数、答案被驳回、或已到最后一步时，强制模型调用 submit_answer
                forced = force_submit or step == self.config.max_steps - 1
                reply = self.client.chat(
                    messages, tools=specs, tool_choice=FORCED_SUBMIT if forced else "auto"
                )
                record = self._record(reply, forced)
                trajectory["steps"].append(record)
                if not reply.tool_calls:
                    if forced:  # 强制提交时模型仍不调用工具，再问同样的请求也不会有结果
                        break
                    nudges_left -= 1
                    if nudges_left >= 0:
                        messages += [reply.assistant_message(), {"role": "user", "content": NUDGE}]
                    else:
                        force_submit = True
                    continue
                messages.append(reply.assistant_message())
                status = self._handle_calls(
                    task, registry, reply.tool_calls, record, trajectory, messages, budget
                )
                if status == SUBMITTED:
                    break
                force_submit = status == REJECTED
        except Exception as exc:  # 单道题出错不应中断整批评测，记下来继续
            trajectory["error"] = f"{type(exc).__name__}: {exc}"
        self._finish(task, trajectory, time.monotonic() - started)
        return trajectory

    def _record(self, reply: Reply, forced: bool) -> dict:
        return {
            "content": reply.content,
            "reasoning": reply.reasoning,
            "tool_calls": [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in reply.tool_calls
            ],
            "finish_reason": reply.finish_reason,
            "usage": reply.usage,
            "latency_s": reply.latency_s,
            "cached": reply.cached,
            "forced": forced,
            "tool_results": [],
        }

    def _handle_calls(
        self,
        task: Task,
        registry: ToolRegistry,
        calls: list,
        record: dict,
        trajectory: dict,
        messages: list[dict],
        budget: dict,
    ) -> str:
        """执行这一步里的各个工具调用，把观察结果追加到消息列表。

        budget["left"] 是这道题还能发给模型多少字符的工具返回。用完之后的返回不再发给模型，
        但照样完整地记进轨迹。
        """
        for index, call in enumerate(calls):
            entry = {"id": call.id, "name": call.name, "arguments": call.arguments}
            record["tool_results"].append(entry)
            if call.name == SUBMIT_ANSWER:
                if (error := answer_error(task, call.arguments)) is None:
                    trajectory["answer"] = normalize_answer(task, call.arguments)
                    return SUBMITTED
                trajectory["rejections"].append(error)
                entry["result"] = {"rejected": error}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": f"提交的答案不合法：{error}。请修正后重新调用 submit_answer。",
                    }
                )
                # 同一步里排在后面的调用也得有个应答，否则下一轮请求里会有没应答的工具调用
                self._skip_rest(calls[index + 1 :], record, messages)
                return REJECTED
            entry["result"] = self._execute(registry, call.name, call.arguments)
            content = json.dumps(entry["result"], ensure_ascii=False)
            if budget["left"] and len(content) > budget["left"]:
                entry["withheld"] = True
                trajectory["tool_results_withheld"] += 1
                content = json.dumps({"note": WITHHELD_NOTE}, ensure_ascii=False)
            else:
                budget["left"] -= len(content)
                trajectory["tool_chars"] += len(content)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        return CONTINUE

    @staticmethod
    def _skip_rest(calls: list, record: dict, messages: list[dict]) -> None:
        for call in calls:
            record["tool_results"].append(
                {"id": call.id, "name": call.name, "arguments": call.arguments, "skipped": True}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps({"note": SKIPPED_NOTE}, ensure_ascii=False),
                }
            )

    def _execute(self, registry: ToolRegistry, name: str, arguments: dict) -> Any:
        """运行一个知识类工具；出错时把错误信息当作观察结果交还模型。"""
        if (tool := registry.get(name)) is None:
            return {"error": f"没有名为 {name} 的工具"}
        try:
            return registry.execute(tool, arguments)
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _finish(self, task: Task, trajectory: dict, elapsed: float) -> None:
        trajectory["unsubmitted"] = trajectory["answer"] is None
        if trajectory["unsubmitted"] and trajectory["rejections"]:
            trajectory["answer_error"] = trajectory["rejections"][-1]
        trajectory["llm_calls"] = len(trajectory["steps"])
        trajectory["latency_s"] = round(elapsed, 4)
        trajectory["usage"] = {
            key: sum(step["usage"].get(key, 0) for step in trajectory["steps"])
            for key in USAGE_KEYS
        }
        counts = Counter(
            call["name"]
            for step in trajectory["steps"]
            for call in step["tool_calls"]
            if call["name"] != SUBMIT_ANSWER
        )
        trajectory["tool_calls"] = dict(sorted(counts.items()))
        if self.reflection is not None and trajectory["answer"] is not None:
            self._reflect(task, trajectory)

    def _reflect(self, task: Task, trajectory: dict) -> None:
        draft = trajectory["answer"]
        review = self.reflection(task, dict(draft))
        if review is None:
            return
        final = draft
        if isinstance(review.get("answer"), dict) and answer_error(task, review["answer"]) is None:
            final = normalize_answer(task, review["answer"])
        trajectory["reflection"] = {"draft": draft, "final": final, **review}
        trajectory["answer"] = final
