#!/usr/bin/env python3
"""检查一个模型后端是否可用：连通性与模型列表、对话、原生工具调用。

用法:
    uv run python -I scripts/check_backend.py --model gateway-deepseek

原生工具调用是 Agent 的前提：后两项不通过时，这个后端不能用来跑评测。输出里不含密钥。
"""

from __future__ import annotations

import argparse
import json

from mediagent_gnn.agent.core import FORCED_SUBMIT
from mediagent_gnn.agent.tools import SUBMIT_ANSWER, SUBMIT_DESCRIPTION, Tool, ToolRegistry
from mediagent_gnn.config import ConfigError, load_models
from mediagent_gnn.llm.client import LLMClient

ECHO_TOOL = Tool(
    name="echo",
    description="原样返回 text 参数。仅用于检查工具调用是否可用。",
    parameters={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
    handler=lambda arguments: {"text": arguments.get("text")},
)
SUBMIT_TOOL = Tool(
    name=SUBMIT_ANSWER,
    description=SUBMIT_DESCRIPTION,
    parameters={
        "type": "object",
        "properties": {"answer": {"type": "string"}, "reasoning": {"type": "string"}},
        "required": ["answer"],
    },
)


def report(ok: bool, name: str, detail: str) -> bool:
    print(f"[{'通过' if ok else '失败'}] {name}：{detail}", flush=True)
    return ok


def failure(name: str, exc: Exception) -> bool:
    return report(False, name, f"{type(exc).__name__}: {str(exc)[:300]}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="configs/models.toml 里的模型名")
    args = parser.parse_args()

    try:
        models = load_models()
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    if args.model not in models:
        raise SystemExit(f"没有名为 {args.model} 的模型配置，可选：{'、'.join(models)}")
    config = models[args.model]
    client = LLMClient(config)
    passed = []

    try:  # 1. 连通性与模型列表
        ids = client.list_models()
        present = config.model in ids
        detail = f"网关上有 {len(ids)} 个模型"
        passed.append(
            report(present, "模型列表", detail if present else f"{detail}，其中没有 {config.model}")
        )
    except Exception as exc:
        passed.append(failure("模型列表", exc))

    try:  # 2. 最简单的对话
        reply = client.chat([{"role": "user", "content": "请只回复两个字：收到"}])
        passed.append(
            report(
                bool(reply.content),
                "对话",
                f"耗时 {reply.latency_s:.2f}s，回复：{reply.content[:40]!r}",
            )
        )
    except Exception as exc:
        passed.append(failure("对话", exc))

    try:  # 3. 模型调用工具，工具结果回传后模型再提交答案
        registry = ToolRegistry([ECHO_TOOL, SUBMIT_TOOL])
        messages = [
            {
                "role": "system",
                "content": "你可以调用工具。完成推理后必须调用 submit_answer 提交最终答案。",
            },
            {
                "role": "user",
                "content": "请先调用 echo 工具，text 设为 hello；然后把工具返回的 text 原样作为 answer 调用 submit_answer 提交。",
            },
        ]
        called, outcome = [], "模型没有调用任何工具"
        for _ in range(4):
            reply = client.chat(messages, tools=registry.specs(), tool_choice="auto")
            if not reply.tool_calls:
                break
            messages.append(reply.assistant_message())
            called += [call.name for call in reply.tool_calls]
            if any(call.name == SUBMIT_ANSWER for call in reply.tool_calls):
                outcome = f"调用顺序 {' -> '.join(called)}"
                break
            for call in reply.tool_calls:
                result = registry.execute(ECHO_TOOL, call.arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        else:
            outcome = f"调用顺序 {' -> '.join(called)}，但步数用完也没有提交答案"
        passed.append(report("echo" in called and SUBMIT_ANSWER in called, "工具调用", outcome))
    except Exception as exc:
        passed.append(failure("工具调用", exc))

    try:  # 4. 强制提交：模型没有主动调用工具时的兜底
        reply = client.chat(
            [{"role": "user", "content": "1+1 等于几？请把数字作为 answer 提交。"}],
            tools=ToolRegistry([SUBMIT_TOOL]).specs(),
            tool_choice=FORCED_SUBMIT,
        )
        ok = any(call.name == SUBMIT_ANSWER for call in reply.tool_calls)
        passed.append(
            report(
                ok,
                "强制提交",
                "指定必须调用 submit_answer 时模型照做了" if ok else "模型没有调用 submit_answer",
            )
        )
    except Exception as exc:
        passed.append(failure("强制提交", exc))

    print(
        "结论：" + ("全部通过，可以用来跑评测" if all(passed) else "有项目未通过，不能用来跑评测")
    )
    return 0 if all(passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
