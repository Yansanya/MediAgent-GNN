"""工具注册表：把 Python 函数变成接口原生的 tools 定义，并负责执行。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

SUBMIT_ANSWER = "submit_answer"
SUBMIT_DESCRIPTION = "提交最终答案。完成推理后调用它，并把简要推理写进 reasoning 参数。"


@dataclass(frozen=True)
class Tool:
    """一个模型可以调用的工具。

    handler 为 None 表示这个工具不由注册表执行，而是由 Agent 循环自己处理（submit_answer）。
    """

    name: str
    description: str
    parameters: dict  # 参数的 JSON Schema，type 为 object
    handler: Callable[[dict], Any] | None = None


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("工具名重复")

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[dict]:
        """接口 tools 参数的格式。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    def execute(self, tool: Tool, arguments: dict) -> Any:
        if tool.handler is None:
            raise ValueError(f"工具 {tool.name} 不由注册表执行")
        return tool.handler(arguments)


# 知识类工具的构造函数，按工具名登记。图谱工具和 GNN 工具在后续阶段加入这里。
TOOL_FACTORIES: dict[str, Callable[[], Tool]] = {}


def build_registry(tools: list[str | Tool], *, answer_schema: dict) -> ToolRegistry:
    """组装一道题的工具注册表。

    submit_answer 所有系统都带，不用传。其余工具可以是现成的 Tool 对象（需要绑定数据的工具，
    比如加载了图谱的检索工具，由调用方构造好传进来），也可以是已在 TOOL_FACTORIES 登记的工具名。
    """
    built = [Tool(SUBMIT_ANSWER, SUBMIT_DESCRIPTION, answer_schema)]
    for item in tools:
        if isinstance(item, Tool):
            tool = item
        elif item == SUBMIT_ANSWER:
            raise ValueError(f"{SUBMIT_ANSWER} 不用配置，所有系统都会带上")
        elif (factory := TOOL_FACTORIES.get(item)) is None:
            raise NotImplementedError(f"工具 {item} 还没有实现，无法运行这个系统")
        else:
            tool = factory()
        built.append(tool)
    return ToolRegistry(built)
