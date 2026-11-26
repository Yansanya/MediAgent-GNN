"""提示词，以及最终答案的格式约定。"""

from __future__ import annotations

from typing import Any

from mediagent_gnn.task import Task

ROLE = "你是一名医疗问诊辅助助手，负责回答医学问题。"

# 各任务类型里，submit_answer 中承载答案的参数名
ANSWER_KEYS = {"mcq": "answer", "fact_check": "verdict"}


def system_prompt(has_tools: bool) -> str:
    """系统提示词。有知识类工具时（系统②③）多一段使用工具的说明，其余各系统完全相同。"""
    if has_tools:
        guidance = (
            "你可以调用工具查阅资料。先想清楚需要哪些信息再调用；工具返回的内容是可靠的知识来源，"
            "应优先依据它作答。工具没有查到时，再依据你自己的知识作答，并在推理里说明。"
        )
    else:
        guidance = "请依据你自己的医学知识作答。"
    return f"{ROLE}\n{guidance}\n先完成推理，再调用 submit_answer 提交最终答案，并把简要推理写进 reasoning 参数。"


def user_message(task: Task) -> str:
    """把一道评测题写成给模型看的用户消息。"""
    if task.task_type == "mcq":
        lines = ["请回答下面这道单项选择题，只有一个正确选项。", "", task.input["question"], ""]
        lines += [f"{letter}. {text}" for letter, text in sorted(task.input["options"].items())]
        return "\n".join(lines)
    if task.task_type == "fact_check":
        lines = ["请判断下面这条医学说法是否正确。"]
        if task.input.get("topic"):
            lines += ["", f"话题：{task.input['topic']}"]
        return "\n".join([*lines, "", f"说法：{task.input['statement']}"])
    raise ValueError(f"不支持的任务类型：{task.task_type}")


def answer_schema(task: Task) -> dict:
    """submit_answer 的参数格式，随任务类型而定。"""
    reasoning = {"type": "string", "description": "简要的推理过程"}
    if task.task_type == "mcq":
        properties: dict[str, Any] = {
            "answer": {
                "type": "string",
                "enum": sorted(task.input["options"]),
                "description": "正确选项的字母",
            },
            "reasoning": reasoning,
        }
    elif task.task_type == "fact_check":
        properties = {
            "verdict": {
                "type": "string",
                "enum": ["正确", "错误"],
                "description": "这条说法是否正确",
            },
            "reasoning": reasoning,
        }
    else:
        raise ValueError(f"不支持的任务类型：{task.task_type}")
    return {
        "type": "object",
        "properties": properties,
        "required": [ANSWER_KEYS[task.task_type]],
    }


def _normalize(task: Task, value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip()
        return value.upper() if task.task_type == "mcq" else value
    return value


def answer_error(task: Task, answer: Any) -> str | None:
    """提交的答案是否合法；不合法时返回原因。"""
    key = ANSWER_KEYS[task.task_type]
    value = _normalize(task, answer.get(key)) if isinstance(answer, dict) else None
    if task.task_type == "mcq":
        if value in task.input["options"]:
            return None
        return f"answer 必须是 {'/'.join(sorted(task.input['options']))} 中的一个字母"
    if value in ("正确", "错误"):
        return None
    return "verdict 必须是「正确」或「错误」"


def normalize_answer(task: Task, answer: dict) -> dict:
    """保存到轨迹里的答案：只留答案和推理，答案的写法统一。"""
    key = ANSWER_KEYS[task.task_type]
    return {key: _normalize(task, answer.get(key)), "reasoning": str(answer.get("reasoning", ""))}
