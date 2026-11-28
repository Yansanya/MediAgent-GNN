"""提示词，以及最终答案的格式约定。"""

from __future__ import annotations

from typing import Any

from mediagent_gnn.task import Task

ROLE = "你是一名医疗问诊辅助助手，负责回答医学问题。"

# 各任务类型里，submit_answer 中承载答案的参数名
ANSWER_KEYS = {"mcq": "answer", "fact_check": "verdict"}

# 有知识类工具时（系统②③）关于图谱的说明：图谱是什么、什么时候查、怎么和自己的知识配合
TOOL_GUIDANCE = (
    "你可以调用工具查阅一个医学知识图谱：国内常见疾病，每种疾病有症状、药品、并发症、检查项目"
    "和文字说明。信息来自医学网站，清单只截取了网页上的前几项，不完整，图谱里没有的内容不代表错误。\n"
    "- 题目涉及疾病、症状或药品时，先用图谱核对再作答。kg_disease 和 kg_screen 可以直接用题目里的"
    "说法（选项原文、病人的话），工具自己会对上图谱里的名称，不必先查名称；想确认图谱里有没有"
    "某个名称时才用 kg_search。同一步里可以同时调用多个工具，比如把几个选项各查一次。\n"
    "- 法规、制度、基础概念这类与图谱无关的题不必查。\n"
    "- 图谱用来核对和补充，不盲目优先：图谱支持时采纳；没提到时不代表错误，按你的医学知识判断；"
    "明确矛盾时仔细权衡，并在推理里说明图谱给了什么。比较几个选项、判断「首选」「最有帮助」"
    "这类问题时，不要因为图谱的清单里有没有某一项来取舍。\n"
    "- 没查到时可以换个说法再试一次。标着「语义相近」的结果名称不同，要自己判断是不是同一个东西。"
)

# 系统③比系统②多一个工具 gnn_rank，提示词也多这一段。系统②的提示词一个字不改，两次运行才比得了。
GNN_GUIDANCE = (
    "- 题目描述病人的症状、要判断可能是什么病时，调用 gnn_rank。它的结果分两段：前面是图谱明确记载了"
    "这些症状的疾病，顺序和 kg_screen 一样；后面 matched 为空的，是 GNN 按图谱结构推断出来的、图谱"
    "没有明确记载的候选，要结合题目里的其它信息判断。用了 gnn_rank 就不必再调 kg_screen。"
)


def system_prompt(has_tools: bool, *, gnn: bool = False) -> str:
    """系统提示词。有知识类工具时（系统②③）多一段使用图谱的说明，带 gnn_rank 时（系统③）再多一段；
    其余各系统完全相同。"""
    if not has_tools:
        guidance = "请依据你自己的医学知识作答。"
    else:
        guidance = TOOL_GUIDANCE + (f"\n{GNN_GUIDANCE}" if gnn else "")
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
