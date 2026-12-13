"""从完整题干中抽取可回查的症状原文片段。"""

from __future__ import annotations

from dataclasses import dataclass


SYSTEM_PROMPT = """你是医疗文本信息抽取器，不负责诊断。
从用户给出的单段题干中，抽取患者已经出现的阳性症状、体征和异常检查结果。
每一项必须是题干中连续出现的原文片段，不得改写、概括、补充或推断。
不要抽取疾病名称、人口学信息、持续时间、治疗、既往史、问题要求，以及被否认或明确不存在的表现。
没有符合条件的片段时提交空数组。只调用指定函数提交结果。"""

SUBMIT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_symptoms",
        "description": "提交题干中逐字出现的阳性症状、体征和异常检查原文片段",
        "parameters": {
            "type": "object",
            "properties": {
                "symptoms": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "按题干出现顺序排列的原文片段；没有则为空数组",
                }
            },
            "required": ["symptoms"],
            "additionalProperties": False,
        },
    },
}
FORCED_SUBMIT = {"type": "function", "function": {"name": "submit_symptoms"}}


@dataclass(frozen=True)
class ExtractionRecord:
    phrases: tuple[str, ...]
    rejected: tuple[str, ...]
    usage: dict[str, int]
    latency_s: float
    cached: bool
    raw_arguments: str


class SymptomExtractor:
    """用现有 LLMClient 做一次强制结构化抽取，并执行原文约束。"""

    def __init__(self, client) -> None:
        self.client = client

    def extract(self, text: str) -> ExtractionRecord:
        source = str(text or "").strip()
        if not source:
            return ExtractionRecord((), (), {}, 0.0, False, "{}")
        reply = self.client.chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": source},
            ],
            tools=[SUBMIT_TOOL],
            tool_choice=FORCED_SUBMIT,
        )
        calls = [call for call in reply.tool_calls if call.name == "submit_symptoms"]
        if len(calls) != 1:
            raise ValueError("症状抽取器没有返回唯一的 submit_symptoms 工具调用")
        call = calls[0]
        values = call.arguments.get("symptoms")
        if not isinstance(values, list):
            raise ValueError("submit_symptoms.symptoms 必须是字符串数组")

        phrases: list[str] = []
        rejected: list[str] = []
        seen: set[str] = set()
        rejected_seen: set[str] = set()
        for value in values:
            phrase = value.strip() if isinstance(value, str) else ""
            if not phrase or phrase in seen:
                continue
            if phrase not in source:
                if phrase not in rejected_seen:
                    rejected.append(phrase)
                    rejected_seen.add(phrase)
                continue
            phrases.append(phrase)
            seen.add(phrase)
        return ExtractionRecord(
            phrases=tuple(phrases),
            rejected=tuple(rejected),
            usage=dict(reply.usage),
            latency_s=reply.latency_s,
            cached=reply.cached,
            raw_arguments=call.raw_arguments,
        )
