"""Agent 可以调用的图谱工具：查名称、查疾病、按症状筛查。

每个工具的返回都是 JSON 能表示的数据，长度自己控制：Agent 循环把返回原样发给模型。
参数用防御式取值：模型传来的参数不经过校验，缺了或类型不对时返回一句说明，不抛异常。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mediagent_gnn.agent.tools import Tool
from mediagent_gnn.kg_index import (
    FUZZY_NOTE,
    NOT_FOUND_NOTE,
    SEARCH_TYPES,
    SEMANTIC_NOTE,
    TYPE_LABELS,
    KnowledgeGraph,
)

LABEL_TYPES = {label: entity_type for entity_type, label in TYPE_LABELS.items()}
DEFAULT_LIMIT = 5
MAX_LIMIT = 10
WITHHELD_NOTE = "这道题查到的内容已经够多了，这次调用没有返回内容。请依据已有信息作答。"

SEARCH_SPEC = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "要查找的名称或说法"},
        "types": {
            "type": "array",
            "items": {"type": "string", "enum": ["疾病", "症状", "药品"]},
            "description": "只要哪几类实体；不写就三类都查",
        },
        "limit": {"type": "integer", "description": f"最多返回几个，默认 {DEFAULT_LIMIT}"},
    },
    "required": ["query"],
}
DISEASE_SPEC = {
    "type": "object",
    "properties": {
        "disease": {"type": "string", "description": "疾病名称，直接用题目里的说法即可"},
        "detail": {
            "type": "string",
            "enum": ["简略", "详细"],
            "description": "简略（默认）给出症状、药品等清单和简介的开头；只有要核对病因或预防时才用详细",
        },
    },
    "required": ["disease"],
}
SCREEN_SPEC = {
    "type": "object",
    "properties": {
        "symptoms": {
            "type": "array",
            "items": {"type": "string"},
            "description": "病人的症状说法，口语也可以",
        },
        "limit": {"type": "integer", "description": f"最多返回几个候选疾病，默认 {DEFAULT_LIMIT}"},
    },
    "required": ["symptoms"],
}

SEARCH_DESCRIPTION = (
    "按名称在医学知识图谱里查找疾病、症状、药品。支持别名、口语说法和说法里带着的图谱名称。"
    "查到的名称可以用在其它图谱工具里。"
)
DISEASE_DESCRIPTION = (
    "查询一种疾病在图谱里的信息：科室、症状、常用药品、好评药品、并发症、检查项目、治疗方式、"
    "治愈率、病程等。"
)
SCREEN_DESCRIPTION = (
    "根据一组症状筛查可能的疾病，按命中的症状排序。症状可以直接用病人的话。"
    "候选只是图谱里的匹配结果，不是诊断。"
)
RANK_SPEC = {
    "type": "object",
    "properties": {
        "symptoms": {
            "type": "array",
            "items": {"type": "string"},
            "description": "病人的症状说法，口语也可以",
        },
        "limit": {"type": "integer", "description": f"最多返回几个候选疾病，默认 {DEFAULT_LIMIT}"},
    },
    "required": ["symptoms"],
}
RANK_DESCRIPTION = (
    "根据一组症状给候选疾病排序。前面是图谱明确记载了这些症状的疾病，顺序和 kg_screen 一样；"
    "后面是 GNN（图神经网络）按图谱结构推断出来的、图谱没有明确记载的候选，matched 为空。"
    "症状可以直接用病人的话。候选只是筛查结果，不是诊断。"
)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _limit(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return min(value, MAX_LIMIT)
    return DEFAULT_LIMIT


def _types(value: Any) -> tuple[str, ...]:
    if isinstance(value, list):
        wanted = tuple(LABEL_TYPES[item] for item in value if item in LABEL_TYPES)
        if wanted:
            return wanted
    return SEARCH_TYPES


def _symptoms(arguments: dict) -> list[str]:
    """symptoms 参数：字符串数组；只传了一个字符串时当作只有一个说法。"""
    value = arguments.get("symptoms")
    items = [_text(item) for item in (value if isinstance(value, list) else [value])]
    return [item for item in items if item]


def _search(graph: KnowledgeGraph):
    def handler(arguments: dict) -> dict:
        query = _text(arguments.get("query"))
        if not query:
            return {"error": "请给出要查找的名称（query 参数）"}
        matches = graph.find(
            query, _types(arguments.get("types")), limit=_limit(arguments.get("limit"))
        )
        result: dict = {"matches": [graph.entry(match) for match in matches]}
        kinds = {match.kind for match in matches}
        if not matches:
            result["note"] = NOT_FOUND_NOTE
        elif "semantic" in kinds:
            result["note"] = SEMANTIC_NOTE
        elif "fuzzy" in kinds:
            result["note"] = FUZZY_NOTE
        return result

    return handler


def _disease(graph: KnowledgeGraph):
    def handler(arguments: dict) -> dict:
        name = _text(arguments.get("disease"))
        if not name:
            return {"error": "请给出疾病名称（disease 参数）"}
        detail = "full" if arguments.get("detail") == "详细" else "brief"
        return graph.disease(name, detail=detail)

    return handler


def _screen(graph: KnowledgeGraph):
    def handler(arguments: dict) -> dict:
        symptoms = _symptoms(arguments)
        if not symptoms:
            return {"error": "请给出一组症状说法（symptoms 参数，字符串数组）"}
        return graph.screen(symptoms, limit=_limit(arguments.get("limit")))

    return handler


def _rank(graph: KnowledgeGraph, ranker):
    def handler(arguments: dict) -> dict:
        symptoms = _symptoms(arguments)
        if not symptoms:
            return {"error": "请给出一组症状说法（symptoms 参数，字符串数组）"}
        return ranker.rank(graph, symptoms, limit=_limit(arguments.get("limit")))

    return handler


BUILDERS = {
    "kg_search": lambda graph: Tool("kg_search", SEARCH_DESCRIPTION, SEARCH_SPEC, _search(graph)),
    "kg_disease": lambda graph: Tool(
        "kg_disease", DISEASE_DESCRIPTION, DISEASE_SPEC, _disease(graph)
    ),
    "kg_screen": lambda graph: Tool("kg_screen", SCREEN_DESCRIPTION, SCREEN_SPEC, _screen(graph)),
}
RANK_TOOL = "gnn_rank"


def make_kg_tools(
    graph: KnowledgeGraph, names: Sequence[str], *, ranker=None
) -> list[Tool]:
    """按配置里的工具名造出绑定了图谱的工具，顺序和配置一致。没有实现的工具名在这里报错。

    gnn_rank 要有一个训练好的 GNN 排序器（gnn.rank.GnnRanker）；没有给它时报"还没有实现"。
    """
    tools = []
    for name in names:
        if name == RANK_TOOL:
            if ranker is None:
                raise NotImplementedError(f"工具 {name} 还没有实现：没有训练好的 GNN 模型")
            tools.append(Tool(RANK_TOOL, RANK_DESCRIPTION, RANK_SPEC, _rank(graph, ranker)))
        elif (builder := BUILDERS.get(name)) is None:
            raise NotImplementedError(f"工具 {name} 还没有实现")
        else:
            tools.append(builder(graph))
    return tools
