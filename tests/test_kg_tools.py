"""图谱工具：参数格式、返回内容、异常参数。用 test_kg_index 里的小图谱。"""

from __future__ import annotations

import json

import pytest
from fakes import mcq_task, write_fake_gnn
from test_kg_index import graph_with_semantic_layer, tiny_graph

from mediagent_gnn.agent.kg_tools import BUILDERS, RANK_SPEC, make_kg_tools
from mediagent_gnn.agent.prompts import answer_schema
from mediagent_gnn.agent.tools import SUBMIT_ANSWER, build_registry
from mediagent_gnn.gnn.rank import GnnRanker

NAMES = ["kg_search", "kg_disease", "kg_screen"]


def call(tools: dict, name: str, arguments) -> dict:
    """调用一个工具，并确认返回能原样变成 JSON（Agent 循环就是这么发给模型的）。"""
    return json.loads(json.dumps(tools[name].handler(arguments), ensure_ascii=False))


@pytest.fixture(scope="module")
def tools() -> dict:
    return {tool.name: tool for tool in make_kg_tools(tiny_graph(), NAMES)}


def test_make_kg_tools_follows_the_configured_order_and_knows_only_its_own_tools():
    tools = make_kg_tools(tiny_graph(), NAMES)
    assert [tool.name for tool in tools] == NAMES
    assert sorted(BUILDERS) == sorted(NAMES)
    with pytest.raises(NotImplementedError, match="gnn_rank"):
        make_kg_tools(tiny_graph(), ["kg_search", "gnn_rank"])


def test_tool_definitions_tell_the_model_what_to_pass():
    tools = make_kg_tools(tiny_graph(), NAMES)
    search, disease, screen = tools
    assert search.parameters["required"] == ["query"]
    assert search.parameters["properties"]["types"]["items"]["enum"] == ["疾病", "症状", "药品"]
    assert disease.parameters["required"] == ["disease"]
    assert disease.parameters["properties"]["detail"]["enum"] == ["简略", "详细"]
    assert screen.parameters["required"] == ["symptoms"]
    assert screen.parameters["properties"]["symptoms"]["items"] == {"type": "string"}
    for tool in tools:
        assert "图谱" in tool.description


def test_registry_puts_submit_answer_first():
    registry = build_registry(
        make_kg_tools(tiny_graph(), NAMES), answer_schema=answer_schema(mcq_task())
    )
    assert [spec["function"]["name"] for spec in registry.specs()] == [SUBMIT_ANSWER, *NAMES]


def test_search_says_how_each_match_was_found(tools):
    assert call(tools, "kg_search", {"query": "拉肚子"}) == {
        "matches": [{"name": "腹泻", "type": "症状", "matched_by": "口语说法", "n_diseases": 0}],
    }
    assert call(tools, "kg_search", {"query": "阿莫西林胶囊", "types": ["药品"]})["matches"] == [
        {"name": "阿莫西林", "type": "药品", "matched_by": "别名"}
    ]
    assert call(tools, "kg_search", {"query": "骨筋膜室综合症"})["matches"] == [
        {"name": "骨筋膜室综合征", "type": "疾病", "matched_by": "模糊", "similarity": 0.857}
    ]
    assert "名称并不完全相同" in call(tools, "kg_search", {"query": "骨筋膜室综合症"})["note"]


def test_search_is_honest_when_nothing_matches(tools):
    missing = call(tools, "kg_search", {"query": "医院感染报告时限"})
    assert missing == {"matches": [], "note": missing["note"]}
    assert "图谱里没有找到" in missing["note"] and "查不到不代表不存在" in missing["note"]
    assert call(tools, "kg_search", {"query": "咳嗽", "types": ["疾病"]})["matches"] == []


def test_search_limits_and_bad_arguments(tools):
    assert len(call(tools, "kg_search", {"query": "没劲"})["matches"]) == 2
    assert len(call(tools, "kg_search", {"query": "没劲", "limit": 1})["matches"]) == 1
    assert call(tools, "kg_search", {}) == {"error": "请给出要查找的名称（query 参数）"}
    assert "error" in call(tools, "kg_search", {"query": 42})
    assert "error" in call(tools, "kg_search", {"query": "   "})
    # 类型和条数不对时按默认处理，不报错
    assert call(tools, "kg_search", {"query": "咳嗽", "types": "症状", "limit": -5})["matches"]


def test_disease_lookup(tools):
    record = call(tools, "kg_disease", {"disease": "百日咳"})
    assert record["disease"] == "百日咳" and record["matched_by"] == "规范名"
    assert "cause" not in record
    assert call(tools, "kg_disease", {"disease": "百日咳", "detail": "详细"})["cause"] == "原因"
    assert "cause" not in call(tools, "kg_disease", {"disease": "百日咳", "detail": "随便写的"})
    missing = call(tools, "kg_disease", {"disease": "不存在的病"})
    assert missing["error"] == "图谱里没有找到名为「不存在的病」的疾病"
    assert "note" in missing
    assert call(tools, "kg_disease", {}) == {"error": "请给出疾病名称（disease 参数）"}
    assert "error" in call(tools, "kg_disease", {"disease": ["百日咳"]})


def test_disease_lookup_offers_semantic_matches_as_candidates_only():
    tools = {tool.name: tool for tool in make_kg_tools(graph_with_semantic_layer(), NAMES)}
    result = call(tools, "kg_disease", {"disease": "心室扑动"})
    assert result["candidates"] == [
        {"name": "心室颤动", "type": "疾病", "matched_by": "语义相近", "similarity": 1.0}
    ]
    assert "symptoms" not in result and "请用它的名称再查一次" in result["note"]
    assert call(tools, "kg_disease", {"disease": "心室颤动"})["disease"] == "心室颤动"


def test_screen(tools):
    result = call(tools, "kg_screen", {"symptoms": ["肚子疼", "拉稀"]})
    assert result["symptoms"] == [
        {"query": "肚子疼", "matched": ["腹痛"], "matched_by": "口语说法"}
    ]
    assert result["unmatched"] == ["拉稀"]
    assert [item["disease"] for item in result["candidates"]] == [
        "急性阑尾炎",
        "慢性阑尾炎",
        "阑尾炎",
    ]
    assert len(call(tools, "kg_screen", {"symptoms": ["肚子疼"], "limit": 2})["candidates"]) == 2
    assert call(tools, "kg_screen", {"symptoms": "咳嗽"})["candidates"]  # 只传一个字符串也行
    assert "note" in call(tools, "kg_screen", {"symptoms": ["医院感染报告时限"]})
    for bad in ({}, {"symptoms": []}, {"symptoms": [1, 2]}, {"symptoms": None}):
        assert "error" in call(tools, "kg_screen", bad)


def test_rank_tool_needs_a_trained_model(tmp_path):
    write_fake_gnn(tmp_path)
    ranker = GnnRanker(tmp_path)
    tools = make_kg_tools(tiny_graph(), ["kg_screen", "gnn_rank"], ranker=ranker)
    assert [tool.name for tool in tools] == ["kg_screen", "gnn_rank"]
    rank = tools[1]
    assert rank.parameters == RANK_SPEC and "GNN" in rank.description and "图谱" in rank.description
    result = call({rank.name: rank}, "gnn_rank", {"symptoms": ["肚子疼"], "limit": 4})
    # 对上的按 kg_screen 的顺序；推断的两种不占 limit
    assert [(item["disease"], item["matched"]) for item in result["candidates"]] == [
        ("急性阑尾炎", ["腹痛"]),
        ("慢性阑尾炎", ["腹痛"]),
        ("阑尾炎", ["腹痛"]),
        ("肺炎", []),
        ("贫血", []),
    ]
    assert result["n_matched"] == 3 and "不是诊断" in result["note"]
    alone = call({rank.name: rank}, "gnn_rank", {"symptoms": "肚子疼"})["candidates"]
    assert len(alone) == 5 and alone[0]["disease"] == "急性阑尾炎"
    for bad in ({}, {"symptoms": []}, {"symptoms": [1, 2]}, {"symptoms": None}):
        assert "error" in call({rank.name: rank}, "gnn_rank", bad)
