"""图谱索引：名称怎么对到节点、疾病详情、按症状筛查。用一个小图谱，不依赖真实数据。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from mediagent_gnn.kg_index import (
    KnowledgeGraph,
    Match,
    clip,
    contrasting,
    levenshtein,
    qualifiers,
    spelling_variant,
)


def node(entity_type: str, name: str, **extra) -> dict:
    key = name
    return {
        "id": f"{entity_type}:{key}",
        "type": entity_type,
        "name": name,
        "aliases": [],
        "flags": [],
        **extra,
    }


DESC = "百日咳是由百日咳杆菌所致的急性呼吸道传染病。" * 10
NODES = [
    node(
        "Disease",
        "百日咳",
        attrs={
            "category": ["疾病百科", "儿科", "小儿内科"],
            "desc": DESC,
            "cause": "原因",
            "prevent": "  ",
            "cure_lasttime": "1-2个月",
        },
    ),
    node("Disease", "肺炎"),
    node("Disease", "急性阑尾炎"),
    node("Disease", "慢性阑尾炎"),
    node("Disease", "阑尾炎"),
    node("Disease", "心室颤动"),
    node("Disease", "心房颤动"),
    node("Disease", "骨筋膜室综合征"),
    node("Disease", "甲状腺功能亢进"),
    node("Disease", "支原体肺炎"),
    node("Disease", "腰间盘突出"),
    node("Disease", "药品很多"),
    node("Drug", "甲药"),
    node("Drug", "乙药"),
    node("Drug", "丙药"),
    node("Drug", "丁药"),
    node("Disease", "贫血"),
    node("Symptom", "咳嗽"),
    node("Symptom", "发烧"),
    node("Symptom", "腹痛"),
    node("Symptom", "腹泻"),
    node("Symptom", "乏力"),
    node("Symptom", "无力"),
    node("Symptom", "发热伴寒战", flags=["compound"]),
    node("Drug", "阿莫西林", aliases=["阿莫西林胶囊", "阿莫西林片"]),
    node("Department", "儿科"),
]
EDGES = [
    ("Disease:百日咳", "has_symptom", "Symptom:咳嗽"),
    ("Disease:百日咳", "has_symptom", "Symptom:发热伴寒战"),
    ("Disease:百日咳", "has_symptom_part", "Symptom:发烧"),
    ("Disease:肺炎", "has_symptom", "Symptom:咳嗽"),
    ("Disease:肺炎", "has_symptom", "Symptom:发烧"),
    ("Disease:急性阑尾炎", "has_symptom", "Symptom:腹痛"),
    ("Disease:慢性阑尾炎", "has_symptom", "Symptom:腹痛"),
    ("Disease:阑尾炎", "has_symptom", "Symptom:腹痛"),
    ("Disease:贫血", "has_symptom", "Symptom:乏力"),
    ("Disease:贫血", "has_symptom", "Symptom:无力"),
    ("Disease:百日咳", "common_drug", "Drug:阿莫西林"),
    ("Disease:百日咳", "belongs_to", "Department:儿科"),
    ("Disease:药品很多", "common_drug", "Drug:甲药"),
    ("Disease:药品很多", "common_drug", "Drug:乙药"),
    ("Disease:药品很多", "common_drug", "Drug:丙药"),
    ("Disease:药品很多", "common_drug", "Drug:丁药"),
]


def lexicon() -> dict[str, list[dict]]:
    entries: dict[str, list[dict]] = {}
    for item in NODES:
        entries.setdefault(item["name"], []).append({"id": item["id"], "kind": "name"})
        for alias in item["aliases"]:
            entries.setdefault(alias, []).append({"id": item["id"], "kind": "alias"})
    for form, targets in {
        "拉肚子": ["Symptom:腹泻"],
        "肚子疼": ["Symptom:腹痛"],
        "发热": ["Symptom:发烧"],
        "没劲": ["Symptom:乏力", "Symptom:无力"],
    }.items():
        for target in targets:
            entries.setdefault(form, []).append({"id": target, "kind": "colloquial"})
    return entries


def tiny_graph(**curation) -> KnowledgeGraph:
    edges = [{"head": head, "relation": relation, "tail": tail} for head, relation, tail in EDGES]
    curation.setdefault("synonym_groups", [("Symptom:乏力", "Symptom:无力")])
    return KnowledgeGraph(list(NODES), edges, lexicon(), **curation)


def found(graph: KnowledgeGraph, query, types=None) -> list:
    return [(match.name, match.kind, match.score) for match in graph.find(query, types)]


class FakeEmbedder:
    """按查表给出向量的假嵌入模型。"""

    def __init__(self, table: dict):
        self.table = {text: np.array(vector, dtype=np.float32) for text, vector in table.items()}

    def embed(self, texts, *, batch_size=128):
        # 表里没有的说法给一个普通的向量
        return np.array([self.table.get(text, OTHER) for text in texts], dtype=np.float32)


OTHER = [0, 0, 0, 1]
DIRECTIONS = {
    "Disease:急性阑尾炎": [1, 0, 0, 0],
    "Disease:慢性阑尾炎": [1, 0, 0, 0],
    "Disease:心室颤动": [0, 0, 1, 0],
    "Disease:心房颤动": [0, 0, 1, 0],
}


def graph_with_semantic_layer(threshold: float = 0.8) -> KnowledgeGraph:
    graph = tiny_graph()
    ids = sorted(graph.nodes)
    forms = [graph.name_of(entity) for entity in ids]
    kinds = ["name"] * len(ids)
    vectors = np.array([DIRECTIONS.get(entity, OTHER) for entity in ids], dtype=np.float32)
    embedder = FakeEmbedder(
        {
            "急性肾炎": [1, 0, 0, 0],
            "心室扑动": [0, 0, 1, 0],
            "远处的词": [0.7, 0.7, 0, 0],
            "皮疹": [0.6, 0.6, 0.3, 0.3],  # 低于阈值
            "心室扑动肺炎": [0, 0, 1, 0],  # 含着「肺炎」，又和「心室颤动」几乎相同
            "感冒肺炎": [0.6, 0.6, 0.3, 0.3],  # 含着「肺炎」，和谁都不像
            "太长的一个说法不会有结果吧": [1, 0, 0, 0],
        }
    )
    graph.attach_semantic(embedder, ids, forms, kinds, vectors, threshold)
    return graph


# ---- 名称怎么对到节点 ----


def test_exact_alias_and_colloquial_lookups():
    graph = tiny_graph()
    assert found(graph, "咳嗽") == [("咳嗽", "name", None)]
    assert found(graph, " 百日咳 ") == [("百日咳", "name", None)]
    assert found(graph, "阿莫西林胶囊") == [("阿莫西林", "alias", None)]
    assert graph.find("阿莫西林胶囊")[0].entity == "Drug:阿莫西林"
    assert found(graph, "拉肚子") == [("腹泻", "colloquial", None)]
    assert found(graph, "没劲") == [("乏力", "colloquial", None), ("无力", "colloquial", None)]


def test_containment_only_finds_names_inside_the_text():
    graph = tiny_graph()
    assert found(graph, "金黄色葡萄球菌肺炎", ("Disease",)) == [("肺炎", "contain", None)]
    assert found(graph, "阿莫西林胶囊饭后吃") == [("阿莫西林", "alias", None)]  # 对上的是别名
    # 反方向不做：「阑尾」不是图谱里的名称，不能硬对到「阑尾炎」上
    assert found(graph, "阑尾") == []


def test_mentions_cut_a_sentence_at_the_longest_writings():
    graph = tiny_graph()
    assert sorted(found(graph, "患儿发热咳嗽三天", ("Symptom",))) == sorted(
        [("咳嗽", "contain", None), ("发烧", "colloquial", None)]
    )  # 按「发热」「咳嗽」切，不会切出别的
    names = [(match.name, match.kind) for match in graph.mentions("咳嗽伴发热", ("Symptom",))]
    assert sorted(names) == sorted([("咳嗽", "contain"), ("发烧", "colloquial")])
    assert graph.mentions("什么都没提到", ("Symptom",)) == []


def test_spelling_variants_are_matched_but_other_one_character_differences_are_not():
    graph = tiny_graph()
    # 「症」和「征」、末尾多一个「症」：同一个病的不同写法
    assert found(graph, "骨筋膜室综合症", ("Disease",)) == [("骨筋膜室综合征", "fuzzy", 0.857)]
    assert graph.find("骨筋膜室综合症", ("Disease",))[0].entity == "Disease:骨筋膜室综合征"
    assert found(graph, "腰间盘突出症", ("Disease",)) == [("腰间盘突出", "fuzzy", 0.833)]
    # 差一个字就是不同的病：甲状腺和甲状旁腺、支原体和衣原体
    assert found(graph, "甲状旁腺功能亢进", ("Disease",)) == []
    assert graph._by_fuzzy("衣原体肺炎", ("Disease",)) == []  # 含着「肺炎」，只会被包含层对上
    assert graph._by_fuzzy("腰间盘突出症", ("Disease",))  # 单独看写法差异这一层
    assert spelling_variant("骨筋膜室综合症", "骨筋膜室综合征")
    assert not spelling_variant("甲状腺功能亢进", "甲状旁腺功能亢进")
    assert spelling_variant("甲亢", "甲亢病") and not spelling_variant("甲亢", "甲亢病态")


def test_types_limit_what_can_be_matched():
    graph = tiny_graph()
    assert found(graph, "咳嗽", ("Disease",)) == []
    assert found(graph, "咳嗽", ("Symptom",)) == [("咳嗽", "name", None)]
    assert found(graph, "百日咳", ("Drug",)) == []


def test_empty_or_limitless_queries_match_nothing():
    graph = tiny_graph()
    assert graph.find("") == []
    assert graph.find(None) == []
    assert graph.find("咳嗽", limit=0) == []
    assert len(graph.find("没劲", limit=1)) == 1


def test_near_identical_names_are_added_to_containment_matches():
    graph = graph_with_semantic_layer()
    # 「心室扑动肺炎」含着「肺炎」，同时和「心室颤动」几乎相同：两个都给
    assert found(graph, "心室扑动肺炎", ("Disease",)) == [
        ("肺炎", "contain", None),
        ("心室颤动", "semantic", 1.0),
    ]
    # 和任何名称都不像时，只有包含的结果
    assert found(graph, "感冒肺炎", ("Disease",)) == [("肺炎", "contain", None)]


def test_semantic_layer_only_when_the_text_layers_fail():
    graph = graph_with_semantic_layer()
    assert graph.has_semantic
    # 「急性肾炎」不在图谱里：字面几层都对不上，语义层给出限定词相同的「急性阑尾炎」，
    # 「慢性阑尾炎」限定词不同，被排除
    assert found(graph, "急性肾炎", ("Disease",)) == [("急性阑尾炎", "semantic", 1.0)]
    # 「心室扑动」不会被配给「心房颤动」
    assert found(graph, "心室扑动", ("Disease",)) == [("心室颤动", "semantic", 1.0)]
    # 低于阈值的不返回；太长的说法不查；字面能对上的轮不到语义层
    assert found(graph, "远处的词", ("Disease",)) == []
    assert found(graph, "太长的一个说法不会有结果吧", ("Disease",)) == []
    assert found(graph, "百日咳", ("Disease",)) == [("百日咳", "name", None)]
    # 关掉语义层就都没有了
    assert graph.find("心室扑动", ("Disease",), semantic=False) == []


def test_symptom_semantic_rows_are_aggregated_by_concept_and_keep_the_best_surface():
    graph = tiny_graph()
    embedder = FakeEmbedder({"没精神": [1, 0, 0, 0]})
    ids = ["Symptom:乏力", "Symptom:乏力", "Symptom:无力"]
    forms = ["乏力", "没劲", "无力"]
    kinds = ["name", "colloquial", "name"]
    vectors = np.array(
        [[0.8, 0.6, 0, 0], [1, 0, 0, 0], [0.9, 0.1, 0, 0]], dtype=np.float32
    )
    graph.attach_semantic(embedder, ids, forms, kinds, vectors, 0.0)

    assert graph.nearest("没精神", ("Symptom",), limit=3) == [
        ("Symptom:乏力", 1.0, "没劲", "colloquial"),
        ("Symptom:无力", pytest.approx(0.9), "无力", "name"),
    ]
    match = graph.find("没精神", ("Symptom",))[0]
    assert match.entity == "Symptom:乏力"
    assert match.matched_form == "没劲"
    assert graph.entry(match)["matched_form"] == "没劲"


def test_without_a_semantic_layer_nothing_is_matched_semantically():
    graph = tiny_graph()
    assert not graph.has_semantic
    assert found(graph, "心室扑动", ("Disease",)) == []


def test_rules_for_qualifiers_and_contrasting_words():
    assert levenshtein("kitten", "sitting") == 3
    assert qualifiers("亚急性甲状腺炎") == {"亚急性", "急性"}
    assert qualifiers("右侧面神经麻痹") == set()
    assert contrasting("心室颤动", "心房颤动")
    assert not contrasting("室间隔缺损", "心室间隔缺损")
    assert contrasting("血小板减少", "血小板增多")
    assert not contrasting("房室传导阻滞", "室性心动过速")  # 前者两边都有，不算相对
    assert contrasting("胃溃疡", "肠溃疡")
    assert not contrasting("胃炎", "胃肠炎")


def test_synonyms_and_entries():
    graph = tiny_graph()
    assert graph.synonyms("Symptom:乏力") == ["Symptom:无力"]
    assert graph.synonyms("Symptom:腹痛") == []
    entry = graph.entry(Match("Symptom:腹泻", "腹泻", "semantic", 0.912))
    assert entry == {
        "name": "腹泻",
        "type": "症状",
        "matched_by": "语义相近",
        "similarity": 0.912,
        "n_diseases": 0,
    }
    assert graph.entry(Match("Drug:阿莫西林", "阿莫西林", "alias")) == {
        "name": "阿莫西林",
        "type": "药品",
        "matched_by": "别名",
    }


# ---- 疾病详情 ----


def test_disease_record_is_capped_and_omits_what_is_missing():
    graph = tiny_graph()
    record = graph.disease("百日咳")
    assert record["disease"] == "百日咳"
    assert record["matched_by"] == "规范名"
    assert record["symptoms"] == ["咳嗽", "发热伴寒战"]
    assert record["common_drugs"] == ["阿莫西林"]
    assert record["department"] == ["儿科"]
    assert record["category"] == "小儿内科"
    assert record["cure_lasttime"] == "1-2个月"
    assert record["desc"] == clip(DESC, 200) and record["desc"].endswith("…")
    assert "prevent" not in record  # 空值不存
    assert (
        "cause" not in record and "recommand_drugs" not in record and "complications" not in record
    )
    assert "note" not in record and "other_matches" not in record

    full = graph.disease("百日咳", detail="full")
    assert full["cause"] == "原因" and full["desc"] == DESC  # 简介没到 500 字，不截


def test_disease_lookup_reports_how_it_matched():
    graph = tiny_graph()
    record = graph.disease("骨筋膜室综合症")
    assert record["matched_by"] == "模糊" and record["similarity"] == 0.857
    assert "名称并不完全相同" in record["note"]
    missing = graph.disease("不存在的病")
    assert missing["error"] == "图谱里没有找到名为「不存在的病」的疾病"
    assert "查不到不代表不存在" in missing["note"]
    assert "symptoms" not in missing
    assert graph.disease("阿莫西林")["error"]  # 是药品，不是疾病


def test_semantic_matches_are_only_candidates_for_a_disease_lookup():
    graph = graph_with_semantic_layer()
    result = graph.disease("心室扑动")
    assert result["error"] == "图谱里没有找到名为「心室扑动」的疾病"
    assert [item["name"] for item in result["candidates"]] == ["心室颤动"]
    assert "请用它的名称再查一次" in result["note"]
    assert "symptoms" not in result  # 不替调用方选中哪一个
    assert graph.disease("心室颤动")["disease"] == "心室颤动"  # 用名称再查就正常返回


def test_disease_lookup_warns_when_a_list_was_cut_off():
    graph = tiny_graph()
    assert "note" not in graph.disease("百日咳")  # 清单都很短
    assert graph.disease("药品很多")["note"] == "清单只列了网页上的前几项，没有列出的不代表没有。"


def test_clip_shortens_text_at_a_sentence_boundary():
    assert clip("你好", 5) == "你好"
    assert clip("第一句。第二句。第三句。", 9) == "第一句。第二句。…"
    assert clip("一二三四五六七八九十", 5) == "一二三四五…"
    assert clip("a  b\n c", 100) == "a b c"


# ---- 按症状筛查 ----


def test_screen_resolves_each_phrase_then_ranks_diseases():
    graph = tiny_graph()
    result = graph.screen(["肚子疼", "拉肚子", "皮疹"])
    assert result["symptoms"] == [
        {"query": "肚子疼", "matched": ["腹痛"], "matched_by": "口语说法"},
        {"query": "拉肚子", "matched": ["腹泻"], "matched_by": "口语说法"},
    ]
    assert result["unmatched"] == ["皮疹"]
    assert [item["disease"] for item in result["candidates"]] == [
        "急性阑尾炎",
        "慢性阑尾炎",
        "阑尾炎",
    ]
    assert all(item["matched"] == ["腹痛"] for item in result["candidates"])
    assert result["n_candidates"] == 3
    assert "note" not in result


def test_screen_counts_a_phrase_once_even_if_it_maps_to_several_symptoms():
    graph = tiny_graph()
    result = graph.screen(["没劲"])
    (candidate,) = result["candidates"]
    assert candidate["disease"] == "贫血"
    assert candidate["score"] == round(math.log(6), 2)  # 乏力、无力各只挂在贫血上，只算一次
    assert len(candidate["matched"]) == 1


def test_screen_counts_indirect_symptoms_as_half():
    graph = tiny_graph()
    result = graph.screen(["发热"])
    pneumonia, whooping = result["candidates"]
    assert pneumonia["disease"] == "肺炎" and pneumonia["score"] == round(math.log(6), 2)
    assert whooping["disease"] == "百日咳" and whooping["score"] == round(math.log(6) / 2, 2)


def test_screen_with_nothing_matched_says_so():
    graph = tiny_graph()
    result = graph.screen(["医院感染报告时限"])
    assert result["symptoms"] == [] and result["candidates"] == [] and result["n_candidates"] == 0
    assert "都没有对上" in result["note"]
    assert "note" in graph.screen([])


def test_screen_uses_the_semantic_layer_for_unmatched_phrases():
    graph = graph_with_semantic_layer()
    assert graph.screen(["皮疹"])["unmatched"] == ["皮疹"]
    graph._embedder.table["皮疹"] = np.array([0, 0, 0, 1], dtype=np.float32)
    result = graph.screen(["皮疹"])
    assert result.get("unmatched", []) == []
    assert result["symptoms"][0]["matched_by"] == "语义相近"
    assert "note" not in result


def test_retrieve_candidates_returns_stable_entity_ids_and_evidence_paths():
    graph = tiny_graph()
    result = graph.retrieve_candidates(["肚子疼"], limit=20)

    assert result["status"] == "found"
    assert result["symptoms"] == [
        {
            "query": "肚子疼",
            "matches": [
                {
                    "symptom_id": "Symptom:腹痛",
                    "symptom": "腹痛",
                    "matched_by": "口语说法",
                }
            ],
        }
    ]
    first = result["candidates"][0]
    assert first["disease_id"] == "Disease:急性阑尾炎"
    assert first["rank"] == 1
    assert first["evidence"] == [
        {
            "symptom_id": "Symptom:腹痛",
            "symptom": "腹痛",
            "relation": "has_symptom",
            "evidence_id": "Disease:急性阑尾炎|has_symptom|Symptom:腹痛",
        }
    ]
