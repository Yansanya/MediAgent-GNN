"""图谱预处理：清洗规则、逐条对账、词典。用合成的小数据集，不依赖真实数据。"""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from mediagent_gnn.files import read_jsonl
from mediagent_gnn.kg import FIELD_RELATIONS, Triple
from mediagent_gnn.kg_clean import (
    Curation,
    clean,
    drug_base,
    entity_id,
    load_curation,
    merge_records,
    symptom_parts,
)
from mediagent_gnn.kg_clean_report import report_markdown

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_kg.py"


def record(name: str, **fields) -> dict:
    """一条疾病记录；没给出的列表字段都是空的，食物默认有一种。"""
    base = {
        "_id": {"$oid": name},
        "name": name,
        "desc": f"{name}的简介",
        "category": ["疾病百科", "内科"],
        "cause": "原因",
        "prevent": "",
        "drug_detail": ["某厂家阿昔洛韦片"],
    }
    for field in FIELD_RELATIONS:
        base[field] = []
    base["do_eat"] = ["粥"]
    base.update(fields)
    return base


def sample_records() -> list[dict]:
    return [
        record(
            "甲病",
            symptom=[
                "腹痛",
                "腹痛伴恶心、呕吐",
                "驻站医",
                "甲病",
                "发热伴寒战",
                "咳嗽、咯...",
                "丙病",
            ],
            acompany=["乙病", "乙病", "甲病"],
            cure_department=["内科", "消化内科"],
            cure_way=["药物治疗"],
            check=["血常规", "血常规"],
            common_drug=["阿昔洛韦片", "SP", "单糖浆"],
            recommand_drug=["阿昔洛韦乳膏", "阿昔洛韦片"],
        ),
        record("乙病", symptom=["恶心", "发烧"], cure_department=["内科", "消化内科"]),
        record("乙病 ", symptom=["咳嗽"], desc=""),  # 名称只差一个空格：同一条疾病的重复记录
        record("丙病", cure_department=["内科", "消化内科"]),
        record("无标题文档", desc="", category=[], do_eat=[]),  # 爬到的一个空页面
    ]


def official(records: list[dict]) -> list[Triple]:
    """按官方构建脚本的规则，由疾病记录生成 relations.json 里的关系。"""
    triples = []
    for item in records:
        for field, (relation, tail_type) in FIELD_RELATIONS.items():
            tails = list(dict.fromkeys(item.get(field) or []))
            if field == "cure_department":
                tails = tails[-1:]  # 官方只保留最后一级科室
            triples += [Triple("Disease", item["name"], relation, tail_type, t) for t in tails]
    triples.append(Triple("Producer", "某厂家", "drugs_of", "Drug", "阿昔洛韦片"))
    triples.append(Triple("Department", "消化内科", "belongs_to", "Department", "内科"))
    return triples


def curation(**overrides) -> Curation:
    base = {
        "drop": {"Symptom": frozenset({"驻站医"})},
        "colloquial": {"发热": ("发烧",), "肚子疼": ("腹痛",)},
        "synonym_groups": (),
        "provenance": {"noise_kept": 1},
    }
    base.update(overrides)
    return Curation(**base)


def edges_of(graph, relation: str) -> set[tuple[str, str]]:
    return {(e["head"], e["tail"]) for e in graph.edges if e["relation"] == relation}


def node_of(graph, entity: str) -> dict:
    return next(n for n in graph.nodes if n["id"] == entity)


def test_entity_id_contains_the_type_and_the_normalized_name():
    assert entity_id("Disease", "咯血") != entity_id("Symptom", "咯血")
    assert entity_id("Drug", "人凝血因子Ⅷ片") == "Drug:人凝血因子viii片"
    assert entity_id("Check", "平均红细胞血红蛋白含量（MCH）") == (
        "Check:平均红细胞血红蛋白含量(mch)"
    )


def test_drug_base_strips_the_dosage_form():
    assert drug_base("硝苯地平缓释片") == "硝苯地平"
    assert drug_base("阿昔洛韦") == "阿昔洛韦"
    assert drug_base("单糖浆") == "单糖浆"  # 去掉剂型只剩一个字，不是通用名


def test_symptom_parts_keeps_only_pieces_that_are_symptoms_themselves():
    keys = {"腹痛", "恶心", "发烧"}
    colloquial = {"发热": ("发烧",)}

    assert symptom_parts("腹痛伴恶心、呕吐", keys, colloquial) == [
        "Symptom:腹痛",
        "Symptom:恶心",
    ]  # 「呕吐」不在词表里
    assert symptom_parts("发热伴寒战", keys, colloquial) == ["Symptom:发烧"]  # 「发热」经口语表对上
    assert symptom_parts("腰骶部或下腰部疼痛", keys, colloquial) == []  # 两个片段都不是症状
    assert symptom_parts("腹痛", keys, colloquial) == []


def test_merge_records_unions_lists_and_keeps_the_first_nonempty_text():
    diseases, merged_away = merge_records(sample_records())
    merged = next(d for d in diseases if d["name"] == "乙病")
    assert merged_away == 1
    assert merged["symptom"] == ["恶心", "发烧", "咳嗽"]
    assert merged["desc"] == "乙病的简介"  # 第二条记录的简介是空的，没有覆盖
    assert len(diseases) == 4


@pytest.fixture(scope="module")
def graph():
    return clean(sample_records(), curation(), official(sample_records()))


def test_noise_self_loops_and_empty_records_are_dropped(graph):
    assert node_of(graph, "Symptom:腹痛")["type"] == "Symptom"
    assert not any(n["id"] == "Symptom:驻站医" for n in graph.nodes)  # 清单里的噪声
    assert "Symptom:甲病" not in {tail for _, tail in edges_of(graph, "has_symptom")}  # 自环
    assert edges_of(graph, "acompany_with") == {("Disease:甲病", "Disease:乙病")}
    assert not any(n["name"] == "无标题文档" for n in graph.nodes)
    assert graph.stats["diseases"]["empty_records"] == ["无标题文档"]


def test_one_name_can_be_both_disease_and_symptom(graph):
    assert {n["type"] for n in graph.nodes if n["id"].endswith(":丙病")} == {"Disease", "Symptom"}
    assert ("Disease:甲病", "Symptom:丙病") in edges_of(graph, "has_symptom")


def test_drugs_are_merged_by_base_name_and_fragments_are_dropped(graph):
    acyclovir = node_of(graph, "Drug:阿昔洛韦")
    assert acyclovir["name"] == "阿昔洛韦"
    assert acyclovir["aliases"] == ["阿昔洛韦乳膏", "阿昔洛韦片"]
    assert node_of(graph, "Drug:单糖浆")["aliases"] == []
    assert not any(n["id"] == "Drug:sp" for n in graph.nodes)  # 括号里拆出来的碎片
    assert edges_of(graph, "common_drug") == {
        ("Disease:甲病", "Drug:阿昔洛韦"),
        ("Disease:甲病", "Drug:单糖浆"),
    }
    edge = next(e for e in graph.edges if e["relation"] == "recommand_drug")
    assert (edge["head"], edge["tail"]) == ("Disease:甲病", "Drug:阿昔洛韦")
    assert edge["raw"] == ["阿昔洛韦乳膏", "阿昔洛韦片"]  # 两种剂型并成一条边，原名都留着


def test_compound_symptoms_add_indirect_edges_and_flags(graph):
    parts = {
        (e["head"], e["tail"], tuple(e["raw"]))
        for e in graph.edges
        if e["relation"] == "has_symptom_part"
    }
    assert parts == {
        ("Disease:甲病", "Symptom:腹痛", ("腹痛伴恶心、呕吐",)),
        ("Disease:甲病", "Symptom:恶心", ("腹痛伴恶心、呕吐",)),
        ("Disease:甲病", "Symptom:发烧", ("发热伴寒战",)),
        ("Disease:甲病", "Symptom:咳嗽", ("咳嗽、咯...",)),
    }
    assert node_of(graph, "Symptom:咳嗽、咯...")["flags"] == ["truncated", "compound"]
    assert node_of(graph, "Symptom:发热伴寒战")["flags"] == ["compound"]
    assert node_of(graph, "Symptom:腹痛")["flags"] == []


def test_every_official_relation_is_accounted_for(graph):
    rows = graph.stats["reconciliation"]
    assert rows["has_symptom|Disease"] == {
        "raw": 10,
        "kept": 8,
        "dropped": {"dropped:noise_entity": 1, "dropped:self_loop": 1},
        "not_used": {},
    }
    assert rows["acompany_with|Disease"] == {
        "raw": 2,
        "kept": 1,
        "dropped": {"dropped:self_loop": 1},
        "not_used": {},
    }
    assert rows["common_drug|Disease"]["dropped"] == {"dropped:drug_fragment": 1}
    assert rows["do_eat|Disease"] == {
        "raw": 4,  # 甲病、丙病，以及乙病的两条记录
        "kept": 0,
        "dropped": {},
        "not_used": {"not_used:food": 4},
    }
    assert rows["drugs_of|Producer"]["not_used"] == {"not_used:producer_drug": 1}
    assert rows["belongs_to|Department"]["not_used"] == {"not_used:department_hierarchy": 1}
    # 保留 + 剔除 + 未采用 = 原始
    for row in rows.values():
        assert row["raw"] == row["kept"] + sum(row["dropped"].values()) + sum(
            row["not_used"].values()
        )
    assert sum(row["raw"] for row in rows.values()) == graph.stats["input"]["relations"] == 28


def test_department_edges_keep_every_level(graph):
    # 官方只保留最后一级（3 条），图里把列表里的全部层级都连上
    assert graph.stats["reconciliation"]["belongs_to|Disease"]["kept"] == 3
    assert len(edges_of(graph, "belongs_to")) == 6


def test_lexicon_maps_spellings_aliases_and_colloquial_forms(graph):
    lexicon = graph.lexicon
    assert lexicon["肚子疼"] == [{"id": "Symptom:腹痛", "kind": "colloquial"}]
    assert lexicon["阿昔洛韦片"] == [{"id": "Drug:阿昔洛韦", "kind": "alias"}]
    assert lexicon["丙病"] == [
        {"id": "Disease:丙病", "kind": "name"},
        {"id": "Symptom:丙病", "kind": "name"},
    ]
    assert lexicon["发热"] == [{"id": "Symptom:发烧", "kind": "colloquial"}]
    assert "咳嗽、咯..." not in lexicon  # 截断的名称不做匹配入口
    assert graph.stats["lexicon"]["colloquial_forms"] == 2  # 「肚子疼」「发热」
    assert graph.stats["lexicon"]["colloquial"] == 2
    assert graph.stats["lexicon"]["alias"] == 3  # 「阿昔洛韦乳膏」「阿昔洛韦片」，以及「乙病 」


def test_disease_nodes_keep_text_attributes_and_categories(graph):
    node = node_of(graph, "Disease:甲病")
    assert node["attrs"]["cause"] == "原因"
    assert "prevent" not in node["attrs"]  # 空值不存
    assert node["attrs"]["category"] == ["疾病百科", "内科"]
    assert node_of(graph, "Disease:乙病")["attrs"]["desc"] == "乙病的简介"


def test_quality_checks_pass(graph):
    assert graph.stats["checks"] == {"dangling_edges": 0, "malformed_edges": 0}
    assert graph.stats["diseases"]["isolated"] == []
    symptoms = graph.stats["symptoms"]
    assert (symptoms["truncated"], symptoms["compound"], symptoms["split"]) == (1, 3, 3)
    assert (symptoms["part_edges"], symptoms["single_disease"], symptoms["fifty_or_more"]) == (
        4,
        8,
        0,
    )
    assert symptoms["self_loop_only"] == 1  # 「甲病」只在"把自己列为症状"里出现过


def test_cleaning_is_deterministic():
    records = sample_records()
    first = clean(records, curation(), official(records))
    second = clean(list(reversed(records)), curation(), official(records))
    assert first.nodes == second.nodes
    assert first.edges == second.edges
    assert first.lexicon == second.lexicon


def test_an_official_relation_without_a_source_is_an_error():
    extra = [Triple("Disease", "甲病", "has_symptom", "Symptom", "凭空出现的症状")]
    with pytest.raises(ValueError, match="找不到来源"):
        clean(sample_records(), curation(), official(sample_records()) + extra)


def test_curation_must_point_to_symptoms_in_the_graph():
    records = sample_records()
    with pytest.raises(ValueError, match="没有的症状"):
        clean(records, curation(colloquial={"发热": ("不在图谱里的症状",)}), official(records))
    with pytest.raises(ValueError, match="同义组"):
        clean(
            records, curation(colloquial={"腹痛": ("恶心",)}), official(records)
        )  # 「腹痛」本身就是症状名
    with pytest.raises(ValueError, match="没有的症状"):
        clean(records, curation(synonym_groups=(("恶心", "打嗝"),)), official(records))


def test_load_curation_reads_the_toml_and_inverts_colloquial_entries(tmp_path):
    path = tmp_path / "curation.toml"
    path.write_text(
        '[provenance]\nnoise_kept = 2\n\n[drop]\nSymptom = ["驻站医", "Doc"]\n\n'
        '[colloquial]\n"发烧" = ["发热"]\n"低热" = ["发低烧"]\n"乏力" = ["没劲"]\n'
        '"无力" = ["没劲"]\n\n[[synonym_groups]]\nnames = ["乏力", "无力"]\n',
        "utf-8",
    )
    loaded = load_curation(path)
    assert loaded.drop == {"Symptom": frozenset({"驻站医", "doc"})}
    assert loaded.colloquial == {"发低烧": ("低热",), "没劲": ("乏力", "无力"), "发热": ("发烧",)}
    assert loaded.synonym_groups == (("乏力", "无力"),)
    assert loaded.provenance == {"noise_kept": 2}


def test_report_states_rules_reconciliation_and_provenance(graph):
    text = report_markdown(graph.stats, {"noise_kept": 1, "model": "测试模型"})
    assert "## 二、清洗规则" in text
    assert "| D2 |" in text and "| K2 |" in text and "| A1 |" in text
    assert "「驻站医」1" in text and "「sp」1" in text
    assert "## 三、与原始数据逐条对账" in text
    assert "- 原始 28 条 = 保留 18 + 剔除 4 + 未采用 6。" in text
    assert "| 食物：宜吃、忌吃、推荐食谱 | 4 |" in text
    assert "## 六、需要人判断的清单是怎么定下来的" in text
    assert "| 确认是噪声、写进清单的 | 1 |" in text and "| 出候选用的模型 | 测试模型 |" in text


def test_build_writes_every_output_and_the_report(tmp_path):
    spec = importlib.util.spec_from_file_location("build_kg", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    records = sample_records()
    triples = official(records)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "medical.json").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8"
    )
    (raw_dir / "entities.json").write_text("[]", "utf-8")
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for t in triples:
        key = (t.rel_type, t.head_type, t.tail_type)
        groups.setdefault(key, []).append({"start_entity_name": t.head, "end_entity_name": t.tail})
    (raw_dir / "relations.json").write_text(
        json.dumps(
            [
                {
                    "rel_type": rel,
                    "rel_name": rel,
                    "start_entity_type": head_type,
                    "end_entity_type": tail_type,
                    "rels": rels,
                }
                for (rel, head_type, tail_type), rels in groups.items()
            ],
            ensure_ascii=False,
        ),
        "utf-8",
    )
    curation_file = tmp_path / "curation.toml"
    curation_file.write_text(
        '[drop]\nSymptom = ["驻站医"]\n\n[colloquial]\n"发烧" = ["发热"]\n', "utf-8"
    )
    out_dir = tmp_path / "out"
    report_file = tmp_path / "report.md"

    stats = module.build(raw_dir, out_dir, report_file, curation_file)

    assert stats["input"] == {"records": 5, "relations": 28}
    assert Counter(e["relation"] for e in read_jsonl(out_dir / "edges.jsonl")) == {
        "has_symptom": 8,
        "has_symptom_part": 4,
        "acompany_with": 1,
        "belongs_to": 6,
        "cure_way": 1,
        "need_check": 1,
        "common_drug": 2,
        "recommand_drug": 1,
    }
    node_rows = read_jsonl(out_dir / "nodes.jsonl")
    assert len({n["id"] for n in node_rows}) == len(node_rows)  # 每个实体一行
    assert len(node_rows) == 3 + 8 + 2 + 1 + 2 + 1  # 疾病、症状、药品、治疗方法、科室、检查项目
    lexicon = {entry["form"]: entry["entities"] for entry in read_jsonl(out_dir / "lexicon.jsonl")}
    assert lexicon["发热"] == [{"id": "Symptom:发烧", "kind": "colloquial"}]
    meta = json.loads((out_dir / "meta.json").read_text("utf-8"))
    assert set(meta["inputs"]) == {"medical.json", "relations.json", "entities.json"}
    assert meta["relations"]["has_symptom_part"]["scope"] == "core"
    assert meta["stats"] == stats
    assert "# 医学知识图谱预处理报告" in report_file.read_text("utf-8")
