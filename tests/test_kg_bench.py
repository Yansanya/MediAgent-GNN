"""按症状筛查的参照评测：查询采样、现行打分的排序、检索指标。用 test_kg_index 里的小图谱。"""

from __future__ import annotations

import math

from test_kg_index import tiny_graph

from mediagent_gnn.files import write_jsonl
from mediagent_gnn.kg_bench import (
    candidates_for,
    evaluate,
    part_links,
    rank_baseline,
    retrieval_metrics,
    sample_queries,
    score,
    strip_suffix,
)

PART = "Symptom:腹痛"


def test_only_a_trailing_disease_suffix_is_stripped():
    assert strip_suffix("腰间盘突出症") == "腰间盘突出"
    assert strip_suffix("腰间盘突出病") == "腰间盘突出"
    assert strip_suffix("骨筋膜室综合征") == "骨筋膜室综合征"  # 「征」不动
    assert strip_suffix("病") == "病"  # 太短的名字不动


def test_queries_come_only_from_the_given_diseases_and_depend_only_on_the_seed():
    graph = tiny_graph()
    links = {}
    pool = ["Disease:百日咳", "Disease:贫血"]
    first = sample_queries(graph, 2, 20, 0, links, pool=pool)
    assert first == sample_queries(graph, 2, 20, 0, links, pool=pool)
    assert first != sample_queries(graph, 2, 20, 1, links, pool=pool)
    assert {disease for disease, _ in first} <= set(pool)
    for disease, symptoms in first:
        assert set(symptoms) <= set(graph.out[disease]["has_symptom"]) and len(symptoms) == 2
    # 不限定疾病时和原来一样：全部有症状的疾病里抽
    every = sample_queries(graph, 1, 50, 0, links)
    assert len(every) == 50 and len({disease for disease, _ in every}) > len(pool)


def test_split_queries_replace_a_compound_symptom_by_its_parts(tmp_path):
    graph = tiny_graph()
    write_jsonl(
        tmp_path / "edges.jsonl",
        [
            {
                "head": "Disease:百日咳",
                "relation": "has_symptom_part",
                "raw": ["发热伴寒战"],
                "tail": "Symptom:发烧",
            }
        ],
    )
    links = part_links(tmp_path)
    assert links == {("Disease:百日咳", "Symptom:发热伴寒战"): ["Symptom:发烧"]}
    queries = sample_queries(graph, 1, 20, 0, links, split=True)
    assert all(disease == "Disease:百日咳" for disease, _ in queries)
    # 写着「发热伴寒战」的那个症状换成了它的片段「发烧」
    assert {tuple(s) for _, s in queries} == {("Symptom:发烧",), ("Symptom:咳嗽",)}


def test_score_counts_rare_symptoms_more_and_indirect_symptoms_half():
    graph = tiny_graph()
    assert score(graph, "idf", "Disease:急性阑尾炎", (PART,), False) == math.log(2)
    assert score(graph, "overlap", "Disease:阑尾炎", (PART,), False) == 1.0
    assert score(graph, "idf", "Disease:百日咳", ("Symptom:发烧",), False) == 0.0
    assert score(graph, "idf", "Disease:百日咳", ("Symptom:发烧",), True) == math.log(6) / 2


def test_baseline_ranking_is_the_order_kg_screen_uses():
    graph = tiny_graph()
    assert candidates_for(graph, [PART]) == {
        "Disease:急性阑尾炎",
        "Disease:慢性阑尾炎",
        "Disease:阑尾炎",
    }
    assert rank_baseline(graph, [PART]) == ["Disease:急性阑尾炎", "Disease:慢性阑尾炎", "Disease:阑尾炎"]
    assert rank_baseline(graph, ["Symptom:咳嗽"], part=False) == ["Disease:百日咳", "Disease:肺炎"]


def test_evaluate_counts_near_identical_names_as_the_same_disease():
    graph = tiny_graph()
    queries = [("Disease:急性阑尾炎", (PART,)), ("Disease:百日咳", ("Symptom:咳嗽",))]
    assert evaluate(graph, "idf", queries, part=True) == (1.0, 1.0, 2.5)


def test_retrieval_metrics():
    assert retrieval_metrics([]) == {"n": 0, "hit1": None, "hit5": None, "mrr": None}
    assert retrieval_metrics([1, None, 3]) == {"n": 3, "hit1": 1 / 3, "hit5": 2 / 3, "mrr": (1 + 1 / 3) / 3}
