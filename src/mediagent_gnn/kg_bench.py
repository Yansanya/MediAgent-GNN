"""按症状筛查的参照评测：把疾病自身的症状当作查询，看现行打分能不能把真实疾病排到前面。

GNN 的排序要和现行打分（kg_screen）在同一批查询、同一套规则下比，所以查询的采样、打分和
判对的规则放在这里，两边共用。scripts/analyze_retrieval.py 的第一项实测也从这里引用。
只用 numpy，不依赖 torch。
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from mediagent_gnn.files import read_jsonl
from mediagent_gnn.kg import normalize_name
from mediagent_gnn.kg_index import KnowledgeGraph

# 每个查询取几个症状；10 是每种疾病的症状上限，相当于全部
QUERY_SIZES = ((1, "1 个"), (2, "2 个"), (3, "3 个"), (10, "全部"))
RULES = {"overlap": "重叠计数", "idf": "逆频率加权", "cosine": "余弦"}
PART_WEIGHT = 0.5  # 间接关联的症状算半个


def strip_suffix(name: str) -> str:
    """去掉名称末尾的「症」「病」：只差这一个字的两个名称算同一个病。"""
    return name[:-1] if len(name) >= 3 and name[-1] in "症病" else name


def part_links(directory: Path) -> dict:
    """（疾病, 复合症状）-> 从它拆出来的症状。用来模拟病人把复合症状拆开说。"""
    links = defaultdict(list)
    for edge in read_jsonl(directory / "edges.jsonl"):
        if edge["relation"] == "has_symptom_part":
            for name in edge["raw"]:
                links[(edge["head"], "Symptom:" + normalize_name(name))].append(edge["tail"])
    return links


def sample_queries(
    graph: KnowledgeGraph,
    size: int,
    n_queries: int,
    seed: int,
    links: dict,
    *,
    split: bool = False,
    pool: Sequence[str] | None = None,
) -> list:
    """每个查询是（真实疾病，查询里的几个症状）。

    split 为 True 时模拟病人把复合症状拆开说：图谱里某种疾病的症状写的是「发热伴寒战」，
    病人说的是「发烧」「寒战」。只在有拆出片段的疾病里抽。
    pool 限定只在这些疾病里抽（比如只抽测试集里的疾病）；不给就在全部有症状的疾病里抽。
    """
    rng = random.Random(seed)
    splittable = {disease for disease, _ in links}
    pool_ids = sorted(
        disease
        for disease, count in graph.symptom_count.items()
        if count and (not split or disease in splittable)
    )
    if pool is not None:
        only = set(pool)
        pool_ids = [disease for disease in pool_ids if disease in only]
    queries = []
    for _ in range(n_queries):
        disease = rng.choice(pool_ids)
        symptoms = sorted(graph.out[disease]["has_symptom"])
        picked = rng.sample(symptoms, min(size, len(symptoms)))
        if split:
            picked = [p for s in picked for p in (links.get((disease, s)) or [s])]
        queries.append((disease, tuple(sorted(set(picked)))))
    return queries


def score(graph: KnowledgeGraph, rule: str, disease: str, symptoms: tuple, part: bool) -> float:
    """rule 是 overlap、idf、cosine 之一；part 为 True 时把间接关联的症状也算上（算半个）。"""
    total = 0.0
    for symptom in symptoms:
        direct = disease in graph.diseases_of.get(symptom, ())
        indirect = part and disease in graph.diseases_of_part.get(symptom, ())
        if direct or indirect:
            weight = graph.idf.get(symptom, 0.0) if rule == "idf" else 1.0
            total += weight * (1.0 if direct else PART_WEIGHT)
    if rule == "cosine":
        return total / math.sqrt(len(symptoms) * graph.symptom_count.get(disease, 1))
    return total


def evaluate(graph: KnowledgeGraph, rule: str, queries: list, *, part: bool) -> tuple:
    """真实疾病排第 1、进前 5 的比例，以及并列最高的疾病数（平均）。"""
    hit1 = hit5 = tied = 0
    for disease, symptoms in queries:
        found: set[str] = set()
        for symptom in symptoms:
            found |= graph.diseases_of.get(symptom, set())
            found |= graph.diseases_of_part.get(symptom, set())
        ranked = sorted(
            ((score(graph, rule, d, symptoms, part), d) for d in found),
            key=lambda item: (-item[0], graph.symptom_count.get(item[1], 0), item[1]),
        )
        twin = strip_suffix(graph.name_of(disease))
        best = next(
            i for i, (_, d) in enumerate(ranked, 1) if strip_suffix(graph.name_of(d)) == twin
        )
        hit1 += best == 1
        hit5 += best <= 5
        tied += sum(1 for value, _ in ranked if value == ranked[0][0])
    return hit1 / len(queries), hit5 / len(queries), tied / len(queries)


# ---- 逐题的排名：GNN 和现行打分要比到每一条查询，才能给差值的置信区间 ----


def candidates_for(graph: KnowledgeGraph, symptoms: Sequence[str]) -> set[str]:
    """和查询里任何一个症状有关联的疾病：现行打分的候选范围。"""
    found: set[str] = set()
    for symptom in symptoms:
        found |= graph.diseases_of.get(symptom, set())
        found |= graph.diseases_of_part.get(symptom, set())
    return found


def rank_baseline(
    graph: KnowledgeGraph, symptoms: Sequence[str], *, rule: str = "idf", part: bool = True
) -> list[str]:
    """现行打分下候选疾病的先后，和 kg_screen 的排序是同一个规则。"""
    return sorted(
        candidates_for(graph, symptoms),
        key=lambda d: (-score(graph, rule, d, symptoms, part), graph.symptom_count.get(d, 0), d),
    )


def retrieval_metrics(ranks: Sequence[int | None]) -> dict:
    """一组查询的排名变成三个数：排第 1、进前 5 的比例和 MRR（倒数排名的平均）。"""
    if not ranks:
        return {"n": 0, "hit1": None, "hit5": None, "mrr": None}
    return {
        "n": len(ranks),
        "hit1": sum(rank == 1 for rank in ranks) / len(ranks),
        "hit5": sum(rank is not None and rank <= 5 for rank in ranks) / len(ranks),
        "mrr": sum(1.0 / rank if rank else 0.0 for rank in ranks) / len(ranks),
    }
