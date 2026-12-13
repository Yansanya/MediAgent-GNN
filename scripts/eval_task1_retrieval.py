"""任务1正式检索实验：Top-K、MRR、接口等价性和证据可追溯性。"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from mediagent_gnn.kg_bench import (
    QUERY_SIZES,
    part_links,
    rank_baseline,
    sample_queries,
    strip_suffix,
)
from mediagent_gnn.kg_index import KG_DIR, KnowledgeGraph


def rank_of(graph: KnowledgeGraph, target: str, ranked: list[str]) -> int | None:
    twin = strip_suffix(graph.name_of(target))
    return next(
        (
            index
            for index, disease in enumerate(ranked, 1)
            if strip_suffix(graph.name_of(disease)) == twin
        ),
        None,
    )


def summarize(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "n": n,
        "hit1": sum(rank == 1 for rank in ranks) / n,
        "hit5": sum(rank is not None and rank <= 5 for rank in ranks) / n,
        "recall20": sum(rank is not None and rank <= 20 for rank in ranks) / n,
        "mrr": sum(1.0 / rank if rank else 0.0 for rank in ranks) / n,
        "beyond20": sum(rank is not None and rank > 20 for rank in ranks),
        "not_recalled": sum(rank is None for rank in ranks),
    }


def sample_linkable_queries(
    graph: KnowledgeGraph, size: int, n_queries: int, seed: int
) -> list[tuple[str, tuple[str, ...]]]:
    """只从未被标记为网页截断残片的症状中采样。"""
    rng = random.Random(seed)
    by_disease = {
        disease: [
            symptom
            for symptom in graph.out[disease]["has_symptom"]
            if "truncated" not in graph.nodes[symptom].get("flags", ())
        ]
        for disease in graph.symptom_count
    }
    pool = sorted(disease for disease, symptoms in by_disease.items() if symptoms)
    queries = []
    for _ in range(n_queries):
        disease = rng.choice(pool)
        symptoms = sorted(by_disease[disease])
        picked = rng.sample(symptoms, min(size, len(symptoms)))
        queries.append((disease, tuple(picked)))
    return queries


def run(n_queries: int, seed: int) -> dict:
    graph = KnowledgeGraph.load(semantic=False)
    links = part_links(KG_DIR)
    results: dict = {
        "protocol": {
            "n_queries_per_setting": n_queries,
            "seed": seed,
            "rule": "idf",
            "indirect_symptoms": True,
            "candidate_limit": 20,
        },
        "settings": [],
        "mismatch_samples": [],
    }
    checked = equivalent_total = direct_agreement_total = evidence_total = evidence_valid = 0

    for split, wording in (
        (False, "graph_wording"),
        (True, "split_compound"),
        (None, "nontruncated_graph_wording"),
    ):
        for size, size_label in QUERY_SIZES:
            queries = (
                sample_linkable_queries(graph, size, n_queries, seed)
                if split is None
                else sample_queries(
                    graph, size, n_queries, seed, links, split=split
                )
            )
            direct_ranks = []
            linked_ranks = []
            equivalent = direct_agreement = improved = worsened = unchanged = 0
            for target, symptom_ids in queries:
                direct = rank_baseline(graph, symptom_ids, rule="idf", part=True)
                direct_rank = rank_of(graph, target, direct)
                direct_ranks.append(direct_rank)

                symptom_names = [graph.name_of(symptom) for symptom in symptom_ids]
                _, unmatched, groups = graph.resolve(symptom_names)
                linked_scores, _ = graph.weigh(groups)
                linked = sorted(
                    linked_scores,
                    key=lambda disease: (
                        -linked_scores[disease],
                        graph.symptom_count.get(disease, 0),
                        disease,
                    ),
                )
                linked_rank = rank_of(graph, target, linked)
                linked_ranks.append(linked_rank)
                structured = graph.retrieve_candidates(symptom_names, limit=20)
                actual = [item["disease_id"] for item in structured["candidates"]]
                equivalent += actual == linked[:20]
                equivalent_total += actual == linked[:20]
                direct_agreement += actual == direct[:20]
                direct_agreement_total += actual == direct[:20]
                checked += 1
                direct_value = direct_rank if direct_rank is not None else float("inf")
                linked_value = linked_rank if linked_rank is not None else float("inf")
                improved += linked_value < direct_value
                worsened += linked_value > direct_value
                unchanged += linked_value == direct_value
                if direct[:20] != linked[:20] and len(results["mismatch_samples"]) < 20:
                    results["mismatch_samples"].append(
                        {
                            "wording": wording,
                            "query_size": size_label,
                            "target": graph.name_of(target),
                            "symptoms": symptom_names,
                            "unmatched": unmatched,
                            "direct_rank": direct_rank,
                            "linked_rank": linked_rank,
                            "direct_top5": [graph.name_of(disease) for disease in direct[:5]],
                            "linked_top5": [graph.name_of(disease) for disease in linked[:5]],
                        }
                    )
                for candidate in structured["candidates"]:
                    for evidence in candidate["evidence"]:
                        evidence_total += 1
                        relation = evidence["relation"]
                        disease = candidate["disease_id"]
                        symptom = evidence["symptom_id"]
                        evidence_valid += symptom in graph.out[disease].get(relation, ())

            results["settings"].append(
                {
                    "wording": wording,
                    "query_size": size_label,
                    "direct": summarize(direct_ranks),
                    "linked": summarize(linked_ranks),
                    "interface_equivalence": equivalent / len(queries),
                    "direct_id_top20_agreement": direct_agreement / len(queries),
                    "rank_improved": improved,
                    "rank_worsened": worsened,
                    "rank_unchanged": unchanged,
                }
            )

    results["traceability"] = {
        "queries_checked": checked,
        "interface_equivalence": equivalent_total / checked if checked else None,
        "direct_id_top20_agreement": (
            direct_agreement_total / checked if checked else None
        ),
        "evidence_edges": evidence_total,
        "evidence_edges_valid": evidence_valid,
        "evidence_edge_validity": evidence_valid / evidence_total if evidence_total else None,
    }
    return results


def markdown(result: dict) -> str:
    lines = [
        "# 任务1 Top-20检索正式实验",
        "",
        "固定种子、每种设置独立抽样，现有 IDF 排序开启间接症状；未调整参数。",
        "",
        "| 输入写法 | 症状数 | N | Hit@1 | Hit@5 | Recall@20 | MRR | >20 | 未召回 | 接口等价 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["settings"]:
        direct = row["direct"]
        linked = row["linked"]
        lines.append(
            "| {wording}（直接ID） | {query_size} | {n} | {hit1:.1%} | "
            "{hit5:.1%} | {recall20:.1%} | {mrr:.3f} | {beyond20} | "
            "{not_recalled} | — |".format(
                wording=row["wording"], query_size=row["query_size"], **direct
            )
        )
        lines.append(
            "| {wording}（实体链接） | {query_size} | {n} | {hit1:.1%} | "
            "{hit5:.1%} | {recall20:.1%} | {mrr:.3f} | {beyond20} | "
            "{not_recalled} | {interface_equivalence:.1%} |".format(
                wording=row["wording"],
                query_size=row["query_size"],
                interface_equivalence=row["interface_equivalence"],
                **linked,
            )
        )
    trace = result["traceability"]
    lines += [
        "",
        "## 可追溯性",
        "",
        f"- 比较查询：{trace['queries_checked']:,}",
        (
            f"- 新接口与同一实体链接输入的旧排序 Top-20 一致："
            f"{trace['interface_equivalence']:.1%}"
        ),
        (
            f"- 实体链接输入与直接症状ID基线的 Top-20 一致："
            f"{trace['direct_id_top20_agreement']:.1%}"
        ),
        f"- 返回证据边：{trace['evidence_edges']:,}",
        (
            f"- 可在原图中回查的证据边：{trace['evidence_edges_valid']:,}"
            f"（{trace['evidence_edge_validity']:.1%}）"
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.n_queries, args.seed)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    args.report.write_text(markdown(result), "utf-8")
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
