"""任务1正式消融：IDF 权重与复合症状间接边分别贡献多少。"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path

from mediagent_gnn.kg_bench import QUERY_SIZES, part_links, sample_queries, strip_suffix
from mediagent_gnn.kg_index import KG_DIR, KnowledgeGraph

PART_WEIGHT = 0.5
CONFIGS = (
    ("overlap_direct", "overlap", False, 0.0),
    ("idf_direct", "idf", False, 0.0),
    ("overlap_with_indirect", "overlap", True, PART_WEIGHT),
    ("idf_with_indirect", "idf", True, PART_WEIGHT),
    ("idf_indirect_equal_weight", "idf", True, 1.0),
)


def sample_linkable_queries(
    graph: KnowledgeGraph, size: int, n_queries: int, seed: int
) -> list[tuple[str, tuple[str, ...]]]:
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


def rank(
    graph: KnowledgeGraph,
    symptoms: Sequence[str],
    *,
    rule: str,
    indirect: bool,
    indirect_weight: float,
) -> list[str]:
    candidates: set[str] = set()
    for symptom in symptoms:
        candidates |= graph.diseases_of.get(symptom, set())
        if indirect:
            candidates |= graph.diseases_of_part.get(symptom, set())

    def score(disease: str) -> float:
        total = 0.0
        for symptom in symptoms:
            direct = disease in graph.diseases_of.get(symptom, ())
            part = indirect and disease in graph.diseases_of_part.get(symptom, ())
            if direct or part:
                weight = graph.idf.get(symptom, 0.0) if rule == "idf" else 1.0
                total += weight * (1.0 if direct else indirect_weight)
        return total

    return sorted(
        candidates,
        key=lambda disease: (-score(disease), graph.symptom_count.get(disease, 0), disease),
    )


def target_rank(graph: KnowledgeGraph, target: str, ranked: Sequence[str]) -> int | None:
    twin = strip_suffix(graph.name_of(target))
    return next(
        (
            index
            for index, disease in enumerate(ranked, 1)
            if strip_suffix(graph.name_of(disease)) == twin
        ),
        None,
    )


def summarize(ranks: Sequence[int | None]) -> dict:
    n = len(ranks)
    return {
        "n": n,
        "hit1": sum(value == 1 for value in ranks) / n,
        "hit5": sum(value is not None and value <= 5 for value in ranks) / n,
        "recall20": sum(value is not None and value <= 20 for value in ranks) / n,
        "mrr": sum(1.0 / value if value else 0.0 for value in ranks) / n,
    }


def paired_bootstrap(
    first: Sequence[float], second: Sequence[float], *, seed: int, repeats: int = 2000
) -> dict:
    """返回 second-first 的均值差与配对 bootstrap 95% 区间。"""
    delta = [b - a for a, b in zip(first, second, strict=True)]
    rng = random.Random(seed)
    n = len(delta)
    draws = sorted(sum(delta[rng.randrange(n)] for _ in range(n)) / n for _ in range(repeats))
    return {
        "delta": sum(delta) / n,
        "ci95": [draws[math.floor(0.025 * repeats)], draws[math.floor(0.975 * repeats)]],
    }


def values(ranks: Sequence[int | None], metric: str) -> list[float]:
    if metric == "hit1":
        return [float(rank == 1) for rank in ranks]
    if metric == "recall20":
        return [float(rank is not None and rank <= 20) for rank in ranks]
    return [1.0 / rank if rank else 0.0 for rank in ranks]


def run(n_queries: int, seed: int) -> dict:
    graph = KnowledgeGraph.load(semantic=False)
    links = part_links(KG_DIR)
    output = {
        "protocol": {
            "n_queries_per_setting": n_queries,
            "seed": seed,
            "candidate_limit": 20,
            "bootstrap_repeats": 2000,
        },
        "settings": [],
        "contrasts": [],
    }
    for wording in ("nontruncated_graph_wording", "split_compound"):
        for size, size_label in QUERY_SIZES:
            queries = (
                sample_linkable_queries(graph, size, n_queries, seed)
                if wording == "nontruncated_graph_wording"
                else sample_queries(graph, size, n_queries, seed, links, split=True)
            )
            ranks_by_config = {}
            for name, rule, indirect, indirect_weight in CONFIGS:
                ranks = [
                    target_rank(
                        graph,
                        target,
                        rank(
                            graph,
                            symptoms,
                            rule=rule,
                            indirect=indirect,
                            indirect_weight=indirect_weight,
                        ),
                    )
                    for target, symptoms in queries
                ]
                ranks_by_config[name] = ranks
                output["settings"].append(
                    {
                        "wording": wording,
                        "query_size": size_label,
                        "config": name,
                        **summarize(ranks),
                    }
                )

            for contrast, first, second in (
                ("idf_effect_direct", "overlap_direct", "idf_direct"),
                ("indirect_effect_idf", "idf_direct", "idf_with_indirect"),
                (
                    "half_vs_equal_indirect_weight",
                    "idf_with_indirect",
                    "idf_indirect_equal_weight",
                ),
            ):
                row = {"wording": wording, "query_size": size_label, "contrast": contrast}
                for metric in ("hit1", "recall20", "mrr"):
                    row[metric] = paired_bootstrap(
                        values(ranks_by_config[first], metric),
                        values(ranks_by_config[second], metric),
                        seed=seed + size + len(output["contrasts"]),
                    )
                output["contrasts"].append(row)
    return output


def pct_ci(item: dict) -> str:
    return f"{item['delta']:+.1%} [{item['ci95'][0]:+.1%}, {item['ci95'][1]:+.1%}]"


def markdown(result: dict) -> str:
    lines = [
        "# 任务1检索打分消融",
        "",
        "固定同一批查询，仅切换 IDF 权重和复合症状间接边；每个设置 1,000 条，配对 bootstrap 2,000 次。",
        "",
        "| 输入 | 症状数 | 规则 | Hit@1 | Hit@5 | Recall@20 | MRR |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in result["settings"]:
        lines.append(
            f"| {row['wording']} | {row['query_size']} | {row['config']} | "
            f"{row['hit1']:.1%} | {row['hit5']:.1%} | {row['recall20']:.1%} | {row['mrr']:.3f} |"
        )
    lines += [
        "",
        "## 关键配对差值（后者减前者，95% CI）",
        "",
        "| 输入 | 症状数 | 对比 | Hit@1 | Recall@20 | MRR |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for row in result["contrasts"]:
        lines.append(
            f"| {row['wording']} | {row['query_size']} | {row['contrast']} | "
            f"{pct_ci(row['hit1'])} | {pct_ci(row['recall20'])} | {pct_ci(row['mrr'])} |"
        )
    return "\n".join(lines) + "\n"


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
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    args.report.write_text(markdown(result), "utf-8")
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
