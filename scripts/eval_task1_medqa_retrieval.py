"""任务1正式评测：MedQA 诊断题干实体链接后，正确疾病是否进入 KG Top-20。"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from mediagent_gnn.files import read_jsonl
from mediagent_gnn.kg_bench import rank_baseline, strip_suffix
from mediagent_gnn.kg_index import KnowledgeGraph

DEMOGRAPHIC_PREFIXES = (
    "妊娠期合并",
    "妊娠合并",
    "妊娠期",
    "老年人",
    "新生儿",
    "小儿",
    "儿童",
    "老年",
)


def demographic_base(name: str) -> str:
    value = strip_suffix(name)
    for prefix in DEMOGRAPHIC_PREFIXES:
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


def target_ids(graph: KnowledgeGraph, answer: str) -> set[str]:
    return {
        match.entity
        for match in graph.find(answer, types=("Disease",), limit=20, semantic=False)
        if strip_suffix(match.name) == strip_suffix(answer)
    }


def rank_of(graph: KnowledgeGraph, targets: set[str], candidates: list[dict]) -> int | None:
    target_names = {strip_suffix(graph.name_of(target)) for target in targets}
    return next(
        (
            row["rank"]
            for row in candidates
            if strip_suffix(row["disease"]) in target_names
        ),
        None,
    )


def relaxed_rank_of(answer: str, candidates: list[dict]) -> int | None:
    target = demographic_base(answer)
    return next(
        (
            row["rank"]
            for row in candidates
            if demographic_base(row["disease"]) == target
        ),
        None,
    )


def id_rank_of(graph: KnowledgeGraph, targets: set[str], ranked: list[str]) -> int | None:
    target_names = {strip_suffix(graph.name_of(target)) for target in targets}
    return next(
        (
            index
            for index, disease in enumerate(ranked, 1)
            if strip_suffix(graph.name_of(disease)) in target_names
        ),
        None,
    )


def summarize(ranks: list[int | None]) -> dict:
    n = len(ranks)
    if not n:
        return {"n": 0, "hit1": None, "hit5": None, "recall20": None, "mrr": None}
    return {
        "n": n,
        "hit1": sum(rank == 1 for rank in ranks) / n,
        "hit5": sum(rank is not None and rank <= 5 for rank in ranks) / n,
        "recall20": sum(rank is not None and rank <= 20 for rank in ranks) / n,
        "mrr": sum(1 / rank if rank else 0.0 for rank in ranks) / n,
    }


def run(dataset: Path) -> dict:
    graph = KnowledgeGraph.load(semantic=False)
    eligible = [
        task
        for task in read_jsonl(dataset)
        if task["meta"]["question_type"] == "诊断"
        and "answer_disease" in task["meta"]["subsets"]
    ]
    rows = []
    for task in eligible:
        targets = target_ids(graph, task["gold"]["answer_text"])
        mentions = graph.mentions(task["input"]["question"], types=("Symptom",), limit=50)
        symptom_names = [mention.name for mention in mentions]
        symptom_ids = [mention.entity for mention in mentions]
        retrieved = graph.retrieve_candidates(symptom_names, limit=len(graph.nodes))
        rank = rank_of(graph, targets, retrieved["candidates"])
        relaxed_rank = relaxed_rank_of(task["gold"]["answer_text"], retrieved["candidates"])
        rule_ranks = {
            rule: id_rank_of(
                graph,
                targets,
                rank_baseline(graph, symptom_ids, rule=rule, part=True),
            )
            for rule in ("overlap", "idf", "cosine")
        }
        rows.append(
            {
                "id": task["id"],
                "question": task["input"]["question"],
                "answer": task["gold"]["answer_text"],
                "symptoms": symptom_names,
                "symptom_ids": symptom_ids,
                "n_symptoms": len(symptom_names),
                "rank": rank,
                "relaxed_rank": relaxed_rank,
                "rule_ranks": rule_ranks,
                "n_candidates": retrieved["n_candidates"],
                "top5": [item["disease"] for item in retrieved["candidates"][:5]],
                "evidence_ids": [
                    evidence["evidence_id"]
                    for item in retrieved["candidates"][:5]
                    for evidence in item["evidence"]
                ],
            }
        )

    linked = [row for row in rows if row["n_symptoms"]]
    strata = {}
    for label, keep in (
        ("1", lambda n: n == 1),
        ("2", lambda n: n == 2),
        ("3+", lambda n: n >= 3),
    ):
        picked = [row["rank"] for row in linked if keep(row["n_symptoms"])]
        strata[label] = summarize(picked)

    successes = [row for row in linked if row["rank"] is not None and row["rank"] <= 5]
    misses = [row for row in linked if row["rank"] is None]
    beyond20 = [row for row in linked if row["rank"] is not None and row["rank"] > 20]
    in_top20 = [row for row in linked if row["rank"] is not None and row["rank"] <= 20]
    relaxed_recovered = [
        row
        for row in linked
        if (row["rank"] is None or row["rank"] > 20)
        and row["relaxed_rank"] is not None
        and row["relaxed_rank"] <= 20
    ]
    candidate_covered = [row for row in linked if row["rule_ranks"]["idf"] is not None]
    rule_metrics = {
        scope: {
            rule: summarize([row["rule_ranks"][rule] for row in selected])
            for rule in ("overlap", "idf", "cosine")
        }
        for scope, selected in (
            ("linked", linked),
            ("candidate_covered", candidate_covered),
        )
    }
    cutoffs = (5, 10, 20, 50, 100, 200, 500)
    idf_ranks = [row["rule_ranks"]["idf"] for row in linked]
    recall_curve = {
        str(cutoff): sum(rank is not None and rank <= cutoff for rank in idf_ranks) / len(idf_ranks)
        for cutoff in cutoffs
    }
    candidate_sizes = sorted(row["n_candidates"] for row in linked)
    return {
        "protocol": {
            "dataset": str(dataset),
            "filter": "question_type=诊断 and answer_disease",
            "extraction": "lexicon mentions from question stem only; options excluded",
            "semantic_matching": False,
            "candidate_limit": 20,
        },
        "counts": {
            "eligible": len(rows),
            "with_symptom_mentions": len(linked),
            "without_symptom_mentions": len(rows) - len(linked),
            "coverage": len(linked) / len(rows) if rows else None,
            "target_in_candidate_pool": len(in_top20) + len(beyond20),
            "target_beyond_top20": len(beyond20),
            "target_not_in_candidate_pool": len(misses),
        },
        "all_eligible": summarize([row["rank"] for row in rows]),
        "linked_only": summarize([row["rank"] for row in linked]),
        "demographic_prefix_relaxed": summarize([row["relaxed_rank"] for row in linked]),
        "demographic_prefix_recovered": relaxed_recovered,
        "by_n_symptoms": strata,
        "ranking_rules": rule_metrics,
        "candidate_pool": {
            "median": statistics.median(candidate_sizes),
            "p90": candidate_sizes[int(0.9 * (len(candidate_sizes) - 1))],
            "max": max(candidate_sizes),
            "idf_recall_at_k": recall_curve,
        },
        "success_examples": successes[:5],
        "miss_examples": misses[:10],
        "beyond20_examples": beyond20[:10],
        "rows": rows,
    }


def show(value: float | None, *, mrr: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}" if mrr else f"{value:.1%}"


def markdown(result: dict) -> str:
    counts = result["counts"]
    lines = [
        "# 任务1 MedQA 题干到 KG Top-20 正式评测",
        "",
        "只读取题干，不读取选项；用词典在题干中抽取症状，再运行当前 IDF + 间接边检索。",
        "",
        f"- 符合条件的诊断题：{counts['eligible']}",
        f"- 至少链接到一个症状：{counts['with_symptom_mentions']}（{counts['coverage']:.1%}）",
        f"- 未链接到症状：{counts['without_symptom_mentions']}",
        f"- 正确疾病进入候选池：{counts['target_in_candidate_pool']}；其中排在 20 名以后：{counts['target_beyond_top20']}",
        f"- 已链接症状但正确疾病不在候选池：{counts['target_not_in_candidate_pool']}",
        "",
        "| 分母 | N | Hit@1 | Hit@5 | Recall@20 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in (
        ("全部符合条件题目", result["all_eligible"]),
        ("成功链接症状的题目", result["linked_only"]),
        ("已链接题，人口学前缀放宽（辅助分析）", result["demographic_prefix_relaxed"]),
    ):
        lines.append(
            f"| {label} | {row['n']} | {show(row['hit1'])} | {show(row['hit5'])} | "
            f"{show(row['recall20'])} | {show(row['mrr'], mrr=True)} |"
        )
    lines += [
        "",
        "## 按题干链接到的症状数分层",
        "",
        "| 症状数 | N | Hit@1 | Hit@5 | Recall@20 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in result["by_n_symptoms"].items():
        lines.append(
            f"| {label} | {row['n']} | {show(row['hit1'])} | {show(row['hit5'])} | "
            f"{show(row['recall20'])} | {show(row['mrr'], mrr=True)} |"
        )
    lines += [
        "",
        "## 固定候选池的排序规则对比",
        "",
        "| 分母 | 规则 | N | Hit@1 | Hit@5 | Recall@20 | MRR |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"linked": "全部已链接题", "candidate_covered": "正确疾病已进入候选池"}
    for scope, rules in result["ranking_rules"].items():
        for rule, row in rules.items():
            lines.append(
                f"| {labels[scope]} | {rule} | {row['n']} | {show(row['hit1'])} | "
                f"{show(row['hit5'])} | {show(row['recall20'])} | {show(row['mrr'], mrr=True)} |"
            )
    pool = result["candidate_pool"]
    lines += [
        "",
        "## 候选规模与 IDF Recall@K",
        "",
        f"已链接题的候选数中位数 {pool['median']:.0f}，P90={pool['p90']}，最大值={pool['max']}。",
        "",
        "| K | 5 | 10 | 20 | 50 | 100 | 200 | 500 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| Recall@K | "
        + " | ".join(show(pool["idf_recall_at_k"][str(k)]) for k in (5, 10, 20, 50, 100, 200, 500))
        + " |",
    ]
    lines += ["", "## 成功例（固定按题目顺序取前 5 条）", ""]
    for row in result["success_examples"]:
        lines.append(
            f"- {row['id']}：症状={row['symptoms']}；答案={row['answer']}；排名={row['rank']}；"
            f"Top-5={row['top5']}"
        )
    lines += ["", "## 严格 Top-20 未命中但人口学前缀放宽后命中", ""]
    for row in result["demographic_prefix_recovered"]:
        lines.append(
            f"- {row['id']}：答案={row['answer']}；放宽排名={row['relaxed_rank']}；Top-5={row['top5']}"
        )
    lines += ["", "## 进入候选池但排在 20 名以后（固定前 10 条）", ""]
    for row in result["beyond20_examples"]:
        lines.append(
            f"- {row['id']}：症状={row['symptoms']}；答案={row['answer']}；完整排名={row['rank']}；"
            f"候选数={row['n_candidates']}；Top-5={row['top5']}"
        )
    lines += ["", "## 未召回例（固定按题目顺序取前 10 条）", ""]
    for row in result["miss_examples"]:
        lines.append(
            f"- {row['id']}：症状={row['symptoms']}；答案={row['answer']}；Top-5={row['top5']}"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.dataset)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    args.report.write_text(markdown(result), "utf-8")
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
