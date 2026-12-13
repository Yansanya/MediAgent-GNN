#!/usr/bin/env python3
"""MedQA 完整题干 → 症状原文 → 实体链接 → 疾病候选的三链路正式评测。"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT, load_models
from mediagent_gnn.files import read_jsonl
from mediagent_gnn.kg_bench import strip_suffix
from mediagent_gnn.kg_index import KnowledgeGraph
from mediagent_gnn.llm.client import LLMClient
from mediagent_gnn.symptom_extract import ExtractionRecord, SymptomExtractor


METHODS = ("lexical", "llm_lexical", "llm_semantic")
METHOD_LABELS = {
    "lexical": "题干词典抽取",
    "llm_lexical": "LLM 原文抽取 + 词典链接",
    "llm_semantic": "LLM 原文抽取 + 任务感知语义链接",
}


def target_ids(graph: KnowledgeGraph, answer: str) -> set[str]:
    wanted = strip_suffix(answer)
    return {
        match.entity
        for match in graph.find(answer, ("Disease",), limit=20, semantic=False)
        if strip_suffix(match.name) == wanted
    }


def link_phrases(graph: KnowledgeGraph, phrases: list[str], *, semantic: bool) -> tuple[list, list]:
    groups = []
    records = []
    for phrase in phrases:
        matches = graph.find(phrase, ("Symptom",), limit=3, semantic=semantic)
        records.append(
            {
                "phrase": phrase,
                "matches": [
                    {
                        "id": match.entity,
                        "name": match.name,
                        "kind": match.kind,
                        "score": match.score,
                        "matched_form": match.matched_form,
                    }
                    for match in matches
                ],
            }
        )
        if matches:
            groups.append([(match.entity, match.name) for match in matches])
    return groups, records


def lexical_groups(graph: KnowledgeGraph, question: str) -> tuple[list, list]:
    mentions = graph.mentions(question, ("Symptom",), limit=50)
    groups = [[(match.entity, match.name)] for match in mentions]
    records = [
        {"phrase": match.name, "matches": [{"id": match.entity, "name": match.name, "kind": match.kind}]}
        for match in mentions
    ]
    return groups, records


def disease_rank(graph: KnowledgeGraph, targets: set[str], groups: list) -> tuple[int | None, list[str]]:
    scores, _ = graph.weigh(groups)
    ranked = sorted(
        scores,
        key=lambda disease: (-scores[disease], graph.symptom_count.get(disease, 0), disease),
    )
    target_names = {strip_suffix(graph.name_of(target)) for target in targets}
    rank = next(
        (
            index
            for index, disease in enumerate(ranked, 1)
            if strip_suffix(graph.name_of(disease)) in target_names
        ),
        None,
    )
    return rank, [graph.name_of(disease) for disease in ranked[:5]]


def summarize(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "n": n,
        "hit1": sum(rank == 1 for rank in ranks) / n if n else None,
        "hit5": sum(rank is not None and rank <= 5 for rank in ranks) / n if n else None,
        "recall20": sum(rank is not None and rank <= 20 for rank in ranks) / n if n else None,
        "mrr": sum(1 / rank if rank else 0 for rank in ranks) / n if n else None,
        "not_recalled": sum(rank is None for rank in ranks),
    }


def extract_all(tasks: list[dict], extractor: SymptomExtractor, workers: int) -> dict[str, dict]:
    def one(task: dict) -> tuple[str, dict]:
        try:
            record = extractor.extract(task["input"]["question"])
            return task["id"], {
                "phrases": list(record.phrases),
                "rejected": list(record.rejected),
                "usage": record.usage,
                "latency_s": record.latency_s,
                "cached": record.cached,
                "raw_arguments": record.raw_arguments,
                "error": None,
            }
        except Exception as error:  # 单题失败留痕，缓存使正式实验可安全续跑
            return task["id"], {
                "phrases": [],
                "rejected": [],
                "usage": {},
                "latency_s": 0.0,
                "cached": False,
                "raw_arguments": "",
                "error": f"{type(error).__name__}: {error}",
            }

    results = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, task) for task in tasks]
        for number, future in enumerate(as_completed(futures), 1):
            task_id, record = future.result()
            results[task_id] = record
            if number % 25 == 0 or number == len(tasks):
                print(f"  已抽取 {number:,}/{len(tasks):,}", flush=True)
    return results


def run(dataset: Path, client: LLMClient) -> dict:
    graph = KnowledgeGraph.load(semantic=True)
    tasks = [
        task
        for task in read_jsonl(dataset)
        if task["meta"]["question_type"] == "诊断"
        and "answer_disease" in task["meta"]["subsets"]
    ]
    extractions = extract_all(tasks, SymptomExtractor(client), client.config.max_concurrency)
    rows = []
    for task in tasks:
        question = task["input"]["question"]
        answer = task["gold"]["answer_text"]
        targets = target_ids(graph, answer)
        extraction = extractions[task["id"]]
        phrases = extraction["phrases"]

        lexical, lexical_links = lexical_groups(graph, question)
        llm_lexical, llm_lexical_links = link_phrases(graph, phrases, semantic=False)
        llm_semantic, llm_semantic_links = link_phrases(graph, phrases, semantic=True)
        method_groups = {
            "lexical": (lexical, lexical_links),
            "llm_lexical": (llm_lexical, llm_lexical_links),
            "llm_semantic": (llm_semantic, llm_semantic_links),
        }
        methods = {}
        for method, (groups, links) in method_groups.items():
            rank, top5 = disease_rank(graph, targets, groups) if targets else (None, [])
            methods[method] = {
                "n_linked_phrases": len(groups),
                "links": links,
                "rank": rank,
                "top5": top5,
            }
        rows.append(
            {
                "id": task["id"],
                "question": question,
                "answer": answer,
                "target_ids": sorted(targets),
                "extraction": extraction,
                "methods": methods,
            }
        )

    scored = [row for row in rows if row["target_ids"]]
    metrics = {}
    for method in METHODS:
        ranks = [row["methods"][method]["rank"] for row in scored]
        linked = [row for row in scored if row["methods"][method]["n_linked_phrases"]]
        metrics[method] = {
            **summarize(ranks),
            "question_coverage": len(linked) / len(scored) if scored else None,
            "linked_only": summarize([row["methods"][method]["rank"] for row in linked]),
        }

    accepted = sum(len(row["extraction"]["phrases"]) for row in rows)
    rejected = sum(len(row["extraction"]["rejected"]) for row in rows)
    latencies = [row["extraction"]["latency_s"] for row in rows if not row["extraction"]["cached"]]
    usage_keys = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_prompt_tokens")
    extraction_summary = {
        "questions": len(rows),
        "with_phrases": sum(bool(row["extraction"]["phrases"]) for row in rows),
        "errors": sum(bool(row["extraction"]["error"]) for row in rows),
        "accepted_phrases": accepted,
        "rejected_nonverbatim": rejected,
        "rejected_rate": rejected / (accepted + rejected) if accepted + rejected else 0.0,
        "noncached_latency_median_s": statistics.median(latencies) if latencies else 0.0,
        "usage": {
            key: sum(row["extraction"]["usage"].get(key, 0) for row in rows) for key in usage_keys
        },
    }
    gains = [
        row
        for row in scored
        if (row["methods"]["lexical"]["rank"] or 10**9)
        > (row["methods"]["llm_semantic"]["rank"] or 10**9)
    ]
    harms = [
        row
        for row in scored
        if (row["methods"]["lexical"]["rank"] or 10**9)
        < (row["methods"]["llm_semantic"]["rank"] or 10**9)
    ]
    return {
        "protocol": {
            "dataset": str(dataset),
            "filter": "question_type=诊断 and answer_disease",
            "extractor_input": "question stem only; options and gold excluded",
            "methods": list(METHODS),
            "disease_ranking": "existing IDF with indirect symptom edges",
        },
        "counts": {
            "eligible": len(rows),
            "target_linkable": len(scored),
            "target_unlinkable": len(rows) - len(scored),
        },
        "extraction": extraction_summary,
        "metrics": metrics,
        "gain_examples": gains[:10],
        "harm_examples": harms[:10],
        "rows": rows,
    }


def pct(value) -> str:
    return "—" if value is None else f"{value:.2%}"


def markdown(result: dict, model: dict) -> str:
    counts, extraction = result["counts"], result["extraction"]
    lines = [
        "# MedQA 自由文本症状抽取与图谱预检索正式实验",
        "",
        "抽取器只读取题干，不读取选项和标准答案；三组共用现有 IDF 疾病排序。",
        "",
        f"- 模型：`{model['model']}`（`{model['name']}`）",
        f"- 符合条件题目：{counts['eligible']}；答案疾病可链接：{counts['target_linkable']}；不可链接：{counts['target_unlinkable']}。",
        f"- 抽取到至少一个原文症状：{extraction['with_phrases']}/{extraction['questions']}。",
        f"- 接受原文片段：{extraction['accepted_phrases']}；拒绝非原文生成：{extraction['rejected_nonverbatim']}（{extraction['rejected_rate']:.2%}）。",
        f"- API 错误：{extraction['errors']}；非缓存调用延迟中位数：{extraction['noncached_latency_median_s']:.2f}s。",
        "",
        "| 链路 | N | 题目覆盖率 | Hit@1 | Hit@5 | Recall@20 | MRR | 未召回 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        row = result["metrics"][method]
        lines.append(
            f"| {METHOD_LABELS[method]} | {row['n']} | {pct(row['question_coverage'])} | "
            f"{pct(row['hit1'])} | {pct(row['hit5'])} | {pct(row['recall20'])} | "
            f"{row['mrr']:.3f} | {row['not_recalled']} |"
        )
    base = result["metrics"]["lexical"]
    full = result["metrics"]["llm_semantic"]
    accepted = (
        full["hit5"] > base["hit5"] or full["recall20"] > base["recall20"]
    ) and extraction["errors"] == 0
    lines += [
        "",
        f"- 预设验收结论：{'通过' if accepted else '未通过'}。",
        "",
        "## 解释边界",
        "",
        "- `llm_lexical - lexical` 主要反映自由文本症状跨度抽取带来的变化。",
        "- `llm_semantic - llm_lexical` 主要反映本轮任务感知实体链接带来的变化。",
        "- MedQA 是选择题数据，不是人工标注的症状 NER 数据；疾病召回提升不能等同于症状抽取逐项正确。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", default="gateway-deepseek")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--api-key-file",
        type=Path,
        help="只包含密钥的文件；不写时沿用项目 .env 的 TONGJI_AGI_API_KEY",
    )
    parser.add_argument("--proxy", default="")
    args = parser.parse_args()

    if args.api_key_file is not None:
        os.environ["TONGJI_AGI_API_KEY"] = args.api_key_file.read_text("utf-8").strip()
    if args.proxy:
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["HTTP_PROXY"] = args.proxy
    config = load_models()[args.model]
    client = LLMClient(config, cache_dir=PROJECT_ROOT / "runs" / "cache")
    result = run(args.dataset, client)
    result["model"] = config.public_dict()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    (args.out / "report.md").write_text(markdown(result, config.public_dict()), "utf-8")
    print(args.out / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
