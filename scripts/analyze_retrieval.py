#!/usr/bin/env python3
"""图谱检索的两项实测：按症状筛查该用哪种打分；评测集里的名称有多少能对上图谱。

用法:
    uv run python -I scripts/analyze_retrieval.py

第一项：把疾病自身的症状当作查询，比较三种打分下真实疾病排进前 1、前 5 的比例。
第二项：MedQA 选择题的选项和陈述核对的说法，依次经过词典、模糊、包含几层（不含语义层），
        统计各层对上多少，对不上的按题型列出样例。
结果写入 reports/data_analysis/kg_retrieval.md。固定随机种子，连续运行的结果一致。
"""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.files import read_jsonl
from mediagent_gnn.kg import normalize_name
from mediagent_gnn.kg_index import KG_DIR, MATCH_LABELS, SEARCH_TYPES, KnowledgeGraph
from mediagent_gnn.report import frac, md_table

REPORT_FILE = PROJECT_ROOT / "reports" / "data_analysis" / "kg_retrieval.md"
EVAL_DIR = PROJECT_ROOT / "data" / "processed" / "eval"
# 每个查询取几个症状；10 是每种疾病的症状上限，相当于全部
QUERY_SIZES = ((1, "1 个"), (2, "2 个"), (3, "3 个"), (10, "全部"))
RULES = {"overlap": "重叠计数", "idf": "逆频率加权", "cosine": "余弦"}
PART_WEIGHT = 0.5  # 间接关联的症状算半个
LAYERS = ("name", "alias", "colloquial", "fuzzy", "contain")
NON_ENTITY_PREFIX = ("以上", "上述", "均是", "均不是", "都不", "都是")
MISS_SAMPLES = {"诊断": 60, "治疗": 30, "其他": 20}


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
) -> list:
    """每个查询是（真实疾病，查询里的几个症状）。

    split 为 True 时模拟病人把复合症状拆开说：图谱里某种疾病的症状写的是「发热伴寒战」，
    病人说的是「发烧」「寒战」。只在有拆出片段的疾病里抽。
    """
    rng = random.Random(seed)
    splittable = {disease for disease, _ in links}
    pool = sorted(
        disease
        for disease, count in graph.symptom_count.items()
        if count and (not split or disease in splittable)
    )
    queries = []
    for _ in range(n_queries):
        disease = rng.choice(pool)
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


def screening_section(graph: KnowledgeGraph, links: dict, n_queries: int) -> list[str]:
    # 每种规模只抽一次查询，几种打分用同一批，才好比
    written = {size: sample_queries(graph, size, n_queries, 0, links) for size, _ in QUERY_SIZES}
    split = {
        size: sample_queries(graph, size, n_queries, 0, links, split=True)
        for size, _ in QUERY_SIZES
    }
    settings = [(rule, written, False, RULES[rule], "照图谱的写法") for rule in RULES]
    settings += [
        ("idf", written, True, RULES["idf"], "照图谱的写法"),
        ("idf", split, False, RULES["idf"], "把复合症状拆开说"),
        ("idf", split, True, RULES["idf"], "把复合症状拆开说"),
    ]
    rows = []
    for rule, queries, part, rule_label, how in settings:
        for size, size_label in QUERY_SIZES:
            hit1, hit5, tied = evaluate(graph, rule, queries[size], part=part)
            rows.append(
                [
                    rule_label,
                    how,
                    "算上" if part else "不算",
                    size_label,
                    frac(hit1),
                    frac(hit5),
                    f"{tied:.1f}",
                ]
            )
    return [
        "## 一、按症状筛查：三种打分的比较",
        "",
        (
            f"把疾病自身的症状当作查询，每种情况 {n_queries:,} 次，固定随机种子。"
            "「把复合症状拆开说」是把图谱里的「发热伴寒战」换成病人嘴里的「发烧」「寒战」，"
            "只在有复合症状的疾病里抽。并列时症状少的疾病排前面；"
            "名称只差「症」「病」一个字的，算作同一个病。"
        ),
        "",
        md_table(
            [
                "打分",
                "查询怎么写",
                "间接症状",
                "查询的症状数",
                "真实疾病排第 1",
                "进前 5",
                "并列最高的疾病数（平均）",
            ],
            rows,
        ),
        "",
    ]


def is_entity_option(text: str) -> bool:
    return not text.strip().startswith(NON_ENTITY_PREFIX)


def layer_of(matches: list) -> str:
    return matches[0].kind if matches else "none"


def linking_section(graph: KnowledgeGraph) -> list[str]:
    tasks = read_jsonl(EVAL_DIR / "medqa_mcq.jsonl")
    option_layers = Counter()  # 选项对上疾病靠的是哪一层
    option_any = Counter()  # 选项能否对上任意图谱实体
    questions = Counter()  # 题型 -> 题数
    answer_layers = defaultdict(Counter)  # 题型 -> 答案对上疾病靠的是哪一层
    all_disease = Counter()  # 题型 -> 四个选项都对上疾病的题数
    misses = defaultdict(list)  # 题型 -> 对不上的答案
    for task in tasks:
        qtype = task["meta"]["question_type"]
        questions[qtype] += 1
        kinds = {}
        for letter, text in sorted(task["input"]["options"].items()):
            if not is_entity_option(text):
                kinds[letter] = "skip"
                continue
            kinds[letter] = layer_of(graph.find(text, ("Disease",), semantic=False))
            option_layers[kinds[letter]] += 1
            found_any = graph.find(text, SEARCH_TYPES, semantic=False)
            option_any["对上" if found_any else "对不上"] += 1
        answer_kind = kinds[task["gold"]["answer_key"]]
        if answer_kind != "skip":
            answer_layers[qtype][answer_kind] += 1
            if answer_kind == "none" and len(misses[qtype]) < MISS_SAMPLES.get(qtype, 0):
                misses[qtype].append(task["gold"]["answer_text"])
        real = [kind for kind in kinds.values() if kind != "skip"]
        if real and all(kind in LAYERS for kind in real):
            all_disease[qtype] += 1

    total_options = sum(option_layers.values())
    layer_rows = [
        [
            MATCH_LABELS.get(kind) if kind != "none" else "对不上",
            f"{option_layers[kind]:,}",
            frac(option_layers[kind] / total_options),
        ]
        for kind in (*LAYERS, "none")
    ]
    answer_rows = []
    for qtype in sorted(questions):
        layers = answer_layers[qtype]
        answer_rows.append(
            [
                qtype,
                f"{questions[qtype]:,}",
                f"{sum(layers[kind] for kind in LAYERS):,}",
                f"{layers['name']:,}",
                f"{layers['alias'] + layers['colloquial']:,}",
                f"{layers['fuzzy'] + layers['contain']:,}",
                f"{all_disease[qtype]:,}",
            ]
        )
    total = Counter()
    for layers in answer_layers.values():
        total.update(layers)
    answer_rows.append(
        [
            "合计",
            f"{sum(questions.values()):,}",
            f"{sum(total[kind] for kind in LAYERS):,}",
            f"{total['name']:,}",
            f"{total['alias'] + total['colloquial']:,}",
            f"{total['fuzzy'] + total['contain']:,}",
            f"{sum(all_disease.values()):,}",
        ]
    )

    facts = read_jsonl(EVAL_DIR / "fact_check.jsonl")
    related = Counter()
    for task in facts:
        text = f"{task['input'].get('topic', '')}\n{task['input']['statement']}"
        related["出现图谱实体" if graph.mentions(text, SEARCH_TYPES) else "没有出现"] += 1

    lines = [
        "## 二、评测集里的名称能对上图谱多少",
        "",
        "只走前四层字面匹配，不含语义层。",
        "",
        f"### 选择题（{len(tasks):,} 题）",
        "",
        md_table(["选项怎样对上图谱里的疾病", "选项数", "占实体类选项的比例"], layer_rows),
        "",
        md_table(
            ["选项能否对上任意图谱实体（疾病、症状、药品）", "选项数"],
            [[label, f"{count:,}"] for label, count in sorted(option_any.items())],
        ),
        "",
        md_table(
            [
                "题型",
                "题数",
                "答案对上图谱疾病",
                "其中靠规范名",
                "其中靠别名或口语说法",
                "其中靠模糊或包含",
                "四个选项都对上疾病",
            ],
            answer_rows,
        ),
        "",
        f"### 陈述核对（{len(facts):,} 条）",
        "",
        md_table(
            ["话题或说法里是否出现图谱实体", "条数"],
            [[label, f"{count:,}"] for label, count in sorted(related.items())],
        ),
        "",
    ]
    if misses:
        lines += [
            "### 对不上的答案样例",
            "",
            (
                "答案是图谱里的疾病却在前四层都对不上的题，按题型各列出若干个，"
                "用来看是图谱里没有这种病，还是叫法不同："
            ),
            "",
        ]
        for qtype in sorted(misses):
            lines.append(f"- **{qtype}**：{'、'.join(misses[qtype])}")
        lines.append("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n-queries", type=int, default=1000, help="每种情况抽多少个查询")
    parser.add_argument("--report", type=Path, default=REPORT_FILE)
    args = parser.parse_args()

    graph = KnowledgeGraph.load(semantic=False)
    lines = [
        "# 图谱检索实测",
        "",
        "由 `scripts/analyze_retrieval.py` 生成，数字来自清洗后的图谱和两个评测集。",
        "",
        *screening_section(graph, part_links(KG_DIR), args.n_queries),
        *linking_section(graph),
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), "utf-8")
    print(f"写入 {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
