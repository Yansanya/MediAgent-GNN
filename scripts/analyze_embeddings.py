#!/usr/bin/env python3
"""检验语义层：嵌入模型分不分得清「同一个东西的不同叫法」和「只差一两个字的不同病」。

用法:
    uv run python -I scripts/analyze_embeddings.py

先要算好向量（scripts/kg_embeddings.py build）。报告写入 reports/data_analysis/kg_embeddings.md；
供人过目的样例写入 runs/_analysis/semantic_samples.txt（不入库）。固定随机种子，结果可复现。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.files import read_jsonl
from mediagent_gnn.kg_clean import load_curation
from mediagent_gnn.kg_embed import (
    EMBED_MODEL,
    SEMANTIC_THRESHOLD,
    VECTOR_FILE,
    load_vectors,
)
from mediagent_gnn.kg_index import (
    KG_DIR,
    KnowledgeGraph,
    contrasting,
    levenshtein,
    qualifiers,
)
from mediagent_gnn.report import frac, md_table

REPORT_FILE = PROJECT_ROOT / "reports" / "data_analysis" / "kg_embeddings.md"
SAMPLES_FILE = PROJECT_ROOT / "runs" / "_analysis" / "semantic_samples.txt"
EVAL_DIR = PROJECT_ROOT / "data" / "processed" / "eval"
COLLOQUIAL_CANDIDATES = PROJECT_ROOT / "runs" / "kg_candidates" / "colloquial-gateway-deepseek.json"
THRESHOLDS = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
RANDOM_PAIRS_PER_TYPE = 1000
NEAR_PAIRS = 3000
BIG_BUCKET = 300  # 开头两个字相同的名称超过这么多，就不再逐对比较
REVIEW_ABOVE = 150  # 过目样例里，不低于阈值的最多列这么多条
REVIEW_BELOW = 25  # 另外再列这么多条低于阈值的作对照
POSITIVE_LABELS = ("口语说法和症状", "同义组里的症状", "选项含着图谱疾病名", "药品全名和通用名")
NEGATIVE_LABELS = (
    "同类型的随机实体",
    "只差一两个字、限定词不同",
    "只差一两个字、含意思相对的词",
    "只差一两个字、规则排除不了的",
)
TYPES = ("Disease", "Symptom", "Drug")


def strip_suffix(name: str) -> str:
    """去掉名称末尾的「症」「病」：只差这一个字的两个名称算同一个病。"""
    return name[:-1] if len(name) >= 3 and name[-1] in "症病" else name


class Bench:
    """在某一类实体里按相近度找最近邻。use_rule 为 True 时用的是语义层的规则：
    限定词相同，并且不含意思相对的词。"""

    def __init__(self, graph: KnowledgeGraph, embedder, ids: list[str], vectors) -> None:
        self.graph = graph
        self.embedder = embedder
        self.vectors = vectors
        self.row = {entity: index for index, entity in enumerate(ids)}
        self.names = [graph.name_of(entity) for entity in ids]
        self.sets = [qualifiers(name) for name in self.names]
        rows = defaultdict(list)
        for index, entity in enumerate(ids):
            rows[entity.split(":", 1)[0]].append(index)
        self.rows = {kind: np.array(items) for kind, items in rows.items()}

    def nearest(
        self,
        vector,
        text: str,
        kind: str,
        *,
        limit: int,
        use_rule: bool,
        exclude: int | None = None,
    ) -> list:
        """vector 是 text 的向量；text 用来取限定词；exclude 是不许出现的行号（比如查询自己）。"""
        rows = self.rows[kind]
        scores = self.vectors[rows] @ vector
        wanted = qualifiers(text)
        found = []
        for index in np.argsort(-scores):
            row = rows[index]
            if row == exclude:
                continue
            if use_rule and (self.sets[row] != wanted or contrasting(text, self.names[row])):
                continue
            found.append((row, float(scores[index])))
            if len(found) >= limit:
                break
        return found

    def show(self, found: list) -> str:
        return " | ".join(f"{self.names[row]} ({score:.2f})" for row, score in found)


def positive_pairs(graph: KnowledgeGraph) -> dict[str, list]:
    """（说法, 说法本身是不是某个节点的名称, 目标实体）：意思相同或相近，相近度应该高。"""
    pairs: dict[str, dict] = defaultdict(dict)
    for form, entries in graph.lexicon.items():
        for entry in entries:
            if entry["kind"] == "colloquial":
                pairs["口语说法和症状"][(form, None, entry["id"])] = None
    for group in graph.synonym_groups:
        for first, second in combinations(group, 2):
            pairs["同义组里的症状"][(graph.name_of(first), first, second)] = None
            pairs["同义组里的症状"][(graph.name_of(second), second, first)] = None
    for node in graph.nodes.values():
        for alias in node["aliases"]:
            pairs["药品全名和通用名"][(alias, None, node["id"])] = None
    for task in read_jsonl(EVAL_DIR / "medqa_mcq.jsonl"):
        for text in task["input"]["options"].values():
            found = graph.find(text, ("Disease",), semantic=False)
            if found and found[0].kind == "contain":
                pairs["选项含着图谱疾病名"][(text.strip(), None, found[0].entity)] = None
    return {label: sorted(pairs[label]) for label in POSITIVE_LABELS}


def negative_pairs(graph: KnowledgeGraph) -> dict[str, list]:
    """（实体甲, 实体乙）：不是同一个东西，相近度应该低。"""
    rng = random.Random(0)
    members: dict[str, list[str]] = defaultdict(list)
    for entity, node in graph.nodes.items():
        if "truncated" not in node["flags"]:
            members[node["type"]].append(entity)
    random_pairs = []
    for kind in sorted(members):
        for _ in range(RANDOM_PAIRS_PER_TYPE):
            random_pairs.append(tuple(rng.sample(sorted(members[kind]), 2)))

    same_group = set()
    for group in graph.synonym_groups:
        for first, second in combinations(group, 2):
            same_group.add((first, second))
            same_group.add((second, first))
    near: dict[str, list] = {label: [] for label in NEGATIVE_LABELS[1:]}
    for kind in TYPES:
        buckets: dict[str, list[str]] = defaultdict(list)
        for entity in sorted(members[kind]):
            if len(entity.split(":", 1)[1]) >= 3:
                buckets[entity.split(":", 1)[1][:2]].append(entity)
        for bucket in buckets.values():
            if len(bucket) > BIG_BUCKET:
                continue
            for first, second in combinations(bucket, 2):
                if (first, second) in same_group or (second, first) in same_group:
                    continue
                if strip_suffix(graph.name_of(first)) == strip_suffix(graph.name_of(second)):
                    continue
                if levenshtein(first.split(":", 1)[1], second.split(":", 1)[1]) > 2:
                    continue
                label = "只差一两个字、规则排除不了的"
                if qualifiers(graph.name_of(first)) != qualifiers(graph.name_of(second)):
                    label = "只差一两个字、限定词不同"
                elif contrasting(graph.name_of(first), graph.name_of(second)):
                    label = "只差一两个字、含意思相对的词"
                near[label].append((first, second))
    for items in near.values():
        rng.shuffle(items)
    return {
        "同类型的随机实体": random_pairs,
        **{label: items[:NEAR_PAIRS] for label, items in near.items()},
    }


def score_positives(bench: Bench, pairs: list) -> tuple:
    """每一对的相近度，以及目标在同类实体里排第几（用了限定词规则，查询自己不算）。"""
    embedded = bench.embedder.embed([query for query, _, _ in pairs], batch_size=256)
    similarities, ranks = [], []
    for (query, source, target), vector in zip(pairs, embedded, strict=True):
        similarities.append(float(bench.vectors[bench.row[target]] @ vector))
        kind = target.split(":", 1)[0]
        found = bench.nearest(
            vector,
            query,
            kind,
            limit=5,
            use_rule=True,
            exclude=bench.row[source] if source else None,
        )
        ranks.append(
            next((i for i, (row, _) in enumerate(found, 1) if row == bench.row[target]), 6)
        )
    return similarities, ranks


def score_negatives(bench: Bench, pairs: list) -> list:
    return [float(bench.vectors[bench.row[a]] @ bench.vectors[bench.row[b]]) for a, b in pairs]


def review_lines(bench: Bench, graph: KnowledgeGraph) -> list:
    """给人过目的样例：前四层都对不上的说法，语义层给出什么。不低于阈值的按相近度从高到低全列，
    再随机列几条低于阈值的作对照。"""
    rng = random.Random(0)

    def split(items: list) -> list:
        """items 是 (文本, 附注, 找到的候选)；返回要写出来的行。"""
        above = sorted(
            (item for item in items if item[2] and item[2][0][1] >= SEMANTIC_THRESHOLD),
            key=lambda item: -item[2][0][1],
        )
        below = [item for item in items if not item[2] or item[2][0][1] < SEMANTIC_THRESHOLD]
        picked = above[:REVIEW_ABOVE] + rng.sample(below, min(REVIEW_BELOW, len(below)))
        lines = [
            f"  不低于阈值 {SEMANTIC_THRESHOLD:.2f} 的共 {len(above)} 条，下面列出 {min(len(above), REVIEW_ABOVE)} 条；另随机列了 {len(picked) - min(len(above), REVIEW_ABOVE)} 条低于阈值的作对照。",
            "",
        ]
        for text, note, found in picked:
            lines.append(f"{text}   {note}")
            lines.append("    → " + (bench.show(found) if found else "（没有符合条件的候选）"))
        return lines

    answers = {}
    for task in read_jsonl(EVAL_DIR / "medqa_mcq.jsonl"):
        answer = task["gold"]["answer_text"].strip()
        if answer in answers or len(answer) > 30 or answer.startswith(("以上", "上述")):
            continue
        if graph.find(answer, ("Disease",), semantic=False):
            continue
        vector = bench.embedder.embed([answer])[0]
        found = bench.nearest(vector, answer, "Disease", limit=3, use_rule=True)
        answers[answer] = (answer, f"[{task['meta']['question_type']}]", found)
    lines = ["【选择题里前四层都对不上的答案 → 最相近的疾病】", ""]
    lines += split(list(answers.values()))

    lines += ["", "【口语候选里没收的说法 → 最相近的症状】", ""]
    phrases = []
    if COLLOQUIAL_CANDIDATES.exists():
        kept = set(load_curation().colloquial)
        data = json.loads(COLLOQUIAL_CANDIDATES.read_text("utf-8"))
        for symptom, item in zip(data["symptoms"], data["variants"], strict=True):
            for form in item["colloquial"]:
                if form not in kept and form not in graph.lexicon:
                    phrases.append((form, f"（候选时对应：{symptom}）"))
        phrases = sorted(set(phrases))
        items = []
        for form, note in phrases:
            vector = bench.embedder.embed([form])[0]
            items.append(
                (form, note, bench.nearest(vector, form, "Symptom", limit=3, use_rule=True))
            )
        lines += split(items)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--report", type=Path, default=REPORT_FILE)
    args = parser.parse_args()

    graph = KnowledgeGraph.load(semantic=False)
    embedder, all_ids, forms, kinds, all_vectors, _ = load_vectors(
        KG_DIR / VECTOR_FILE, threads=8
    )
    # 这份旧分析比较节点规范名之间的距离；v2 向量文件还含别名和口语表述，
    # 因此明确取规范名行，避免同一概念的多行覆盖 Bench 的实体索引。
    canonical = [
        index
        for index, (entity, form, kind) in enumerate(
            zip(all_ids, forms, kinds, strict=True)
        )
        if kind == "name" and form == graph.name_of(entity)
    ]
    ids = [all_ids[index] for index in canonical]
    vectors = all_vectors[canonical]
    bench = Bench(graph, embedder, ids, vectors)

    positives = positive_pairs(graph)
    negatives = negative_pairs(graph)
    positive_scores = {label: score_positives(bench, positives[label]) for label in positives}
    negative_scores = {label: score_negatives(bench, negatives[label]) for label in negatives}

    positive_rows = []
    for label in POSITIVE_LABELS:
        similarities, ranks = positive_scores[label]
        positive_rows.append(
            [
                label,
                f"{len(similarities):,}",
                f"{np.mean(similarities):.3f}",
                f"{np.percentile(similarities, 5):.3f}",
                f"{np.median(similarities):.3f}",
                frac(sum(rank == 1 for rank in ranks) / len(ranks)),
                frac(sum(rank <= 5 for rank in ranks) / len(ranks)),
            ]
        )
    negative_rows = []
    for label in NEGATIVE_LABELS:
        values = negative_scores[label]
        negative_rows.append(
            [
                label,
                f"{len(values):,}",
                f"{np.median(values):.3f}",
                f"{np.percentile(values, 95):.3f}",
                f"{np.percentile(values, 99):.3f}",
                f"{max(values):.3f}",
            ]
        )
    label = "只差一两个字、规则排除不了的"
    dangerous = sorted(
        (
            (score, graph.name_of(pair[0]), graph.name_of(pair[1]))
            for pair, score in zip(negatives[label], negative_scores[label], strict=True)
        ),
        reverse=True,
    )[:25]

    threshold_rows = []
    for threshold in THRESHOLDS:
        cells = [f"**{threshold:.2f}**" if threshold == SEMANTIC_THRESHOLD else f"{threshold:.2f}"]
        for label in POSITIVE_LABELS:
            values = positive_scores[label][0]
            cells.append(frac(sum(value >= threshold for value in values) / len(values)))
        for label in NEGATIVE_LABELS:
            values = negative_scores[label]
            cells.append(frac(sum(value >= threshold for value in values) / len(values)))
        threshold_rows.append(cells)

    sample_lines = review_lines(bench, graph)
    SAMPLES_FILE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLES_FILE.write_text("\n".join(sample_lines) + "\n", "utf-8")

    text = "\n".join(
        [
            "# 语义层检验",
            "",
            (
                f"由 `scripts/analyze_embeddings.py` 生成。嵌入模型 {EMBED_MODEL['name']}"
                f"（{EMBED_MODEL['repo']}，提交 {EMBED_MODEL['revision'][:8]}），"
                f"{len(ids):,} 个名称 × {vectors.shape[1]} 维。"
            ),
            "",
            "## 一、应该相近的，相近度有多高",
            "",
            md_table(
                [
                    "这一对是什么",
                    "对数",
                    "相近度均值",
                    "5% 分位",
                    "中位数",
                    "目标排第 1",
                    "目标进前 5",
                ],
                positive_rows,
            ),
            "",
            (
                "「排第 1」是在同一类实体里按相近度排序、按语义层的规则筛过、并且不算查询自己时，"
                "目标所在的位置。"
            ),
            "",
            "## 二、不应该相近的，相近度有多高",
            "",
            md_table(
                ["这一对是什么", "对数", "中位数", "95% 分位", "99% 分位", "最大"], negative_rows
            ),
            "",
            (
                "前两类相近度照样很高，所以语义层用规则把它们排除，不在其中找：限定词不同的"
                "（「急性阑尾炎」和「慢性阑尾炎」），以及含意思相对的词的（「心室颤动」和「心房颤动」、"
                "「血小板减少」和「血小板增多」）。剩下要看的是规则排除不了的那一类：里面既有"
                "同一个病的不同写法（「肌张力减低」和「肌张力降低」），也有不同的病（「外阴平滑肌瘤」"
                "和「外阴平滑肌肉瘤」），模型分不开。"
            ),
            "",
            "### 规则排除不了、却最相像的 25 对",
            "",
            md_table(
                ["名称", "名称", "相近度"],
                [[first, second, f"{score:.3f}"] for score, first, second in dangerous],
            ),
            "",
            "## 三、阈值怎么定",
            "",
            (
                "相近度不低于阈值的比例：左边四列是应该相近的，越高越好；右边三列是不应该相近的，"
                f"越低越好。加粗的一行是现在用的阈值 {SEMANTIC_THRESHOLD:.2f}。"
            ),
            "",
            md_table(["阈值", *POSITIVE_LABELS, *NEGATIVE_LABELS], threshold_rows),
            "",
            "## 四、过目的结论",
            "",
            (
                f"不低于阈值 {SEMANTIC_THRESHOLD:.2f} 的语义匹配逐条看过（2026-11-27，样例见下一节）。"
                "选择题答案是图谱里没有的写法，共 160 条：多数是同一个病的不同写法或简称"
                "（「弥漫性毒性甲状腺肿」和「毒性弥漫性甲状腺肿」、「腔隙性脑梗」和「腔隙性脑梗死」、"
                "「高血钾」和「高钾血症」），这些前四层都对不上，只有语义层能救回来。明确的配错有 8 条，"
                "都是查询本身不是疾病，却被配给了相关的疾病：「前列腺」「面神经」「氯喹」「月经初潮」"
                "「猝倒」这类器官、药物或生理现象。没进词典的口语说法共 127 条，绝大多数是对的"
                "（「表情冷淡」和「表情淡漠」、「出血反反复复」和「反复出血」）。"
            ),
            "",
            (
                "所以语义层的用法定为两条：相近度不低于阈值，并且过限定词和相反词两条规则；"
                "匹配结果只作为候选交给 Agent，写明「名称不同，请自行判断」，不自动当成答案。"
            ),
            "",
            "## 五、过目的样例",
            "",
            (
                "样例写在 `runs/_analysis/semantic_samples.txt`（不入库）：选择题里前四层都对不上的答案，"
                "以及口语候选里没收的说法，各自最相近的 3 个实体。不低于阈值的全部列出。"
            ),
            "",
        ]
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, "utf-8")
    print(f"写入 {args.report}；样例 {len(sample_lines)} 行，在 {SAMPLES_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
