"""GNN 排序的参照评测。只用 numpy。

三种测法，每种都和现行打分（kg_screen）在同一批查询上比：
1. 照图谱的写法：疾病自身的 1、2、3、全部症状（含把复合症状拆开说）；
2. 图谱缺边：藏起一部分症状边再训练，用被藏起来的症状提问；
3. 真实题目：MedQA 诊断题里答案在图谱里的题，从题干里认出症状说法。

每种排序都报真实疾病排第 1、进前 5 的比例和 MRR。排序有四种：现行打分；GNN 在全部疾病里排；
GNN 只在现行打分的候选里排（和现行打分同一个范围，才公平）；融合（现行打分定先后、GNN 打破并列，
再接上图谱没对上、GNN 认为相近的疾病，也就是 gnn_rank 工具的顺序）。
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from mediagent_gnn.eval.metrics import paired_bootstrap
from mediagent_gnn.gnn.data import SYMPTOM_RELATION, CoreGraph
from mediagent_gnn.kg_bench import (
    QUERY_SIZES,
    candidates_for,
    part_links,
    retrieval_metrics,
    sample_queries,
    score,
    strip_suffix,
)
from mediagent_gnn.kg_index import KG_DIR, KnowledgeGraph
from mediagent_gnn.task import Task

METHODS = {
    "baseline": "现行打分（kg_screen）",
    "gnn": "GNN，全部疾病里排",
    "gnn_candidates": "GNN，只在现行打分的候选里排",
    "fused": "融合（现行打分定先后，GNN 打破并列）",
    "fused_safe": "保守的融合（顺序和现行打分完全一样，GNN 推断的候选接在后面）",
}


@dataclass(frozen=True)
class QuerySet:
    """一批查询：(真实疾病ID, 查询里的症状ID)。extra_accept 是除名称只差一字的疾病以外，
    也算排对的疾病（比如题目的答案对上了图谱里的好几个疾病）。"""

    name: str
    queries: list[tuple[str, tuple[str, ...]]]
    extra_accept: dict[str, set[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class Split:
    """疾病的下标，分训练、验证、测试三份。没有症状的疾病不在任何一份里。"""

    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


def split_diseases(
    core: CoreGraph, *, seed: int = 0, shares: Sequence[float] = (0.8, 0.1, 0.1)
) -> Split:
    """把有症状的疾病分成三份。名称只差「症」「病」一个字的疾病分在同一份，免得测试集里
    出现训练集里见过的病。按疾病的个数凑够比例，不是按组的个数。"""
    groups: dict[str, list[int]] = defaultdict(list)
    for row in core.disease_rows:
        if core.symptoms_of[row]:
            groups[strip_suffix(core.ids[row].split(":", 1)[1])].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    total = sum(len(groups[key]) for key in keys)
    buckets: list[list[int]] = [[] for _ in shares]
    fills = np.cumsum(shares) * total
    for key in keys:
        filled = 0  # 到这一份为止累计了多少个疾病
        for bucket, fill in zip(buckets, fills):
            filled += len(bucket)
            if filled < fill:
                bucket.extend(groups[key])
                break
    return Split(*(np.array(sorted(rows), dtype=np.int64) for rows in buckets))


def twin_groups(core: CoreGraph) -> dict[int, np.ndarray]:
    """疾病下标 -> 和它名称只差一个字的疾病的下标（含自己）。"""
    groups: dict[str, list[int]] = defaultdict(list)
    for row in core.disease_rows:
        groups[strip_suffix(core.ids[row].split(":", 1)[1])].append(row)
    return {
        row: np.array(sorted(rows), dtype=np.int64) for rows in groups.values() for row in rows
    }


def diseases_with_symptoms(graph: KnowledgeGraph) -> list[str]:
    return sorted(d for d, count in graph.symptom_count.items() if count)


# ---- 三种测法的查询 ----


def written_queries(
    graph: KnowledgeGraph, diseases: Sequence[str], *, n_queries: int = 1000, seed: int = 0
) -> list[QuerySet]:
    """照图谱的写法：在给定疾病里抽查询。拆开说的只在这些疾病里有复合症状的那些里抽。"""
    links = part_links(KG_DIR)
    sets = [
        QuerySet(
            f"written-{size}",
            sample_queries(graph, size, n_queries, seed, links, pool=diseases),
        )
        for size, _ in QUERY_SIZES
    ]
    sets += [
        QuerySet(
            f"split-{size}",
            sample_queries(graph, size, n_queries, seed, links, split=True, pool=diseases),
        )
        for size, _ in QUERY_SIZES
    ]
    return sets


def one_query_per_disease(
    graph: KnowledgeGraph, diseases: Sequence[str], *, seed: int = 0
) -> dict[int, list]:
    """每种疾病每个规模一条查询，训练时用它算验证集上的成绩。"""
    rng = random.Random(seed)
    queries: dict[int, list] = {size: [] for size, _ in QUERY_SIZES}
    for disease in diseases:
        symptoms = sorted(graph.out.get(disease, {}).get(SYMPTOM_RELATION, ()))
        if not symptoms:
            continue
        for size, _ in QUERY_SIZES:
            picked = rng.sample(symptoms, min(size, len(symptoms)))
            queries[size].append((disease, tuple(sorted(picked))))
    return queries


def choose_hidden_edges(
    graph: KnowledgeGraph, *, frac: float = 0.1, seed: int = 0
) -> list[tuple[str, str]]:
    """随机挑一部分症状边藏起来，每种疾病至少留一个症状。返回 (疾病ID, 症状ID)。"""
    edges = [
        (head, tail)
        for head, relations in graph.out.items()
        for tail in relations.get(SYMPTOM_RELATION, ())
    ]
    random.Random(seed).shuffle(edges)
    remaining = {d: graph.symptom_count.get(d, 0) for d, _ in edges}
    hidden = []
    for head, tail in edges:
        if len(hidden) >= frac * len(edges):
            break
        if remaining[head] > 1:
            hidden.append((head, tail))
            remaining[head] -= 1
    return sorted(hidden)


def graph_without_symptom_edges(
    graph: KnowledgeGraph, hidden: Sequence[tuple[str, str]]
) -> KnowledgeGraph:
    """去掉这些症状边之后的图谱。词典和同义组不变。"""
    drop = set(hidden)
    edges = [
        {"head": head, "relation": relation, "tail": tail}
        for head, relations in graph.out.items()
        for relation, tails in relations.items()
        for tail in tails
        if not (relation == SYMPTOM_RELATION and (head, tail) in drop)
    ]
    return KnowledgeGraph(
        list(graph.nodes.values()), edges, graph.lexicon, graph.synonym_groups
    )


def hidden_queries(
    visible: KnowledgeGraph, hidden: Sequence[tuple[str, str]], *, seed: int = 0
) -> list[QuerySet]:
    """图谱缺边：用被藏起来的症状提问。三种写法：藏起来的症状单独；加一个、两个还看得见的症状。"""
    rng = random.Random(seed)
    queries: dict[str, list] = {"hidden-1": [], "hidden-2": [], "hidden-3": []}
    for disease, symptom in hidden:
        kept = sorted(visible.out.get(disease, {}).get(SYMPTOM_RELATION, ()))
        queries["hidden-1"].append((disease, (symptom,)))
        for size in (2, 3):
            extra = rng.sample(kept, min(size - 1, len(kept)))
            if len(extra) == size - 1:
                queries[f"hidden-{size}"].append((disease, tuple(sorted([symptom, *extra]))))
    return [QuerySet(name, items) for name, items in queries.items()]


def diagnosis_queries(graph: KnowledgeGraph, tasks: Sequence[Task]) -> tuple[QuerySet, dict]:
    """真实题目：MedQA 诊断题里，答案在图谱里、题干里认得出症状的题。答案对上的那几个疾病都算排对。"""
    queries: list[tuple[str, tuple[str, ...]]] = []
    extra: dict[str, set[str]] = {}
    skipped: dict[str, int] = {"诊断题": 0, "答案不在图谱里": 0, "题干里没有认出症状": 0}
    for task in tasks:
        if task.meta.get("question_type") != "诊断":
            continue
        skipped["诊断题"] += 1
        matches = graph.find(task.gold["answer_text"], ("Disease",), semantic=False)
        if not matches:
            skipped["答案不在图谱里"] += 1
            continue
        found = list(dict.fromkeys(m.entity for m in graph.mentions(task.input["question"], ("Symptom",))))
        if not found:
            skipped["题干里没有认出症状"] += 1
            continue
        gold = matches[0].entity
        queries.append((gold, tuple(found)))
        extra[gold] = {m.entity for m in matches}
    return QuerySet("diagnosis", queries, extra), skipped


# ---- 打分和排名 ----


def query_matrix(core: CoreGraph, embeddings: np.ndarray, queries: Sequence) -> np.ndarray:
    """每条查询的向量：查询里症状向量的逆频率加权平均，再归一化。"""
    matrix = np.zeros((len(queries), embeddings.shape[1]), dtype=np.float32)
    for row, (_, symptoms) in enumerate(queries):
        rows = np.array([core.index[s] for s in symptoms], dtype=np.int64)
        weights = core.idf[rows].astype(np.float64)
        if weights.sum() <= 0:
            weights = np.ones(len(rows))
        vector = (embeddings[rows] * (weights / weights.sum())[:, None]).sum(axis=0)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            matrix[row] = vector / norm
    return matrix


def gnn_scores(core: CoreGraph, embeddings: np.ndarray, queries: Sequence) -> np.ndarray:
    """(查询数, 疾病数) 的相近度：查询向量和每个疾病向量的余弦。疾病按 core.disease_rows 的次序。"""
    return query_matrix(core, embeddings, queries) @ embeddings[core.disease_rows].T


class Columns:
    """疾病在打分矩阵里的列号。"""

    def __init__(self, core: CoreGraph) -> None:
        self.index = core.index
        self.column = np.full(core.n, -1, dtype=np.int64)
        self.column[core.disease_rows] = np.arange(len(core.disease_rows))

    def of(self, entities: Iterable[str]) -> np.ndarray:
        rows = [self.column[self.index[entity]] for entity in entities if entity in self.index]
        return np.array([col for col in rows if col >= 0], dtype=np.int64)


def acceptable_sets(
    core: CoreGraph, twins: dict[int, np.ndarray], queries: Sequence, extra: dict[str, set[str]]
) -> list[set[str]]:
    """每条查询里，排到第几位算对的疾病。"""
    return [
        {core.ids[row] for row in twins[core.index[disease]]} | extra.get(disease, set())
        for disease, _ in queries
    ]


def screen_matrix(
    graph: KnowledgeGraph, columns: Columns, queries: Sequence, *, part: bool = True
) -> np.ndarray:
    """(查询数, 疾病数) 的现行打分，不在候选里的疾病是 0。"""
    matrix = np.zeros((len(queries), int((columns.column >= 0).sum())), dtype=np.float64)
    for row, (_, symptoms) in enumerate(queries):
        for disease in candidates_for(graph, symptoms):
            matrix[row, columns.column[columns.index[disease]]] = score(
                graph, "idf", disease, symptoms, part
            )
    return matrix


def ranks_gnn(
    scores: np.ndarray, acceptable: Sequence[np.ndarray], allowed: Sequence[np.ndarray] | None
) -> list[int | None]:
    """按 GNN 分数排，真实疾病排第几。allowed 限定候选范围，不在候选里返回 None。
    分数相同按列号先后。"""
    ranks = []
    for row, wanted in enumerate(acceptable):
        values = scores[row]
        if allowed is not None:
            values = np.full(len(values), -np.inf)
            values[allowed[row]] = scores[row][allowed[row]]
        best = values[wanted].max()
        if not np.isfinite(best):
            ranks.append(None)
            continue
        first = wanted[values[wanted] == best].min()
        ranks.append(1 + int((values > best).sum()) + int((values[:first] == best).sum()))
    return ranks


def ranks_fused(
    scores: np.ndarray,
    screen: np.ndarray,
    acceptable: Sequence[np.ndarray],
    counts: np.ndarray | None = None,
) -> list[int]:
    """融合的顺序里真实疾病排第几。给了 counts（每种疾病的症状数）就是保守的融合：图谱对上的疾病
    按 kg_screen 的规则排（分数、症状数、名称），和现行打分完全一样，GNN 推断的候选接在后面。
    不给 counts 就让 GNN 打破分数上的并列。所有疾病都在队列里，所以总有名次。"""
    ranks = []
    for row, wanted in enumerate(acceptable):
        if counts is None:
            order = np.lexsort((np.arange(len(scores[row])), -scores[row], -screen[row]))
        else:
            order = np.lexsort((-scores[row], np.arange(len(scores[row])), counts, -screen[row]))
        ranks.append(int(np.isin(order, wanted).argmax()) + 1)
    return ranks


def evaluate(
    graph: KnowledgeGraph,
    core: CoreGraph,
    embeddings: np.ndarray,
    queries: QuerySet,
    *,
    twins: dict[int, np.ndarray],
    part: bool = True,
    n_resamples: int = 2000,
) -> dict:
    """同一批查询上四种排序的成绩，以及和现行打分相比的差值（95% 置信区间）。"""
    if not queries.queries:
        return {"n": 0, **{method: retrieval_metrics([]) for method in METHODS}, "diff": {}}
    columns = Columns(core)
    ok = acceptable_sets(core, twins, queries.queries, queries.extra_accept)
    acceptable = [columns.of(items) for items in ok]
    allowed = [columns.of(candidates_for(graph, symptoms)) for _, symptoms in queries.queries]
    screen = screen_matrix(graph, columns, queries.queries, part=part)
    symptom_counts = graph.symptom_count
    baseline = []
    for row, (_, symptoms) in enumerate(queries.queries):
        ranked = sorted(
            candidates_for(graph, symptoms),
            key=lambda d: (-screen[row, columns.column[columns.index[d]]], symptom_counts.get(d, 0), d),
        )
        baseline.append(next((i for i, d in enumerate(ranked, 1) if d in ok[row]), None))
    scores = gnn_scores(core, embeddings, queries.queries)
    counts = np.array([symptom_counts.get(core.ids[row], 0) for row in core.disease_rows])
    ranks = {
        "baseline": baseline,
        "gnn": ranks_gnn(scores, acceptable, None),
        "gnn_candidates": ranks_gnn(scores, acceptable, allowed),
        "fused": ranks_fused(scores, screen, acceptable),
        "fused_safe": ranks_fused(scores, screen, acceptable, counts),
    }
    result = {"n": len(queries.queries)}
    result.update({method: retrieval_metrics(values) for method, values in ranks.items()})
    result["diff"] = {}
    for method in ("gnn", "fused", "fused_safe"):
        for metric, keep in (("hit1", _hit1), ("hit5", _hit5)):
            result["diff"][f"{method}-{metric}"] = paired_bootstrap(
                keep(baseline), keep(ranks[method]), n_resamples=n_resamples
            )
    return result


def fused_order(
    graph: KnowledgeGraph,
    core: CoreGraph,
    score_row: np.ndarray,
    symptoms: Sequence[str],
    *,
    part: bool = True,
) -> list[str]:
    """一条查询在保守的融合（gnn_rank 工具）下的顺序里全部疾病的排列，从头到尾，用来给人看样例。"""
    columns = Columns(core)
    screen = screen_matrix(graph, columns, [(None, tuple(symptoms))], part=part)[0]
    counts = np.array([graph.symptom_count.get(core.ids[row], 0) for row in core.disease_rows])
    order = np.lexsort((-score_row, core.disease_rows, counts, -screen))
    return [core.ids[core.disease_rows[i]] for i in order]


def _hit1(ranks: Sequence[int | None]) -> list[bool]:
    return [rank == 1 for rank in ranks]


def _hit5(ranks: Sequence[int | None]) -> list[bool]:
    return [rank is not None and rank <= 5 for rank in ranks]


def gnn_only(
    core: CoreGraph,
    embeddings: np.ndarray,
    queries: Sequence,
    *,
    twins: dict[int, np.ndarray],
) -> dict:
    """只用 GNN、在全部疾病里排的成绩。训练时每轮在验证集上算的就是它。"""
    if not queries:
        return retrieval_metrics([])
    columns = Columns(core)
    acceptable = [columns.of(core.ids[row] for row in twins[core.index[d]]) for d, _ in queries]
    return retrieval_metrics(ranks_gnn(gnn_scores(core, embeddings, queries), acceptable, None))
