#!/usr/bin/env python3
"""分析 OpenKG DiseaseKG 原始数据：规模、字段完整性、数据质量与图结构。

用法:
    uv run python -I scripts/analyze_kg.py [--raw-dir data/raw/openkg_diseasekg] [--out-dir reports/data_analysis]

输出（写入 --out-dir）:
    kg_stats.json      全部统计数字
    kg_summary.md      汇总表
    figures/kg_*.png   图
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import random
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from mediagent_gnn import kg as kgio
from mediagent_gnn.plotting import save_figure, use_chinese_font

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 题目关注的核心子图：疾病-症状-药物（外加疾病之间的并发症关系）
CORE_TYPES = ("Disease", "Symptom", "Drug")
CORE_RELATIONS = ("has_symptom", "common_drug", "recommand_drug", "acompany_with")

# 官方帮助文档给出的规模，用于核对下载数据的完整性
OFFICIAL_COUNTS = {"diseases": 8808, "entities": 44656, "relations": 312159}

# 人工检查症状词表时发现的爬虫噪声：多为源网页里"驻站医生"的人名或残片
KNOWN_NOISE_SYMPTOMS = frozenset(
    {
        "驻站医",
        "衣玉品",
        "闫铁",
        "官爵银",
        "代超",
        "商鲁翔",
        "岳军",
        "毓卓",
        "医生",
        "医师",
        "Doc",
        "TOM",
        "Irl",
        "WUJ",
        "HGX",
        "XYW",
        "C",
    }
)

TYPE_NAMES = {
    "Disease": "疾病",
    "Symptom": "症状",
    "Drug": "药品",
    "Food": "食物",
    "Check": "检查项目",
    "Department": "科室",
    "Producer": "在售药品",
    "Cure": "治疗方法",
}

FIELD_NAMES = {
    "symptom": "症状",
    "acompany": "并发症",
    "cure_department": "所属科室",
    "cure_way": "治疗方式",
    "check": "检查项目",
    "common_drug": "常用药品",
    "recommand_drug": "好评药品",
    "do_eat": "宜吃食物",
    "not_eat": "忌吃食物",
    "recommand_eat": "推荐食谱",
    "desc": "简介",
    "prevent": "预防",
    "cause": "病因",
    "yibao_status": "医保状态",
    "get_prob": "患病概率",
    "get_way": "传染方式",
    "cure_lasttime": "治疗周期",
    "cured_prob": "治愈率",
    "cost_money": "医疗费用",
    "easy_get": "易感人群",
}

SAMPLE_SIZE = 300  # 邻域大小统计的抽样数
SEED = 0


# ---------------------------------------------------------------- 小工具


def quantile(ordered: list, q: float):
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def describe(values: list) -> dict:
    """一组数值的常用统计量。"""
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "mean": round(statistics.fmean(ordered), 2),
        "p95": quantile(ordered, 0.95),
        "max": ordered[-1],
    }


def pct(part: int, whole: int) -> str:
    return f"{part / whole * 100:.1f}%"


def frac(value: float) -> str:
    return f"{value * 100:.1f}%"


def yes_no(ok: bool) -> str:
    return "✓" if ok else "✗"


def md_table(headers: list, rows: list) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------- 字段完整性


def field_stats(diseases: list[dict]) -> dict:
    """medical.json 各字段的填充情况。"""
    stats = {}
    for field in kgio.FIELD_RELATIONS:
        values = [d.get(field) or [] for d in diseases]
        lengths = [len(v) for v in values]
        stats[field] = {
            "records_nonempty": sum(1 for n in lengths if n),
            "instances": sum(lengths),
            "unique_values": len({x for v in values for x in v}),
            "per_record": describe(lengths),
        }
    for field in kgio.TEXT_FIELDS:
        texts = [t for d in diseases if isinstance(t := d.get(field), str) and t.strip()]
        stats[field] = {
            "records_nonempty": len(texts),
            "distinct_values": len(set(texts)),
            "chars": describe([len(t) for t in texts]),
        }
    return stats


# ---------------------------------------------------------------- 文件间对账


def rebuild_from_medical(diseases: list[dict]):
    """按官方 build_json.py 的规则，从 medical.json 重建实体与关系，用于与官方文件对账。

    - 实体按名称去重；药品实体只来自 common_drug 与 recommand_drug 两个列表。
    - cure_department 是一条从上级到下级的科室路径：长度为 1 时疾病直接挂到该科室；长度为 2 时
      疾病挂到下级科室，并加一条"下级 -> 上级"的科室边；其余长度被忽略。
    - drug_detail 形如"惠普森穿心莲内酯片(穿心莲内酯片)"：第一个左括号之前是在售药品；
      最后一个左括号之后的内容去掉右括号是药品。
    """
    entities: dict[str, set[str]] = collections.defaultdict(set)
    triples: dict[str, set[tuple[str, str]]] = collections.defaultdict(set)
    # 这些字段里的每个取值既是一条"疾病 -> 取值"关系，也是一个尾实体
    simple_fields = {
        field: relation
        for field, relation in kgio.FIELD_RELATIONS.items()
        if field not in ("acompany", "cure_department")
    }
    for d in diseases:
        name = d["name"]
        entities["Disease"].add(name)
        for field, (rel_type, tail_type) in simple_fields.items():
            for value in d.get(field) or []:
                entities[tail_type].add(value)
                triples[rel_type].add((name, value))
        triples["acompany_with"].update((name, a) for a in d.get("acompany") or [])
        departments = d.get("cure_department") or []
        if len(departments) == 1:
            triples["belongs_to"].add((name, departments[0]))
        elif len(departments) == 2:
            triples["belongs_to"].update({(name, departments[1]), (departments[1], departments[0])})
        entities["Department"].update(departments)
        for detail in d.get("drug_detail") or []:
            parts = detail.split("(")
            entities["Producer"].add(parts[0])
            triples["drugs_of"].add((parts[0], parts[-1].replace(")", "")))
    return entities, triples


def diff(official: set, derived: set) -> dict:
    return {
        "official": len(official),
        "derived": len(derived),
        "both": len(official & derived),
        "n_only_official": len(official - derived),
        "only_official": sorted(official - derived)[:5],
        "n_only_derived": len(derived - official),
        "only_derived": sorted(derived - official)[:5],
    }


def compare_with_official(
    derived_entities: dict,
    derived_triples: dict,
    entities: list[tuple[str, str]],
    triples: list[kgio.Triple],
) -> dict:
    """重建结果与官方 entities.json / relations.json 的差异。"""
    official_entities = collections.defaultdict(set)
    for label, name in entities:
        official_entities[label].add(name)
    official_triples = collections.defaultdict(collections.Counter)
    for t in triples:
        official_triples[t.rel_type][(t.head, t.tail)] += 1
    return {
        "entities": {
            label: diff(official_entities.get(label, set()), derived_entities.get(label, set()))
            for label in sorted(set(official_entities) | set(derived_entities))
        },
        "relations": {
            rel: diff(set(official_triples.get(rel, ())), set(derived_triples.get(rel, ())))
            for rel in sorted(set(official_triples) | set(derived_triples))
        },
    }


# ---------------------------------------------------------------- 数据质量


def quality_checks(diseases, entities, triples) -> dict:
    names = collections.defaultdict(list)
    for label, name in entities:
        names[label].append(name)
    sets = {label: set(v) for label, v in names.items()}
    out: dict = {}

    out["duplicate_entities"] = {
        label: sorted(n for n, c in collections.Counter(v).items() if c > 1)
        for label, v in names.items()
        if len(v) != len(sets[label])
    }

    normalization = {}
    for label, unique in sets.items():
        groups: dict[str, set[str]] = collections.defaultdict(set)
        for name in unique:
            groups[kgio.normalize_name(name)].add(name)
        changed = sorted(n for n in unique if kgio.normalize_name(n) != n)
        normalization[label] = {
            "changed_by_normalization": len(changed),
            "changed_examples": changed[:5],
            "merged_by_normalization": [sorted(g) for g in groups.values() if len(g) > 1],
        }
    out["normalization"] = normalization

    out["cross_type_collisions"] = [
        {"types": [a, b], "n": len(sets[a] & sets[b]), "examples": sorted(sets[a] & sets[b])[:6]}
        for a, b in itertools.combinations(sorted(sets), 2)
        if sets[a] & sets[b]
    ]

    dangling = collections.Counter()
    for t in triples:
        if t.head not in sets.get(t.head_type, set()):
            dangling[t.rel_type] += 1
        if t.tail not in sets.get(t.tail_type, set()):
            dangling[t.rel_type] += 1
    out["dangling_endpoints"] = dict(dangling)

    multiplicity = collections.Counter(
        (t.head_type, t.head, t.rel_type, t.tail_type, t.tail) for t in triples
    )
    redundant = collections.Counter()
    for key, n in multiplicity.items():
        if n > 1:
            redundant[key[2]] += n - 1
    out["duplicate_triples"] = dict(redundant)
    out["self_loops"] = sum(1 for t in triples if t.head_type == t.tail_type and t.head == t.tail)

    degree = collections.Counter(s for d in diseases for s in set(d.get("symptom") or []))
    punctuated = {s for s in degree if re.search(r"[，。、；：,.!?！？()（）]", s)}
    noise = sorted((s for s in KNOWN_NOISE_SYMPTOMS if s in degree), key=lambda s: -degree[s])
    out["symptom_vocabulary"] = {
        "unique": len(degree),
        "degree_1": sum(1 for n in degree.values() if n == 1),
        "degree_ge_100": sum(1 for n in degree.values() if n >= 100),
        "known_noise": [{"name": s, "diseases": degree[s]} for s in noise],
        "known_noise_edges": sum(degree[s] for s in noise),
        "truncated_with_ellipsis": sum(1 for s in degree if "..." in s or "…" in s),
        "ascii_only": sorted(s for s in degree if re.fullmatch(r"[A-Za-z0-9]+", s)),
        "with_punctuation": len(punctuated),
        "with_punctuation_instances": sum(degree[s] for s in punctuated),
    }
    return out


# ---------------------------------------------------------------- 图结构


def build_graph(entities, triples, types, relations) -> nx.Graph:
    """用指定类型的实体和关系建无向图，节点键为（实体类型, 实体名称）。"""
    graph = nx.Graph()
    for label, name in entities:
        if label in types:
            graph.add_node((label, name), type=label)
    for t in triples:
        if t.rel_type in relations:
            head, tail = (t.head_type, t.head), (t.tail_type, t.tail)
            if head in graph and tail in graph:
                graph.add_edge(head, tail, rel=t.rel_type)
    return graph


def graph_stats(diseases, entities, triples, rng) -> tuple[dict, dict]:
    """核心子图（疾病-症状-药物）的结构统计；返回（统计量, 画图用的原始数组）。"""
    graph = build_graph(entities, triples, CORE_TYPES, CORE_RELATIONS)
    nodes_of = {
        node_type: [n for n, data in graph.nodes(data=True) if data["type"] == node_type]
        for node_type in CORE_TYPES
    }
    raw: dict = {"neighborhood": {}}
    out: dict = {"nodes": {"total": graph.number_of_nodes()}, "edges": {}, "degree": {}}
    out["nodes"].update({t: len(v) for t, v in nodes_of.items()})
    out["edges"]["total"] = graph.number_of_edges()
    edge_count = collections.Counter(d["rel"] for _, _, d in graph.edges(data=True))
    out["edges"]["by_relation"] = {rel: edge_count[rel] for rel in CORE_RELATIONS}

    for node_type, nodes in nodes_of.items():
        degrees = [graph.degree(n) for n in nodes]
        out["degree"][node_type] = {**describe(degrees), "isolated": degrees.count(0)}

    symptoms = {d["name"]: set(d.get("symptom") or []) for d in diseases}
    drugs = {
        d["name"]: set(d.get("common_drug") or []) | set(d.get("recommand_drug") or [])
        for d in diseases
    }
    complications = {d["name"]: set(d.get("acompany") or []) for d in diseases}
    out["diseases_without_symptom"] = sum(1 for s in symptoms.values() if not s)
    out["diseases_without_drug"] = sum(1 for s in drugs.values() if not s)
    out["diseases_without_symptom_and_drug"] = sum(
        1 for n in symptoms if not symptoms[n] and not drugs[n]
    )

    symptom_degree = collections.Counter(s for ss in symptoms.values() for s in ss)
    drug_degree = collections.Counter(x for xs in drugs.values() for x in xs)
    raw["symptoms_per_disease"] = [len(s) for s in symptoms.values()]
    raw["diseases_per_symptom"] = list(symptom_degree.values())
    raw["drugs_per_disease"] = [len(s) for s in drugs.values()]
    raw["diseases_per_drug"] = list(drug_degree.values())
    out["symptoms_per_disease"] = describe(raw["symptoms_per_disease"])
    out["diseases_per_symptom"] = describe(raw["diseases_per_symptom"])
    out["drugs_per_disease"] = describe(raw["drugs_per_disease"])
    out["diseases_per_drug"] = describe(raw["diseases_per_drug"])

    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    largest = components[0]
    out["components"] = {
        "count": len(components),
        "largest": len(largest),
        "isolated_nodes": sum(1 for c in components if len(c) == 1),
        "largest_by_type": dict(collections.Counter(n[0] for n in largest)),
        "largest_disease_share": round(
            sum(1 for n in largest if n[0] == "Disease") / len(nodes_of["Disease"]), 4
        ),
    }

    out["hubs"] = {
        "symptom": symptom_degree.most_common(15),
        "drug": drug_degree.most_common(15),
        "disease_by_symptom": sorted(
            ((n, len(s)) for n, s in symptoms.items()), key=lambda x: (-x[1], x[0])
        )[:10],
        "disease_by_complication": sorted(
            ((n, len(s)) for n, s in complications.items()), key=lambda x: (-x[1], x[0])
        )[:10],
    }

    # 从单个疾病/症状出发，k 跳内能到达多少个节点（决定"局部子图"会有多大）
    for node_type in ("Disease", "Symptom"):
        samples = rng.sample(nodes_of[node_type], min(SAMPLE_SIZE, len(nodes_of[node_type])))
        by_hop = {1: [], 2: [], 3: []}
        for node in samples:
            dist = nx.single_source_shortest_path_length(graph, node, cutoff=3)
            reach = [sum(1 for d in dist.values() if 1 <= d <= hop) for hop in (1, 2, 3)]
            for sizes, count in zip(by_hop.values(), reach, strict=True):
                sizes.append(count)
        raw["neighborhood"][node_type] = by_hop
        out.setdefault("neighborhood", {})[node_type] = {
            str(hop): describe(values) for hop, values in by_hop.items()
        }
    return out, raw


def retrieval_sanity(diseases, rng, n_queries: int = 1500) -> dict:
    """只用症状重叠做疾病检索的效果，作为"症状 -> 疾病"任务的参照。

    给所有疾病按"与查询症状的交集大小"打分，并列时优先症状数少者（更具体），再按名称排序。
      full     把疾病自己的全部症状当作查询：用户说全了图谱里记录的症状
      partial  只取疾病症状中随机的 k 个：用户只说出一部分症状
    已知噪声症状不作为查询词。
    """
    symptoms = {d["name"]: set(d.get("symptom") or []) - KNOWN_NOISE_SYMPTOMS for d in diseases}
    by_symptom = collections.defaultdict(list)
    for name, ss in symptoms.items():
        for s in ss:
            by_symptom[s].append(name)

    def evaluate(queries: list[tuple[str, list[str]]], jaccard: bool = False) -> dict:
        ranks, tied = [], []
        for name, query in queries:
            scores = collections.Counter()
            for s in query:
                for other in by_symptom[s]:
                    scores[other] += 1
            if jaccard:
                points = {o: scores[o] / len(set(query) | symptoms[o]) for o in scores}
            else:
                points = scores
            ordered = sorted(scores, key=lambda o: (-points[o], len(symptoms[o]), o))
            ranks.append(ordered.index(name) + 1)
            tied.append(sum(1 for o in scores if points[o] == points[ordered[0]]))
        n = len(queries)
        return {
            "n": n,
            "top1": round(sum(r == 1 for r in ranks) / n, 4),
            "top5": round(sum(r <= 5 for r in ranks) / n, 4),
            "mrr": round(sum(1 / r for r in ranks) / n, 4),
            "median_tied_top": statistics.median(tied),
        }

    def sample_names(k: int) -> list[str]:
        candidates = sorted(n for n, ss in symptoms.items() if len(ss) >= k)
        return rng.sample(candidates, min(n_queries, len(candidates)))

    full = [(n, sorted(symptoms[n])) for n in sample_names(3)]
    result = {"full": {"count_match": evaluate(full), "jaccard": evaluate(full, jaccard=True)}}
    result["partial"] = {
        str(k): evaluate([(n, rng.sample(sorted(symptoms[n]), k)) for n in sample_names(k)])
        for k in (1, 2, 3)
    }

    # 症状集是否被另一种疾病的症状集完全包含（被包含则单靠症状无法区分）
    by_first = collections.defaultdict(list)
    for name, ss in symptoms.items():
        if ss:
            by_first[min(ss)].append(name)
    covered = with_symptoms = 0
    for name, ss in symptoms.items():
        if ss:
            with_symptoms += 1
            covered += any(o != name and ss <= symptoms[o] for o in by_first[min(ss)])
    result["symptom_set_contained_in_another_disease"] = round(covered / with_symptoms, 4)
    result["n_queries"] = len(full)
    return result


# ---------------------------------------------------------------- 图


def plot_scale(stats: dict, out_dir: Path) -> None:
    data = (
        ("实体数量（按类型）", stats["entity_counts"]),
        ("关系数量（按类型）", {r["rel_type"]: r["count"] for r in stats["relations"]}),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (title, values) in zip(axes, data, strict=True):
        labels = [TYPE_NAMES.get(k, kgio.RELATION_NAMES.get(k, k)) for k in values]
        ax.barh(labels, list(values.values()), color="#4c72b0")
        ax.invert_yaxis()
        for i, v in enumerate(values.values()):
            ax.text(v, i, f" {v:,}", va="center", fontsize=9)
        ax.set_title(title)
        ax.set_xlim(0, max(values.values()) * 1.18)
    save_figure(fig, out_dir / "figures" / "kg_scale.png")


def plot_degrees(raw: dict, out_dir: Path) -> None:
    panels = (
        ("symptoms_per_disease", "每种疾病的症状数"),
        ("diseases_per_symptom", "每种症状对应的疾病数"),
        ("drugs_per_disease", "每种疾病的药物数"),
        ("diseases_per_drug", "每种药物对应的疾病数"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        ax.hist(raw[key], bins=40, color="#55a868")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel("节点数（对数坐标）")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("核心子图的度分布", fontsize=14)
    save_figure(fig, out_dir / "figures" / "kg_degree_distributions.png")


def plot_neighborhood(raw: dict, out_dir: Path) -> None:
    upper = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 20000]
    bounds = [0, *upper]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (node_type, title) in zip(
        axes, (("Disease", "从疾病出发"), ("Symptom", "从症状出发")), strict=True
    ):
        by_hop = raw["neighborhood"][node_type]
        x, width = range(len(upper)), 0.27
        for i, (hop, color) in enumerate(zip((1, 2, 3), ("#4c72b0", "#dd8452", "#55a868"))):
            counts = [
                sum(1 for v in by_hop[hop] if lo < v <= hi) for lo, hi in itertools.pairwise(bounds)
            ]
            ax.bar([p + (i - 1) * width for p in x], counts, width, label=f"{hop} 跳", color=color)
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{u // 1000}k" if u >= 1000 else str(u) for u in upper], fontsize=8)
        ax.set_xlabel("k 跳内可达的节点数（区间上界）")
        ax.set_title(title)
        ax.legend()
    axes[0].set_ylabel("节点数")
    fig.suptitle(f"k 跳邻域大小分布（各抽样 {SAMPLE_SIZE} 个节点）", fontsize=14)
    save_figure(fig, out_dir / "figures" / "kg_neighborhood.png")


def plot_departments(diseases, out_dir: Path) -> None:
    count = collections.Counter(x for d in diseases for x in d.get("cure_department") or [])
    top = count.most_common(20)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([k for k, _ in top][::-1], [v for _, v in top][::-1], color="#c44e52")
    ax.set_title("疾病数最多的 20 个科室")
    ax.set_xlabel("疾病数")
    save_figure(fig, out_dir / "figures" / "kg_departments.png")


def plot_retrieval(retrieval: dict, out_dir: Path) -> None:
    """命中率和"并列第一的候选数"如何随查询症状数变化。"""
    rows = [retrieval["partial"][k] for k in ("1", "2", "3")] + [retrieval["full"]["count_match"]]
    labels = ("1 个", "2 个", "3 个", "全部")
    x, width = range(len(rows)), 0.38
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    for i, (key, name, color) in enumerate(
        (("top1", "真实疾病排第 1", "#4c72b0"), ("top5", "真实疾病进前 5", "#dd8452"))
    ):
        shares = [row[key] * 100 for row in rows]
        left.bar([p + (i - 0.5) * width for p in x], shares, width, label=name, color=color)
        for p, v in zip(x, shares, strict=True):
            left.text(p + (i - 0.5) * width, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    left.set_xticks(list(x))
    left.set_xticklabels(labels)
    left.set_xlabel("查询中包含的症状数")
    left.set_ylabel("占比（%）")
    left.set_ylim(0, 115)
    left.set_title("仅按症状重叠检索时真实疾病的排名")
    left.legend(loc="upper left")

    partial = [retrieval["partial"][k]["median_tied_top"] for k in ("1", "2", "3")]
    right.bar(range(3), partial, color="#55a868")
    right.set_yscale("log")
    for p, v in enumerate(partial):
        right.text(p, v, f"{v:g}", ha="center", va="bottom", fontsize=9)
    right.set_xticks(range(3))
    right.set_xticklabels(labels[:3])
    right.set_xlabel("查询中包含的症状数")
    right.set_ylabel("候选数（对数坐标）")
    right.set_title("并列第一的候选疾病数（中位数）")
    save_figure(fig, out_dir / "figures" / "kg_symptom_retrieval.png")


# ---------------------------------------------------------------- 汇总


def write_summary(s: dict, path: Path) -> None:
    g, q = s["graph"], s["quality"]
    v = q["symptom_vocabulary"]
    n_diseases = s["diseases"]
    n_symptom_edges = s["fields"]["symptom"]["instances"]
    L: list[str] = ["# OpenKG DiseaseKG 数据分析", "", "由 `scripts/analyze_kg.py` 自动生成。", ""]

    # 1. 规模
    L += ["## 1. 规模", "", "与官方帮助文档核对：", ""]
    checks = (
        ("疾病记录（medical.json）", n_diseases, "diseases"),
        ("实体（entities.json）", s["entity_total"], "entities"),
        ("关系（relations.json）", s["relation_total"], "relations"),
    )
    L += [
        md_table(
            ["项目", "数量", "官方文档", "一致"],
            [
                [name, f"{n:,}", f"{OFFICIAL_COUNTS[key]:,}", yes_no(n == OFFICIAL_COUNTS[key])]
                for name, n, key in checks
            ],
        ),
        "",
        "实体类型：",
        "",
        md_table(
            ["类型", "中文名", "数量", "占比"],
            [
                [k, TYPE_NAMES.get(k, k), f"{n:,}", pct(n, s["entity_total"])]
                for k, n in s["entity_counts"].items()
            ],
        ),
        "",
        "关系类型：",
        "",
        md_table(
            ["关系", "中文名", "头 -> 尾", "数量"],
            [
                [
                    r["rel_type"],
                    r["rel_name"],
                    f"{' / '.join(r['head_types'])} -> {' / '.join(r['tail_types'])}",
                    f"{r['count']:,}",
                ]
                for r in s["relations"]
            ],
        ),
        "",
    ]

    # 2. 字段完整性
    L += ["## 2. medical.json 字段完整性", "", f"共 {n_diseases:,} 条疾病记录。", ""]
    rows = []
    for field, f in s["fields"].items():
        if "per_record" in f:
            d = f["per_record"]
            rows.append(
                [
                    field,
                    FIELD_NAMES.get(field, field),
                    f["records_nonempty"],
                    pct(f["records_nonempty"], n_diseases),
                    f"{f['instances']:,}",
                    f"{f['unique_values']:,}",
                    f"{d.get('median', 0)} / {d.get('p95', 0)} / {d.get('max', 0)}",
                ]
            )
    L += [
        md_table(
            [
                "字段",
                "含义",
                "非空记录",
                "占比",
                "条目总数",
                "去重取值数",
                "每条记录：中位数 / 95 分位 / 最大",
            ],
            rows,
        ),
        "",
    ]
    rows = []
    for field, f in s["fields"].items():
        if "chars" in f:
            rows.append(
                [
                    field,
                    FIELD_NAMES.get(field, field),
                    f["records_nonempty"],
                    pct(f["records_nonempty"], n_diseases),
                    f"{f['distinct_values']:,}",
                    f"{f['chars'].get('median', 0)} / {f['chars'].get('max', 0)}",
                ]
            )
    L += [
        "文本属性字段：",
        "",
        md_table(["字段", "含义", "非空记录", "占比", "去重取值数", "字数：中位数 / 最大"], rows),
        "",
    ]

    # 3. 文件间对账
    c = s["crosscheck"]
    differing = [
        key
        for key, x in {**c["entities"], **c["relations"]}.items()
        if x["n_only_official"] or x["n_only_derived"]
    ]
    if differing:
        conclusion = f"除 {'、'.join(differing)} 外，其余实体与关系都能由 medical.json 精确重建。"
    else:
        conclusion = "全部实体与关系都能由 medical.json 精确重建，三个文件完全自洽。"

    def cross_rows(kind: str) -> list:
        return [
            [k, x["official"], x["derived"], x["both"], x["n_only_official"], x["n_only_derived"]]
            for k, x in c[kind].items()
        ]

    L += [
        "## 3. 文件间对账",
        "",
        "按官方文档的做法，从 medical.json 重建实体与关系，再与 entities.json / relations.json 比较：",
        "",
        md_table(
            ["实体类型", "官方", "重建", "一致", "仅官方有", "仅重建有"], cross_rows("entities")
        ),
        "",
        md_table(
            ["关系类型", "官方", "重建", "一致", "仅官方有", "仅重建有"], cross_rows("relations")
        ),
        "",
        f"结论：{conclusion}",
        "",
    ]

    # 4. 数据质量
    dup = q["duplicate_entities"]
    punct = f"{v['with_punctuation']:,} 个，共 {v['with_punctuation_instances']:,} 条关系"
    noise_edges = pct(v["known_noise_edges"], n_symptom_edges)
    L += ["## 4. 数据质量", ""]
    if dup:
        L += [
            "同类型内重复的实体名："
            + "；".join(f"{TYPE_NAMES.get(k, k)} {x}" for k, x in dup.items()),
            "",
        ]
    L += [
        "实体名规范化（统一全角/半角、去空白、英文小写）的影响：",
        "",
        md_table(
            ["类型", "写法被改变的实体名", "规范化后合并的组数", "合并示例"],
            [
                [
                    k,
                    n["changed_by_normalization"],
                    len(n["merged_by_normalization"]),
                    "；".join("/".join(g) for g in n["merged_by_normalization"][:2]),
                ]
                for k, n in q["normalization"].items()
            ],
        ),
        "",
        "跨类型重名（实体键必须是「类型 + 名称」）：",
        "",
        md_table(
            ["类型对", "重名数", "示例"],
            [
                [" ∩ ".join(x["types"]), x["n"], "、".join(x["examples"])]
                for x in q["cross_type_collisions"]
            ],
        ),
        "",
        f"- 悬空关系端点（实体不在 entities.json 中）：{sum(q['dangling_endpoints'].values()):,} 条",
        f"- 多次重复出现的三元组（多出的次数）：{sum(q['duplicate_triples'].values()):,} 条",
        f"- 自环（头尾实体相同）：{q['self_loops']:,} 条",
        "",
        f"症状词表（{n_symptom_edges:,} 条疾病-症状关系，{v['unique']:,} 个不同的症状名）：",
        "",
        f"- 只对应 1 种疾病的症状：{v['degree_1']:,} 个（{pct(v['degree_1'], v['unique'])}）",
        f"- 对应至少 100 种疾病的症状：{v['degree_ge_100']:,} 个",
        f"- 名称被截断（带省略号）：{v['truncated_with_ellipsis']:,} 个",
        f"- 名称含标点（如「腹痛伴恶心、呕吐」这类复合描述）：{punct}",
        f"- 纯英文字母/数字的症状名：{'、'.join(v['ascii_only'])}",
        "",
        "人工检查发现的爬虫噪声（多为源网页「驻站医生」的人名）：",
        "",
        md_table(
            ["噪声症状", "被挂到的疾病数"],
            [[x["name"], x["diseases"]] for x in v["known_noise"]],
        ),
        "",
        f"这些噪声共污染 {v['known_noise_edges']:,} 条疾病-症状关系（{noise_edges}）。",
        "",
    ]

    # 5. 核心子图
    comp = g["components"]
    nodes = g["nodes"]
    overview = (
        f"节点 {nodes['total']:,} 个（疾病 {nodes['Disease']:,}、症状 {nodes['Symptom']:,}、"
        f"药品 {nodes['Drug']:,}），边 {g['edges']['total']:,} 条。"
    )
    no_symptom = g["diseases_without_symptom"]
    no_drug = g["diseases_without_drug"]
    components = (
        f"- 连通分量 {comp['count']:,} 个；最大连通分量含 {comp['largest']:,} 个节点，"
        f"覆盖 {frac(comp['largest_disease_share'])} 的疾病；孤立节点 {comp['isolated_nodes']:,} 个"
    )
    L += [
        "## 5. 核心子图（疾病-症状-药物）",
        "",
        overview,
        "",
        md_table(
            ["节点类型", "数量", "孤立节点", "度：中位数", "95 分位", "最大"],
            [
                [
                    TYPE_NAMES[t],
                    f"{g['nodes'][t]:,}",
                    g["degree"][t]["isolated"],
                    g["degree"][t]["median"],
                    g["degree"][t]["p95"],
                    g["degree"][t]["max"],
                ]
                for t in CORE_TYPES
            ],
        ),
        "",
        f"- 没有任何症状的疾病：{no_symptom:,}（{pct(no_symptom, n_diseases)}）",
        f"- 没有任何药品的疾病：{no_drug:,}（{pct(no_drug, n_diseases)}）",
        f"- 既无症状也无药品的疾病：{g['diseases_without_symptom_and_drug']:,}",
        components,
        "",
        "连接疾病数最多的症状：",
        "",
        md_table(["症状", "疾病数"], [[a, b] for a, b in g["hubs"]["symptom"]]),
        "",
        "对应疾病数最多的药品：",
        "",
        md_table(["药品", "疾病数"], [[a, b] for a, b in g["hubs"]["drug"]]),
        "",
    ]

    # 6. 邻域
    L += [
        "## 6. k 跳邻域大小",
        "",
        f"从节点出发 k 跳内可达的节点数（每类各抽样 {SAMPLE_SIZE} 个）：",
        "",
        md_table(
            ["起点", "跳数", "中位数", "95 分位", "最大"],
            [
                [f"从{TYPE_NAMES[t]}出发", hop, d["median"], d["p95"], d["max"]]
                for t in ("Disease", "Symptom")
                for hop, d in g["neighborhood"][t].items()
            ],
        ),
        "",
    ]

    # 7. 症状检索参照
    r = s["retrieval"]
    headers = [
        "查询症状数",
        "查询数",
        "真实疾病排第 1",
        "进前 5",
        "MRR",
        "并列第一的候选数（中位数）",
    ]

    def retrieval_row(label: str, m: dict) -> list:
        return [
            label,
            f"{m['n']:,}",
            frac(m["top1"]),
            frac(m["top5"]),
            f"{m['mrr']:.3f}",
            f"{m['median_tied_top']:g}",
        ]

    contained = frac(r["symptom_set_contained_in_another_disease"])
    intro = (
        "只用症状重叠给所有疾病排序（并列时优先症状数少者）：把疾病自身的症状当作用户输入，"
        "看真实疾病排在第几。"
    )
    L += [
        "## 7. 症状检索参照",
        "",
        intro,
        "",
        "用户只说出部分症状（从疾病的症状中随机取 k 个）：",
        "",
        md_table(headers, [retrieval_row(f"{k} 个", r["partial"][k]) for k in ("1", "2", "3")]),
        "",
        "用户说出了图谱里记录的全部症状：",
        "",
        md_table(
            ["打分方式", *headers[1:]],
            [
                retrieval_row("计数匹配", r["full"]["count_match"]),
                retrieval_row("Jaccard", r["full"]["jaccard"]),
            ],
        ),
        "",
        f"- 症状集被另一种疾病的症状集完全包含的疾病：{contained}（这些疾病单靠症状无法区分）",
        "",
    ]

    path.write_text("\n".join(L), "utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw/openkg_diseasekg")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports/data_analysis")
    args = parser.parse_args()

    use_chinese_font()
    rng = random.Random(SEED)
    diseases = kgio.load_medical(args.raw_dir)
    entities = kgio.load_entities(args.raw_dir)
    triples = kgio.load_relations(args.raw_dir)

    groups: dict[str, dict] = collections.defaultdict(
        lambda: {"count": 0, "head_types": set(), "tail_types": set()}
    )
    for t in triples:
        g = groups[t.rel_type]
        g["count"] += 1
        g["head_types"].add(t.head_type)
        g["tail_types"].add(t.tail_type)
    relations = [
        {
            "rel_type": rel,
            "rel_name": kgio.RELATION_NAMES.get(rel, rel),
            "count": g["count"],
            "head_types": sorted(g["head_types"]),
            "tail_types": sorted(g["tail_types"]),
        }
        for rel, g in sorted(groups.items(), key=lambda kv: -kv[1]["count"])
    ]

    derived_entities, derived_triples = rebuild_from_medical(diseases)
    stats = {
        "diseases": len(diseases),
        "entity_total": len(entities),
        "entity_counts": dict(collections.Counter(label for label, _ in entities).most_common()),
        "relation_total": len(triples),
        "relations": relations,
        "fields": field_stats(diseases),
        "crosscheck": compare_with_official(derived_entities, derived_triples, entities, triples),
        "quality": quality_checks(diseases, entities, triples),
    }
    stats["graph"], raw = graph_stats(diseases, entities, triples, rng)
    stats["retrieval"] = retrieval_sanity(diseases, rng)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(stats, ensure_ascii=False, indent=2)
    (args.out_dir / "kg_stats.json").write_text(text + "\n", "utf-8")
    write_summary(stats, args.out_dir / "kg_summary.md")
    plot_scale(stats, args.out_dir)
    plot_degrees(raw, args.out_dir)
    plot_neighborhood(raw, args.out_dir)
    plot_departments(diseases, args.out_dir)
    plot_retrieval(stats["retrieval"], args.out_dir)
    print(f"分析结果已写入 {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
