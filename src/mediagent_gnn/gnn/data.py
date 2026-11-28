"""核心图转成训练用的结构：节点编号、特征、边、每种疾病的症状。只用 numpy。

核心图是清洗后的图谱里标为 core 的五类关系（见 kg_clean.RELATIONS）：症状、拆出的症状片段、
常用药品、好评药品、并发症。科室、检查项目、治疗方法是疾病的属性，不进图。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from mediagent_gnn.kg_clean import RELATIONS
from mediagent_gnn.kg_index import KG_DIR, VECTORS_FILE, KnowledgeGraph

CORE_TYPES = ("Disease", "Symptom", "Drug")
TYPE_CODES = {entity_type: code for code, entity_type in enumerate(CORE_TYPES)}
CORE_RELATIONS = tuple(relation for relation, (_, scope) in RELATIONS.items() if scope == "core")
RELATION_CODES = {relation: code for code, relation in enumerate(CORE_RELATIONS)}
SYMPTOM_RELATION = "has_symptom"
PART_RELATION = "has_symptom_part"
DEPARTMENT_RELATION = "belongs_to"


def load_text_vectors(path: Path = KG_DIR / VECTORS_FILE) -> dict[str, np.ndarray]:
    """图谱里每个节点名称的向量（scripts/kg_embeddings.py build 算好的）。"""
    with np.load(path, allow_pickle=False) as data:
        ids = [str(item) for item in data["ids"]]
        vectors = np.array(data["vectors"], dtype=np.float32)
    return dict(zip(ids, vectors))


@dataclass(frozen=True)
class CoreGraph:
    """训练用的核心图。节点的下标就是训练时的编号。

    edges 每行是一条无向边的两端（同一对节点只留一行），message passing 时两个方向都走。
    symptoms_of、parts_of、departments 的下标是节点下标，非疾病节点上是空元组。
    raw_edge_counts 是去重之前各关系的边数，用来和 meta.json 对账。
    """

    ids: tuple[str, ...]
    types: np.ndarray  # (节点数,) 0 疾病 1 症状 2 药品
    features: np.ndarray  # (节点数, 向量维) 名称向量；没有向量的行全为 0
    edges: np.ndarray  # (边数, 2) int64
    edge_types: np.ndarray  # (边数,) 关系的编号
    raw_edge_counts: dict[str, int]
    symptoms_of: tuple[tuple[int, ...], ...]
    parts_of: tuple[tuple[int, ...], ...]
    idf: np.ndarray  # (节点数,) 症状的逆频率权重，其它节点上是 0
    departments: tuple[tuple[int, ...], ...]
    department_names: tuple[str, ...]

    @classmethod
    def build(
        cls, graph: KnowledgeGraph, vectors: dict[str, np.ndarray] | None = None
    ) -> CoreGraph:
        ids = sorted(entity for entity, node in graph.nodes.items() if node["type"] in CORE_TYPES)
        index = {entity: row for row, entity in enumerate(ids)}
        types = np.array([TYPE_CODES[entity.split(":", 1)[0]] for entity in ids], dtype=np.int64)

        dim = len(next(iter(vectors.values()))) if vectors else 1
        features = np.zeros((len(ids), dim), dtype=np.float32)
        if vectors:
            for row, entity in enumerate(ids):
                if (vector := vectors.get(entity)) is not None:
                    features[row] = vector

        pairs, relations, seen = [], [], set()
        raw_counts: dict[str, int] = defaultdict(int)
        for head, head_relations in graph.out.items():
            if head not in index:
                continue
            for relation, tails in head_relations.items():
                if relation not in RELATION_CODES:
                    continue
                for tail in tails:
                    if tail not in index:
                        continue
                    raw_counts[relation] += 1
                    pair = (min(index[head], index[tail]), max(index[head], index[tail]))
                    if pair not in seen:  # 同一对节点在两类关系里都有时只留一条
                        seen.add(pair)
                        pairs.append(pair)
                        relations.append(RELATION_CODES[relation])
        pair_array = np.array(pairs, dtype=np.int64).reshape(-1, 2)
        relation_array = np.array(relations, dtype=np.int64)
        order = np.lexsort((relation_array, pair_array[:, 1], pair_array[:, 0]))
        edges, edge_types = pair_array[order], relation_array[order]

        symptom_code, part_code = RELATION_CODES[SYMPTOM_RELATION], RELATION_CODES[PART_RELATION]
        symptoms, parts = defaultdict(list), defaultdict(list)
        for (first, second), code in zip(edges, edge_types):
            if code not in (symptom_code, part_code):
                continue
            # 这两类边的头是疾病；存成无序的对以后按类型认出疾病在哪一端
            disease, symptom = (first, second) if types[first] == 0 else (second, first)
            (symptoms if code == symptom_code else parts)[disease].append(symptom)

        department_names_of = {
            tail: graph.name_of(tail)
            for relations_ in graph.out.values()
            for tail in relations_.get(DEPARTMENT_RELATION, ())
        }
        department_names = tuple(sorted(department_names_of.values()))
        codes = {name: code for code, name in enumerate(department_names)}
        departments = tuple(
            tuple(
                sorted(
                    codes[department_names_of[tail]]
                    for tail in graph.out.get(entity, {}).get(DEPARTMENT_RELATION, ())
                )
            )
            for entity in ids
        )
        return cls(
            ids=tuple(ids),
            types=types,
            features=features,
            edges=edges,
            edge_types=edge_types,
            raw_edge_counts=dict(sorted(raw_counts.items())),
            symptoms_of=tuple(tuple(sorted(symptoms[row])) for row in range(len(ids))),
            parts_of=tuple(tuple(sorted(parts[row])) for row in range(len(ids))),
            idf=np.array([graph.idf.get(entity, 0.0) for entity in ids], dtype=np.float32),
            departments=departments,
            department_names=department_names,
        )

    @property
    def n(self) -> int:
        return len(self.ids)

    @cached_property
    def index(self) -> dict[str, int]:
        return {entity: row for row, entity in enumerate(self.ids)}

    @cached_property
    def disease_rows(self) -> np.ndarray:
        return np.flatnonzero(self.types == 0)

    @cached_property
    def symptom_rows(self) -> np.ndarray:
        return np.flatnonzero(self.types == 1)

    def summary(self) -> dict:
        return {
            "nodes": self.n,
            "nodes_by_type": {
                entity_type: int((self.types == code).sum())
                for entity_type, code in TYPE_CODES.items()
            },
            "edges": len(self.edges),
            "edges_by_relation": self.raw_edge_counts,
            "nodes_without_text_vector": int((~self.features.any(axis=1)).sum()),
            "diseases_with_symptoms": sum(bool(rows) for rows in self.symptoms_of),
        }
