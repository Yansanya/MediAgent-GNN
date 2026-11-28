"""运行时给一组症状说法排候选疾病，是 gnn_rank 工具背后的部分。只用 numpy。

训练好的节点向量存在 models/gnn/<名字>/embeddings.npz 里（scripts/train_gnn.py 生成，不入库）。
排序规则和 kg_screen 完全一样（现行打分定先后，并列时症状少的在前，再按名称）：图谱明确对上这些
症状的疾病按这个顺序取 limit 个；另外再给 INFERRED 个图谱没对上、GNN 认为相近的疾病，不占 limit，
matched 为空。建好以后只读，可以多线程共用。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.kg_index import NOT_FOUND_NOTE, KnowledgeGraph

GNN_DIR = PROJECT_ROOT / "models" / "gnn"
EMBEDDINGS_FILE = "embeddings.npz"
CONFIG_FILE = "config.json"
MODEL_FILE = "model.pt"
METRICS_FILE = "metrics.json"
HOLDOUT_FILE = "holdout.json"
EMBEDDING_FORMAT = 1  # 向量文件里存了什么，变了就重新训练
DISEASE_PREFIX = "Disease:"

INFERRED = 2  # 图谱没对上、由 GNN 推断出来的候选给几个，不占 limit
RANK_NOTE = (
    "前面的候选是图谱明确记载了这些症状的疾病，matched 列出它对上的症状；最后几个 matched 为空的，"
    "是 GNN 按图谱结构推断的，图谱没有明确记载，要结合其它信息判断。候选只是筛查结果，不是诊断。"
)
NOT_FOUND_RANK_NOTE = "这些说法都没有对上图谱里的症状，无法排序。" + NOT_FOUND_NOTE


def save_embeddings(path: Path, ids: Sequence[str], vectors: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        ids=np.array(list(ids)),
        vectors=np.asarray(vectors, dtype=np.float32),
        meta=np.array(json.dumps(meta, ensure_ascii=False)),
    )


def load_embeddings(path: Path) -> tuple[list[str], np.ndarray, dict]:
    """读回节点向量：节点ID、向量、生成它时的信息。旧格式的文件拒绝使用。"""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta.get("format") != EMBEDDING_FORMAT:
            raise ValueError(f"{path} 是旧格式的向量文件，请重新训练这个 GNN 模型")
        ids = [str(item) for item in data["ids"]]
        vectors = np.array(data["vectors"], dtype=np.float32)
    return ids, vectors, meta


def file_digest(*paths: Path) -> str:
    """几个文件合起来的哈希。评测的运行设定里记下它，换了模型续跑时会发现对不上。"""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


class GnnRanker:
    """读训练好的节点向量，按症状说法排候选疾病。"""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        ids, vectors, self.meta = load_embeddings(directory / EMBEDDINGS_FILE)
        self.config = json.loads((directory / CONFIG_FILE).read_text("utf-8"))
        self.ids = ids
        self.vectors = vectors
        self.index = {entity: row for row, entity in enumerate(ids)}
        self.disease_rows = np.array(
            [row for row, entity in enumerate(ids) if entity.startswith(DISEASE_PREFIX)],
            dtype=np.int64,
        )
        self.disease_vectors = np.ascontiguousarray(vectors[self.disease_rows])
        self.digest = file_digest(directory / EMBEDDINGS_FILE, directory / CONFIG_FILE)

    @classmethod
    def load(cls, name: str, *, root: Path = GNN_DIR) -> GnnRanker:
        directory = root / name
        if not (directory / EMBEDDINGS_FILE).exists():
            raise FileNotFoundError(
                f"没有名为 {name} 的 GNN 模型（{directory} 里没有 {EMBEDDINGS_FILE}）。"
                "先用 scripts/train_gnn.py 训练，或者把 configs/systems.toml 里的 gnn_model 改成已有的名字"
            )
        return cls(directory)

    def rank(self, graph: KnowledgeGraph, symptoms: Sequence[str], *, limit: int = 5) -> dict:
        """和 kg_screen 的参数一样，返回的样子也差不多：候选多了 gnn_score，排序换成了融合的。"""
        resolved, unmatched, groups = graph.resolve(symptoms)
        result: dict = {"symptoms": resolved}
        if unmatched:
            result["unmatched"] = unmatched

        # 查询向量：每个说法（一组同义症状）内部按逆频率加权平均，说法之间按权重最高的那个症状算一次
        parts: list[np.ndarray] = []
        weights: list[float] = []
        for group in groups:
            matched = [
                (self.index[symptom], max(graph.idf.get(symptom, 0.0), 1e-6))
                for symptom, _ in group
                if symptom in self.index
            ]
            if not matched:
                continue
            rows = np.array([row for row, _ in matched], dtype=np.int64)
            share = np.array([weight for _, weight in matched], dtype=np.float64)
            parts.append((self.vectors[rows] * (share / share.sum())[:, None]).sum(axis=0))
            weights.append(float(share.max()))
        if not parts:
            result["candidates"] = []
            result["n_matched"] = 0
            result["note"] = NOT_FOUND_RANK_NOTE
            return result

        query = np.average(np.array(parts), axis=0, weights=weights)
        norm = float(np.linalg.norm(query))
        if norm > 0:
            query = query / norm
        similarity = self.disease_vectors @ query

        scores, hits = graph.weigh(groups)
        count = graph.symptom_count
        matched, inferred = [], []
        for i in range(len(self.disease_rows)):
            entity = self.ids[self.disease_rows[i]]
            if scores.get(entity, 0.0) > 0:
                matched.append((-scores[entity], count.get(entity, 0), entity, i))
            else:
                inferred.append((-similarity[i], entity, i))
        # 对上的按 kg_screen 的规则排；没对上的按 GNN 的相近度排，接在后面，不占 limit
        order = [item[-1] for item in sorted(matched)[:limit]]
        order += [item[-1] for item in sorted(inferred)[:INFERRED]]
        result["candidates"] = [
            {
                "disease": graph.name_of(self.ids[self.disease_rows[i]]),
                "gnn_score": round(float(similarity[i]), 3),
                "matched": hits.get(self.ids[self.disease_rows[i]], []),
            }
            for i in order
        ]
        result["n_matched"] = len(scores)
        result["note"] = RANK_NOTE
        return result
