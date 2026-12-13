"""把文字变成向量：ONNX 格式的 BERT 类嵌入模型，在 CPU 上跑。给图谱检索的语义层用。

模型文件不进仓库，由 scripts/kg_embeddings.py download 下载到 models/ 下；
给图谱里每个名称算好的向量同样不入库，由 scripts/kg_embeddings.py build 生成。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mediagent_gnn.config import PROJECT_ROOT

# 嵌入模型：智源的 bge-base-zh-v1.5（中文，MIT 许可，12 层，768 维，约 1 亿参数）的 ONNX 版本，
# 由 transformers.js 社区从原模型导出。固定到一个提交，逐文件校验见 scripts/kg_embeddings.py。
EMBED_MODEL = {
    "name": "bge-base-zh-v1.5",
    "repo": "Xenova/bge-base-zh-v1.5",
    "revision": "71e50dc531959f9e04ebf190ea25b00261a0a186",
    "dir": Path("models/bge-base-zh-v1.5-onnx"),  # 相对项目根目录
}
VECTOR_FILE = "semantic_vectors.npz"
WEIGHT_FILE = Path("onnx/model.onnx")  # 模型目录下的相对路径
VECTOR_FORMAT = 2  # v2 同时保存概念 ID、命中的表述及其来源类型
# 语义相近度不低于这个值才算对上。数值由 scripts/kg_embeddings.py evaluate 在验证集上定，
# 原则是宁可漏掉、不可配错。
SEMANTIC_THRESHOLD = 0.80

_KIND_PRIORITY = {"name": 0, "alias": 1, "colloquial": 2}


def surface_rows(nodes: dict, lexicon: dict) -> list[tuple[str, str, str]]:
    """把词典整理成稳定的 (表述, 概念ID, 表述类型) 行。

    同一个表述可以指向不同概念；同一 (表述, 概念) 若由多条来源产生，保留
    证据更直接的类型。截断节点和不存在的节点不进入语义索引。
    """
    selected: dict[tuple[str, str], str] = {}
    for form, entries in lexicon.items():
        for entry in entries:
            entity = str(entry["id"])
            node = nodes.get(entity)
            if node is None or "truncated" in node.get("flags", ()):
                continue
            kind = str(entry["kind"])
            key = (str(form), entity)
            previous = selected.get(key)
            if previous is None or _KIND_PRIORITY.get(kind, 99) < _KIND_PRIORITY.get(
                previous, 99
            ):
                selected[key] = kind
    return [
        (form, entity, selected[(form, entity)])
        for form, entity in sorted(selected)
    ]


class OnnxEmbedder:
    """把一组文字变成归一化的向量（模长为 1，点积就是余弦相近度）。建好后只读，可以多线程共用。"""

    def __init__(self, model_dir: Path, *, max_tokens: int = 32, threads: int = 1) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        # 线程数固定为 1：结果可以逐位复现，多个线程各用一个核
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_dir / WEIGHT_FILE), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.dim = self._hidden(["维度"]).shape[1]

    def _hidden(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        """每个文本第一个位置的向量，(文本数, 维度)，没有归一化。名称都很短，这一个位置就够。"""
        blocks = []
        for start in range(0, len(texts), batch_size):
            encodings = self.tokenizer.encode_batch(texts[start : start + batch_size])
            feed = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
            blocks.append(self.session.run(None, feed)[0][:, 0])
        return np.concatenate(blocks).astype(np.float32)

    def embed(self, texts: list[str], *, batch_size: int = 128) -> np.ndarray:
        """返回 (文本数, 维度) 的 float32 矩阵，每一行已经归一化。"""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = self._hidden(texts, batch_size)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def save_vectors(
    path: Path,
    ids: list[str],
    forms: list[str],
    kinds: list[str],
    vectors: np.ndarray,
    meta: dict,
) -> None:
    if not (len(ids) == len(forms) == len(kinds) == len(vectors)):
        raise ValueError("ids、forms、kinds 和 vectors 的行数必须一致")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        ids=np.array(ids),
        forms=np.array(forms),
        kinds=np.array(kinds),
        vectors=np.asarray(vectors, dtype=np.float32),
        meta=np.array(json.dumps(meta, ensure_ascii=False)),
    )


def load_vectors(
    path: Path, *, threads: int = 1
) -> tuple[OnnxEmbedder, list[str], list[str], list[str], np.ndarray, float]:
    """读回算好的表述向量及其概念归属和来源。"""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        ids = [str(item) for item in data["ids"]]
        forms = [str(item) for item in data["forms"]]
        kinds = [str(item) for item in data["kinds"]]
        vectors = np.array(data["vectors"], dtype=np.float32)
    if meta.get("format") != VECTOR_FORMAT:
        raise ValueError(f"{path} 是旧格式的向量文件，请重新运行 scripts/kg_embeddings.py build")
    embedder = OnnxEmbedder(PROJECT_ROOT / meta["model_dir"], threads=threads)
    return embedder, ids, forms, kinds, vectors, SEMANTIC_THRESHOLD
