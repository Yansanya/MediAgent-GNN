"""嵌入模型。需要下载好的模型文件，没有就跳过；不依赖它的部分照常运行。"""

from __future__ import annotations

import numpy as np
import pytest

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.kg_embed import (
    EMBED_MODEL,
    SEMANTIC_THRESHOLD,
    VECTOR_FORMAT,
    WEIGHT_FILE,
    OnnxEmbedder,
    load_vectors,
    save_vectors,
)

MODEL_DIR = PROJECT_ROOT / EMBED_MODEL["dir"]
needs_model = pytest.mark.skipif(
    not (MODEL_DIR / WEIGHT_FILE).exists(),
    reason="没有下载嵌入模型（scripts/kg_embeddings.py download）",
)


def test_model_is_pinned_to_a_revision_and_the_threshold_is_strict():
    assert len(EMBED_MODEL["revision"]) == 40
    assert EMBED_MODEL["dir"].as_posix().startswith("models/")
    assert SEMANTIC_THRESHOLD >= 0.8  # 原则：宁可漏掉、不可配错


@needs_model
def test_embeddings_are_unit_vectors_and_reproducible():
    embedder = OnnxEmbedder(MODEL_DIR)
    texts = ["拉肚子", "腹泻", "阿莫西林", ""]
    vectors = embedder.embed(texts)
    assert vectors.shape == (4, 768) and embedder.dim == 768
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.array_equal(vectors, OnnxEmbedder(MODEL_DIR).embed(texts))
    assert embedder.embed([]).shape == (0, 768)


@needs_model
def test_synonyms_are_closer_than_unrelated_names():
    vectors = OnnxEmbedder(MODEL_DIR).embed(["拉肚子", "腹泻", "阿莫西林"])
    near, far = vectors[0] @ vectors[1], vectors[0] @ vectors[2]
    assert near > far


def test_vectors_file_round_trip_without_the_model(tmp_path, monkeypatch):
    # load_vectors 会建一个嵌入模型；这里换成假的，免得依赖模型文件
    class FakeEmbedder:
        def __init__(self, model_dir, **kwargs):
            self.model_dir = model_dir

    monkeypatch.setattr("mediagent_gnn.kg_embed.OnnxEmbedder", FakeEmbedder)
    path = tmp_path / "vectors.npz"
    save_vectors(
        path,
        ["Disease:甲", "Symptom:乙"],
        np.eye(2, dtype=np.float32),
        {"format": VECTOR_FORMAT, "model_dir": "models/somewhere", "n": 2},
    )
    embedder, ids, vectors, threshold = load_vectors(path)
    assert (
        isinstance(embedder, FakeEmbedder)
        and embedder.model_dir == PROJECT_ROOT / "models/somewhere"
    )
    assert ids == ["Disease:甲", "Symptom:乙"]
    assert np.array_equal(vectors, np.eye(2, dtype=np.float32))
    assert threshold == SEMANTIC_THRESHOLD


def test_vectors_file_of_an_old_format_is_refused(tmp_path):
    path = tmp_path / "vectors.npz"
    save_vectors(path, ["Disease:甲"], np.eye(1, dtype=np.float32), {"format": 0})
    with pytest.raises(ValueError, match="旧格式"):
        load_vectors(path)
