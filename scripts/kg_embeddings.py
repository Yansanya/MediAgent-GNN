#!/usr/bin/env python3
"""语义层用的嵌入模型：下载模型，给图谱里的每个名称算一个向量。

用法:
    uv run python -I scripts/kg_embeddings.py download [--force]
    uv run python -I scripts/kg_embeddings.py build [--threads N]

模型是智源 bge-base-zh-v1.5 的 ONNX 版本，从国内镜像 hf-mirror.com 下载，固定到一个提交、
逐文件校验，放在 models/bge-base-zh-v1.5-onnx/（不入库）。向量写在 data/processed/kg/semantic_vectors.npz
（不入库），只在重建图谱或换模型时需要重算。模型的效果检验见 scripts/analyze_embeddings.py。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.files import file_sha256
from mediagent_gnn.kg_embed import (
    EMBED_MODEL,
    VECTOR_FILE,
    VECTOR_FORMAT,
    OnnxEmbedder,
    save_vectors,
    surface_rows,
)
from mediagent_gnn.kg_index import KG_DIR, KnowledgeGraph

MIRROR = "https://hf-mirror.com"
CHUNK = 4 << 20
TIMEOUT = 60
PROGRESS_EVERY = 20.0

# 路径、字节数、校验值。2026-11-27 取自镜像站的文件列表接口。
# 大文件在仓库里用 LFS 存储，校验内容本身的 sha256；小文件直接存在 git 里，校验内容的 git blob 哈希
# （LFS 文件在接口里给出的 blob 哈希是那个指针文件的，和内容对不上）。
FILES = (
    (
        "onnx/model.onnx",
        406_953_171,
        "5e5619f7cca7380b824d329c157dba10bee7cc00d0c139e82fdb7906051b8e4f",
        None,
    ),
    ("tokenizer.json", 439_124, None, "15df791881f91e7963c9e0d704de2f2037baa002"),
    ("tokenizer_config.json", 366, None, "37fca74771bc76a8e01178ce3a6055a0995f8093"),
    ("config.json", 938, None, "015a108ccd9764c8cd82eea618fb17e04c90424e"),
    ("special_tokens_map.json", 125, None, "a8b3208c2884c4efb86e49300fdd3dc877220cdf"),
    ("vocab.txt", 109_540, None, "ca4f9781030019ab9b253c6dcb8c7878b6dc87a5"),
)


def problems_with(path: Path, size: int, checksum: str | None, blob_sha1: str | None) -> list[str]:
    """文件和记录对不对得上；空列表表示通过。有 sha256 就比 sha256，否则比内容的 git blob 哈希。"""
    content = path.read_bytes()
    found = []
    if len(content) != size:
        found.append(f"大小不符：期望 {size:,}，实际 {len(content):,}")
    if checksum:
        if hashlib.sha256(content).hexdigest() != checksum:
            found.append("sha256 不符")
    elif blob_sha1:
        blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if blob != blob_sha1:
            found.append("git blob 哈希不符")
    return found


def fetch(url: str, target: Path) -> None:
    """下载到 .part 文件，下完再改名。"""
    part = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "mediagent-gnn"})
    started = last = time.monotonic()
    received = 0
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response, part.open("wb") as out:
        while chunk := response.read(CHUNK):
            out.write(chunk)
            received += len(chunk)
            now = time.monotonic()
            if now - last >= PROGRESS_EVERY:
                speed = received / 1e6 / (now - started)
                print(f"    已下载 {received / 1e6:.0f} MB，{speed:.1f} MB/s", flush=True)
                last = now
    part.replace(target)


def download(model_dir: Path, *, force: bool) -> int:
    base = f"{MIRROR}/{EMBED_MODEL['repo']}/resolve/{EMBED_MODEL['revision']}/"
    model_dir.mkdir(parents=True, exist_ok=True)
    for path, size, sha256, blob_sha1 in FILES:
        target = model_dir / path
        if target.exists() and not force:
            if found := problems_with(target, size, sha256, blob_sha1):
                raise SystemExit(f"{target} 校验不通过（{'；'.join(found)}），加 --force 重新下载")
            print(f"[已有] {path}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"[下载] {path}（{size / 1e6:.1f} MB）", flush=True)
        fetch(base + path, target)
        if found := problems_with(target, size, sha256, blob_sha1):
            target.unlink(missing_ok=True)
            raise SystemExit(f"{path} 下载后校验不通过：{'；'.join(found)}")
        print(f"[完成] {path}")
    source = {
        "model": EMBED_MODEL["name"],
        "repo": EMBED_MODEL["repo"],
        "revision": EMBED_MODEL["revision"],
        "source": MIRROR,
        "license": "MIT",
        "files": [
            {"path": path, "bytes": size, "sha256": file_sha256(model_dir / path)}
            for path, size, _, _ in FILES
        ],
    }
    (model_dir / "source.json").write_text(
        json.dumps(source, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    print(f"模型在 {model_dir}")
    return 0


def build(*, threads: int) -> int:
    model_dir = PROJECT_ROOT / EMBED_MODEL["dir"]
    weight = model_dir / "onnx/model.onnx"
    if not weight.exists():
        raise SystemExit(
            "模型还没有下载，先运行：uv run python -I scripts/kg_embeddings.py download"
        )
    if found := problems_with(weight, *FILES[0][1:]):
        raise SystemExit(f"{weight} 校验不通过：{'；'.join(found)}，加 --force 重新下载")

    graph = KnowledgeGraph.load(semantic=False)
    # 一行是一种可检索表述，并通过稳定 ID 归属于医学概念。这样别名和人工整理的口语说法
    # 也能参与候选生成；检索时再按概念聚合，避免同一疾病占多个名额。
    rows = surface_rows(graph.nodes, graph.lexicon)
    forms = [form for form, _entity, _kind in rows]
    ids = [entity for _form, entity, _kind in rows]
    kinds = [kind for _form, _entity, kind in rows]
    embedder = OnnxEmbedder(model_dir, threads=threads)
    started = time.monotonic()
    blocks = []
    for start in range(0, len(forms), 2000):
        block = forms[start : start + 2000]
        blocks.append(embedder.embed(block, batch_size=256))
        print(
            f"  已算 {min(start + 2000, len(forms)):,}/{len(forms):,}，"
            f"用时 {time.monotonic() - started:.0f}s",
            flush=True,
        )
    vectors = np.concatenate(blocks)
    kg_meta = json.loads((KG_DIR / "meta.json").read_text("utf-8"))
    meta = {
        "format": VECTOR_FORMAT,
        "model": EMBED_MODEL["name"],
        "repo": EMBED_MODEL["repo"],
        "revision": EMBED_MODEL["revision"],
        "model_dir": EMBED_MODEL["dir"].as_posix(),
        "model_sha256": file_sha256(weight),
        "pooling": "每种概念表述第一个位置的向量，归一化；检索后按概念ID聚合",
        "kg_inputs": kg_meta["inputs"],
        "n": len(forms),
        "n_forms": len(forms),
        "n_concepts": len(set(ids)),
        "form_kinds": {kind: kinds.count(kind) for kind in sorted(set(kinds))},
        "dim": int(vectors.shape[1]),
    }
    out_file = KG_DIR / VECTOR_FILE
    save_vectors(out_file, ids, forms, kinds, vectors, meta)
    print(
        f"向量文件：{out_file}，{len(forms):,} 种表述 / {len(set(ids)):,} 个概念 "
        f"× {vectors.shape[1]} 维，"
        f"用时 {time.monotonic() - started:.0f}s"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("download", "build"))
    parser.add_argument("--force", action="store_true", help="download：已存在也重新下载")
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="build：每个线程用几个 CPU 核，默认 1（结果可逐位复现）",
    )
    args = parser.parse_args()
    if args.command == "download":
        return download(PROJECT_ROOT / EMBED_MODEL["dir"], force=args.force)
    return build(threads=args.threads)


if __name__ == "__main__":
    raise SystemExit(main())
