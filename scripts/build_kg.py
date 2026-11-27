#!/usr/bin/env python3
"""构建清洗后的医学知识图谱：节点表、边表、词典，以及清洗报告。

用法:
    uv run python -I scripts/build_kg.py

读取 data/raw/openkg_diseasekg/ 和人工确认的清单 resources/kg/curation.toml，写入
data/processed/kg/（不入库，可随时重建）：
    nodes.jsonl     实体：ID、类型、展示名、别名、标记；疾病带文本属性
    edges.jsonl     边：头、关系、尾，以及它来自原始数据里的哪些名称
    lexicon.jsonl   词典：一种写法 -> 对应的实体
    meta.json       关系的用途、输入文件的 sha256、全部统计数字
清洗报告写入 reports/data_analysis/kg_cleaning.md（入库）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.files import file_sha256, write_jsonl
from mediagent_gnn.kg import load_medical, load_relations
from mediagent_gnn.kg_clean import CURATION_FILE, RELATIONS, clean, load_curation
from mediagent_gnn.kg_clean_report import report_markdown

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "openkg_diseasekg"
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "kg"
REPORT_FILE = PROJECT_ROOT / "reports" / "data_analysis" / "kg_cleaning.md"
INPUT_FILES = ("medical.json", "relations.json", "entities.json")


def build(
    raw_dir: Path, out_dir: Path, report_file: Path, curation_file: Path = CURATION_FILE
) -> dict:
    """清洗原始数据并写出全部产物，返回统计数字。"""
    curation = load_curation(curation_file)
    graph = clean(load_medical(raw_dir), curation, load_relations(raw_dir))
    write_jsonl(out_dir / "nodes.jsonl", graph.nodes)
    write_jsonl(out_dir / "edges.jsonl", graph.edges)
    write_jsonl(
        out_dir / "lexicon.jsonl",
        [{"form": form, "entities": entities} for form, entities in graph.lexicon.items()],
    )
    meta = {
        "relations": {
            relation: {"name": name, "scope": scope}
            for relation, (name, scope) in RELATIONS.items()
        },
        "inputs": {name: file_sha256(raw_dir / name) for name in INPUT_FILES},
        "curation_sha256": file_sha256(curation_file),
        "stats": graph.stats,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1, sort_keys=True) + "\n", "utf-8"
    )
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(report_markdown(graph.stats, curation.provenance), "utf-8")
    return graph.stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--report", type=Path, default=REPORT_FILE)
    args = parser.parse_args()

    stats = build(args.raw_dir, args.out_dir, args.report)
    nodes, edges = stats["nodes"], stats["edges"]
    core = sum(edges.get(relation, 0) for relation in ("has_symptom", "has_symptom_part"))
    print(
        f"疾病 {nodes.get('Disease', 0):,} 个，症状 {nodes.get('Symptom', 0):,} 个，"
        f"药品 {nodes.get('Drug', 0):,} 个；症状关系 {core:,} 条，"
        f"药品关系 {edges.get('common_drug', 0) + edges.get('recommand_drug', 0):,} 条。"
    )
    print(f"产物在 {args.out_dir}，报告在 {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
