#!/usr/bin/env python3
"""构建评测集：MedQA 选择题（带图谱可覆盖子集标记）和考题陈述核对集。

用法:
    uv run python -I scripts/build_eval_sets.py [--raw-dir data/raw] [--out-dir data/processed/eval]
                                                [--n-statements 500] [--seed 0]

输出（写入 --out-dir；固定种子，重复构建的结果一致）:
    medqa_mcq.jsonl   大陆 4 选项版测试集
    fact_check.jsonl  考题陈述，正确、错误各 N 条
    manifest.json     各评测集的题数与 sha256
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.eval.datasets import EVAL_DIR, build_all


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    parser.add_argument(
        "--n-statements", type=int, default=500, help="陈述核对集里正确、错误各多少条（默认 500）"
    )
    parser.add_argument("--seed", type=int, default=0, help="抽样种子（默认 0）")
    args = parser.parse_args()

    manifest = build_all(args.raw_dir, args.out_dir, n_statements=args.n_statements, seed=args.seed)
    for name, info in manifest["datasets"].items():
        print(f"{name}: {info['n_tasks']:,} 题 -> {args.out_dir / info['file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
