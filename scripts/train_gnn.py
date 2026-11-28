#!/usr/bin/env python3
"""训练一个 GNN 配置，把节点向量存到 models/gnn/<名字>/。

用法:
    uv run python -I scripts/train_gnn.py --name gat-l2                        # 只用训练集里的疾病训练
    uv run python -I scripts/train_gnn.py --name gat-l2-all --data all         # 在全部疾病上训练，部署用
    uv run python -I scripts/train_gnn.py --name gat-l2-holdout --data holdout # 藏起 10% 的症状边再训练
    uv run python -I scripts/train_gnn.py --name try --set conv=gcn layers=3   # 在默认配置上改几个字段

默认的配置和消融组合在 configs/gnn.toml。--name 是某个消融配置的名字时用那个配置，否则用默认配置，
再用 --set 改写。项目根目录的环境里是 CPU 版 torch；要用显卡训练，用 envs/gpu 环境（见 README），
CPU 上可以逐位复现，显卡上结果只有很小的差别。

输出目录 models/gnn/<名字>/（不入库）：config.json（配置和图的信息）、model.pt（权重）、
embeddings.npz（节点向量，gnn_rank 读它）、metrics.json（检索成绩）。训练日志在 runs/gnn/<名字>/。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform

import torch

from mediagent_gnn.config import PROJECT_ROOT, ConfigError
from mediagent_gnn.eval.datasets import EVAL_DIR, load_tasks
from mediagent_gnn.files import file_sha256, write_jsonl
from mediagent_gnn.gnn.bench import (
    choose_hidden_edges,
    diagnosis_queries,
    diseases_with_symptoms,
    evaluate,
    graph_without_symptom_edges,
    hidden_queries,
    one_query_per_disease,
    split_diseases,
    twin_groups,
    written_queries,
)
from mediagent_gnn.gnn.config import (
    GnnConfig,
    TrainConfig,
    load_ablation,
    load_gnn_config,
    parse_overrides,
)
from mediagent_gnn.gnn.data import CoreGraph, load_text_vectors
from mediagent_gnn.gnn.rank import (
    CONFIG_FILE,
    EMBEDDING_FORMAT,
    EMBEDDINGS_FILE,
    GNN_DIR,
    HOLDOUT_FILE,
    METRICS_FILE,
    MODEL_FILE,
    save_embeddings,
)
from mediagent_gnn.gnn.train import train
from mediagent_gnn.kg_index import KG_DIR, KnowledgeGraph
from mediagent_gnn.report import frac

RUN_DIR = PROJECT_ROOT / "runs" / "gnn"
INPUT_FILES = ("nodes.jsonl", "edges.jsonl", "lexicon.jsonl")


def show(label: str, report: dict) -> None:
    """把一批查询上四种排序的成绩打成一张表。"""
    print(f"\n{label}（{report['n']} 条查询）")
    print(f"  {'排序':<24}{'排第 1':>8}{'进前 5':>9}{'MRR':>8}")
    for method, metrics in report.items():
        if method in ("n", "diff") or not isinstance(metrics, dict) or not metrics["n"]:
            continue
        print(
            f"  {method:<24}{frac(metrics['hit1']):>8}{frac(metrics['hit5']):>9}"
            f"{metrics['mrr']:>8.3f}"
        )


def evaluate_all(
    graph: KnowledgeGraph,
    core: CoreGraph,
    embeddings,
    *,
    data: str,
    pool: list[str] | None,
    hidden: list[tuple[str, str]] | None,
    n_queries: int,
) -> dict:
    """三种测法里这个模型用得上的那几种：照图谱的写法（或图谱缺边），加上真实题目。"""
    twins = twin_groups(core)
    reports: dict = {}
    if data == "holdout":
        sets = hidden_queries(graph, hidden)
    else:
        sets = written_queries(graph, pool, n_queries=n_queries)
    for queries in sets:
        reports[queries.name] = evaluate(graph, core, embeddings, queries, twins=twins)
    tasks = load_tasks(EVAL_DIR / "medqa_mcq.jsonl")
    queries, skipped = diagnosis_queries(graph, tasks)
    reports[queries.name] = evaluate(graph, core, embeddings, queries, twins=twins)
    return {"reports": reports, "diagnosis_skipped": skipped}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="模型的名字，也是输出目录名")
    parser.add_argument("--set", nargs="*", default=[], metavar="字段=值", help="改写默认配置")
    parser.add_argument("--data", choices=("train", "all", "holdout"), default="train")
    parser.add_argument("--holdout-frac", type=float, default=0.1, help="藏起多大比例的症状边")
    parser.add_argument("--epochs", type=int, help="最多训练多少轮（默认取配置文件）")
    parser.add_argument("--threads", type=int, help="在 CPU 上训练时用几个核（默认取配置文件）")
    parser.add_argument("--train", nargs="*", default=[], metavar="字段=值", help="改写默认的训练配置")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="auto：有显卡（并且装的是 CUDA 版 torch）就用显卡，否则用 CPU",
    )
    parser.add_argument("--n-queries", type=int, default=1000, help="每种规模抽多少条查询来评")
    parser.add_argument("--force", action="store_true", help="输出目录里已经有模型时覆盖它")
    args = parser.parse_args()

    try:
        config, train_cfg = resolve_config(args)
        train_cfg = parse_overrides(args.train, train_cfg)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    if args.threads:
        train_cfg = dataclasses.replace(train_cfg, threads=args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("这个环境里的 torch 不能用显卡。要用显卡训练请用 envs/gpu 环境（见 README）")

    out_dir = GNN_DIR / args.name
    if (out_dir / EMBEDDINGS_FILE).exists() and not args.force:
        raise SystemExit(f"{out_dir} 里已经有模型了。要重训请加 --force")
    print(
        f"训练 {args.name}：{config.label()}；{args.data}；在 {device} 上；输出 {out_dir}",
        flush=True,
    )

    graph = KnowledgeGraph.load(semantic=False)
    inputs = {name: file_sha256(KG_DIR / name) for name in INPUT_FILES}
    hidden = None
    if args.data == "holdout":
        hidden = choose_hidden_edges(graph, frac=args.holdout_frac, seed=train_cfg.seed)
        graph = graph_without_symptom_edges(graph, hidden)
    core = CoreGraph.build(graph, vectors=load_text_vectors())
    split = split_diseases(core, seed=train_cfg.seed) if args.data == "train" else None
    if split is not None:
        pool = [core.ids[row] for row in split.train]
        valid = [core.ids[row] for row in split.valid]
        report_pool = [core.ids[row] for row in split.test]
    else:
        pool = report_pool = diseases_with_symptoms(graph)
        valid = pool
    valid_queries = one_query_per_disease(graph, valid, seed=train_cfg.seed)
    rows = sorted(core.index[disease] for disease in pool)
    print(f"核心图：{core.n:,} 个节点，{len(core.edges):,} 条边；训练用的疾病 {len(rows):,} 种")

    def log(entry: dict) -> None:
        # 每 eval_every 轮算一次成绩；打印其中每第十次（第一次一定打印）
        if "valid_mrr" in entry and (entry["epoch"] // train_cfg.eval_every - 1) % 10 == 0:
            print(
                f"  第 {entry['epoch']:>4} 轮  loss {entry['loss']:.4f}  "
                f"验证集 MRR {entry['valid_mrr']:.4f}  用时 {entry['seconds']:.0f}s",
                flush=True,
            )

    result = train(
        core, config, train_cfg, rows=rows, valid_queries=valid_queries, device=device, log=log
    )
    print(
        f"训练完成：最好的一轮是第 {result.best_epoch} 轮，共 {result.epochs_run} 轮，"
        f"用时 {result.seconds:.0f}s"
    )

    evaluations = evaluate_all(
        graph,
        core,
        result.embeddings,
        data=args.data,
        pool=None if hidden is not None else report_pool,
        hidden=hidden,
        n_queries=args.n_queries,
    )
    for label, report in evaluations["reports"].items():
        show(label, report)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(result.state, out_dir / MODEL_FILE)
    save_embeddings(
        out_dir / EMBEDDINGS_FILE, core.ids, result.embeddings, {"format": EMBEDDING_FORMAT}
    )
    record = {
        "name": args.name,
        "label": config.label(),
        "model": dataclasses.asdict(config),
        "train": dataclasses.asdict(train_cfg),
        "data": args.data,
        "n_train_diseases": len(rows),
        "graph": core.summary(),
        "inputs": inputs,
        "device": device,
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    if hidden is not None:
        record["holdout"] = {"frac": args.holdout_frac, "n_edges": len(hidden)}
        write_jsonl(out_dir / HOLDOUT_FILE, [{"head": h, "tail": t} for h, t in hidden])
    (out_dir / CONFIG_FILE).write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    metrics = {
        "name": args.name,
        "best_epoch": result.best_epoch,
        "epochs_run": result.epochs_run,
        "seconds": round(result.seconds, 1),
        "valid": result.valid,
        **evaluations,
    }
    (out_dir / METRICS_FILE).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    write_jsonl(RUN_DIR / args.name / "log.jsonl", result.history)
    print(f"\n模型和成绩已写入 {out_dir}；训练日志在 {RUN_DIR / args.name}")
    return 0


def resolve_config(args) -> tuple[GnnConfig, TrainConfig]:
    """--name 是消融配置的名字就用它（没有 --set 改写时），否则用默认配置再改写。"""
    names = {entry.name for entry in load_ablation()}
    if args.name in names and not args.set:
        entry = load_ablation(only=[args.name])[0]
        return entry.config, load_gnn_config(epochs=args.epochs)[1]
    return load_gnn_config(overrides=args.set, epochs=args.epochs)


if __name__ == "__main__":
    raise SystemExit(main())
