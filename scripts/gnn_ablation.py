#!/usr/bin/env python3
"""跑 GNN 的消融组合，和现行打分（kg_screen）比，写 reports/experiments/gnn_retrieval.md。

用法:
    uv run --project envs/gpu python -I scripts/gnn_ablation.py            # 训练还没训练过的配置，评测，写报告
    uv run --project envs/gpu python -I scripts/gnn_ablation.py --only gat-l2 gcn-l3
    uv run python -I scripts/gnn_ablation.py --report-only                # 只用已有的结果重新写报告

默认同时跑 4 个配置（--jobs）。每个配置的训练输出在 runs/gnn/<模型名>.out。

消融组合在 configs/gnn.toml。每个配置训练一个只用训练集疾病的版本（--data train），holdout = true
的另外训练一个藏起 10% 症状边的版本（--data holdout），都交给 scripts/train_gnn.py。
每个配置的评测结果存在 runs/gnn/_ablation/<名字>.json，中断后重跑会接着做。评测本身只用 numpy，
所以 --report-only 用项目根目录的环境就能跑。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from mediagent_gnn.config import PROJECT_ROOT, ConfigError
from mediagent_gnn.eval.datasets import EVAL_DIR, load_tasks
from mediagent_gnn.gnn.bench import (
    choose_hidden_edges,
    diagnosis_queries,
    evaluate,
    gnn_scores,
    graph_without_symptom_edges,
    hidden_queries,
    split_diseases,
    twin_groups,
    written_queries,
)
from mediagent_gnn.gnn.config import GnnConfig, load_ablation
from mediagent_gnn.gnn.data import CoreGraph
from mediagent_gnn.gnn.rank import EMBEDDINGS_FILE, GNN_DIR, INFERRED, METRICS_FILE, load_embeddings
from mediagent_gnn.kg_bench import strip_suffix
from mediagent_gnn.kg_index import KnowledgeGraph
from mediagent_gnn.report import frac, md_table

CACHE_DIR = PROJECT_ROOT / "runs" / "gnn" / "_ablation"
RUN_DIR = PROJECT_ROOT / "runs" / "gnn"
REPORT_FILE = PROJECT_ROOT / "reports" / "experiments" / "gnn_retrieval.md"
HOLDOUT_FRAC = 0.1
WRITTEN_LABELS = {
    "written-1": "照图谱的写法，1 个症状",
    "written-2": "照图谱的写法，2 个症状",
    "written-3": "照图谱的写法，3 个症状",
    "written-10": "照图谱的写法，全部症状",
    "split-1": "拆开说，1 个症状",
    "split-2": "拆开说，2 个症状",
    "split-3": "拆开说，3 个症状",
    "split-10": "拆开说，全部症状",
}
HIDDEN_LABELS = {
    "hidden-1": "藏起来的症状，单独提问",
    "hidden-2": "藏起来的症状，加 1 个看得见的",
    "hidden-3": "藏起来的症状，加 2 个看得见的",
}
SIZE_LABELS = {"1": "1 个症状", "2": "2 个症状", "3": "3 个症状", "10": "全部症状"}


def train_model(
    name: str, config: GnnConfig, data: str, device: str, train: dict | None = None
) -> None:
    """交给 scripts/train_gnn.py 去训练（配置字段全部显式写出来，不依赖名字）。
    它的输出写到 runs/gnn/<名字>.out。"""
    if (GNN_DIR / name).exists():  # 上次训练到一半留下的目录，先清掉，否则脚本会拒绝覆盖
        shutil.rmtree(GNN_DIR / name)
    overrides = [f"{field.name}={getattr(config, field.name)}" for field in dataclasses.fields(GnnConfig)]
    command = [
        sys.executable,
        "-I",
        str(PROJECT_ROOT / "scripts" / "train_gnn.py"),
        "--name",
        name,
        "--data",
        data,
        "--device",
        device,
        "--set",
        *overrides,
    ]
    if train:
        command += ["--train", *[f"{key}={value}" for key, value in train.items()]]
    log = RUN_DIR / f"{name}.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(command, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)


def embeddings_of(directory: Path, core: CoreGraph) -> np.ndarray:
    """读一个训练好的模型的节点向量，并确认它的节点和现在的核心图一致。"""
    ids, vectors, _ = load_embeddings(directory / EMBEDDINGS_FILE)
    if ids != list(core.ids):
        raise SystemExit(f"{directory} 里的节点和现在的核心图对不上，请重新训练")
    return vectors


def evaluate_config(
    graph: KnowledgeGraph,
    core: CoreGraph,
    visible: KnowledgeGraph,
    visible_core: CoreGraph,
    directories: dict[str, Path],
    written: list,
    hidden_sets: list,
    diagnosis,
    twins: dict,
) -> dict:
    """一个配置在三种测法上的成绩。"""
    result: dict = {"written": {}, "hidden": {}, "diagnosis": None}
    vectors = embeddings_of(directories["split"], core)
    for queries in written:
        result["written"][queries.name] = evaluate(graph, core, vectors, queries, twins=twins)
    result["diagnosis"] = evaluate(graph, core, vectors, diagnosis, twins=twins)
    if "holdout" in directories:
        held = embeddings_of(directories["holdout"], visible_core)
        for queries in hidden_sets:
            result["hidden"][queries.name] = evaluate(
                visible, visible_core, held, queries, twins=twins
            )
    return result


def mean(values) -> float | None:
    values = [value for value in values if value is not None]
    return statistics.fmean(values) if values else None


def average(reports: dict, names: list[str], method: str, metric: str) -> float | None:
    """几种查询上的平均成绩。"""
    return mean(reports[name][method][metric] for name in names if name in reports)


def pair(value) -> str:
    return "—" if value is None else frac(value)


def delta(diff: dict | None) -> str:
    """差值和 95% 置信区间，单位是百分点。"""
    if not diff:
        return "—"
    low, high = diff["ci95"]
    return f"{diff['difference'] * 100:+.1f}（{low * 100:+.1f} ~ {high * 100:+.1f}）"


def slash(*values) -> str:
    return " / ".join("—" if value is None else value for value in values)


def triple(report: dict, metric: str, digits: bool = False) -> str:
    """四种排序在某个指标上的成绩，用斜线隔开。"""
    values = []
    for method in ("baseline", "gnn", "fused", "fused_safe"):
        value = report[method][metric]
        values.append("—" if value is None else (f"{value:.3f}" if digits else frac(value)))
    return slash(*values)


ORDER = "现行 / GNN / 融合 / 保守融合"


def comparison_table(reports: dict, labels: dict, order: list[str]) -> str:
    """一批查询上四种排序的成绩，以及和现行打分相比的差值。"""
    rows = []
    for name in order:
        report = reports[name]
        rows.append(
            [
                labels[name],
                f"{report['n']:,}",
                triple(report, "hit1"),
                triple(report, "hit5"),
                triple(report, "mrr", digits=True),
                delta(report["diff"].get("fused-hit1")),
                delta(report["diff"].get("fused_safe-hit1")),
                delta(report["diff"].get("gnn-hit1")),
            ]
        )
    return md_table(
        [
            "查询",
            "条数",
            f"排第 1：{ORDER}",
            f"进前 5：{ORDER}",
            f"MRR：{ORDER}",
            "融合 − 现行（排第 1）",
            "保守融合 − 现行（排第 1）",
            "GNN − 现行（排第 1）",
        ],
        rows,
    )


def ablation_tables(results: dict, order: list[str]) -> list[str]:
    """每个配置一行：几种查询上的平均成绩，以及差别最大的几种查询。"""
    written_order = list(WRITTEN_LABELS)

    def averaged(result: dict, method: str, metric: str):
        return average(result["written"], written_order, method, metric)

    rows = []
    for name in order:
        result = results[name]
        rows.append(
            [
                name,
                result["label"],
                result["best_epoch"],
                f"{result['seconds']:.0f}s",
                *(slash(*[cell(averaged(result, method, metric), metric) for method in SHOWN]) for metric in ("hit1", "hit5", "mrr")),
            ]
        )
    lines = [
        f"每个配置一行。后三个数字列是四种排序（{ORDER}）在照图谱的写法、拆开说的 8 种查询上的平均成绩。",
        "",
        md_table(["配置", "说明", "最好的一轮", "训练用时", "排第 1", "进前 5", "MRR"], rows),
        "",
    ]
    rows = []
    for name in order:
        result = results[name]
        cells = [name]
        for key in ("written-1", "written-2", "split-2"):
            report = result["written"][key]
            cells.append(
                slash(*[frac(report[method]["hit1"]) for method in ("baseline", "fused", "fused_safe")])
            )
        for key in HIDDEN_LABELS:
            report = result["hidden"].get(key)
            cells.append(
                "—"
                if report is None
                else slash(*[frac(report[method]["hit5"]) for method in ("baseline", "gnn", "fused_safe")])
            )
        cells.append(
            slash(*[frac(result["diagnosis"][method]["hit5"]) for method in ("baseline", "gnn", "fused_safe")])
        )
        rows.append(cells)
    lines += [
        "前三列是排第 1 的比例，后四列是进前 5 的比例：",
        "",
        md_table(
            [
                "配置",
                "1 个症状：现行 / 融合 / 保守融合",
                "2 个症状：现行 / 融合 / 保守融合",
                "拆开说 2 个症状：现行 / 融合 / 保守融合",
                *[f"{label}：现行 / GNN / 保守融合" for label in HIDDEN_LABELS.values()],
                "真实题目：现行 / GNN / 保守融合",
            ],
            rows,
        ),
        "",
    ]
    return lines


SHOWN = ("baseline", "gnn", "fused", "fused_safe")


def cell(value, metric: str) -> str:
    """指标写成文本：MRR 保留三位小数，其余是百分比。"""
    if value is None:
        return "—"
    return f"{value:.3f}" if metric == "mrr" else frac(value)


def pick_hidden_owner(order: list[str], results: dict, best: str) -> str | None:
    """藏边的版本只有 11 个结构配置训练过。选出来的配置不在其中时，用它们里验证成绩最好的那个。"""
    if results[best]["hidden"]:
        return best
    return next(
        (name for name in sorted(order, key=lambda n: -results[n]["valid_mrr"]) if results[name]["hidden"]),
        None,
    )


def shown(rank: dict) -> str:
    """一次 gnn_rank 的返回写成一行：括号里是对上的症状，没有写症状的是 GNN 推断的候选。"""
    return "；".join(
        item["disease"]
        + ("（" + "、".join(item["matched"]) + "）" if item["matched"] else f"（推断，相近度 {item['gnn_score']}）")
        for item in rank["candidates"]
    )


def examples(graph, core, deployed: Path, visible, hidden_owner: str | None) -> list[str]:
    """gnn_rank 实际返回什么：图谱对得上的查询，和图谱缺了一条边（被藏起来的症状）的查询。"""
    from mediagent_gnn.gnn.rank import GnnRanker

    def position(rank: dict, disease: str) -> str:
        truth = strip_suffix(graph.name_of(disease))
        for i, item in enumerate(rank["candidates"], 1):
            if strip_suffix(item["disease"]) == truth:
                return f"真实疾病「{graph.name_of(disease)}」排第 {i}"
        return f"真实疾病「{graph.name_of(disease)}」不在返回里"

    ranker = GnnRanker(deployed)
    two = next(
        queries
        for queries in written_queries(
            graph, [core.ids[row] for row in core.disease_rows if core.symptoms_of[row]]
        )
        if queries.name == "written-2"
    )
    lines = [
        "### 图谱对得上的查询",
        "",
        "从“照图谱的写法，2 个症状”的 1,000 条里等间隔取 4 条，`limit` 取 3。",
        "",
    ]
    for disease, symptoms in two.queries[::250]:
        rank = ranker.rank(graph, [graph.name_of(s) for s in symptoms], limit=3)
        lines.append(
            f"- 症状：{'、'.join(graph.name_of(s) for s in symptoms)}。"
            f"返回：{shown(rank)}。{position(rank, disease)}。"
        )
    if hidden_owner is None:
        return lines
    hidden = choose_hidden_edges(graph, frac=HOLDOUT_FRAC, seed=0)
    alone = next(queries for queries in hidden_queries(visible, hidden) if queries.name == "hidden-1")
    held_core = CoreGraph.build(visible)
    scores = gnn_scores(held_core, embeddings_of(GNN_DIR / f"{hidden_owner}-holdout", held_core), alone.queries)
    found, missed = [], []
    for row, (disease, symptoms) in enumerate(alone.queries):
        rank = int((scores[row] > scores[row][core.index[disease]]).sum()) + 1
        (found if rank <= INFERRED else missed).append((disease, symptoms))
    held = GnnRanker(GNN_DIR / f"{hidden_owner}-holdout")
    lines += [
        "",
        f"### 图谱缺了一条边的查询（{hidden_owner} 藏起 10% 症状边的版本）",
        "",
        (
            f"用被藏起来的症状单独提问，共 {len(alone.queries)} 条。GNN 推断的两个候选里有真实疾病的"
            f"只有 {len(found)} 条，下面最多列 3 条；后面再列 2 条没有的。"
        ),
        "",
    ]
    for title, cases in (("推断的候选里有真实疾病", found[:3]), ("推断的候选里没有真实疾病", missed[:: max(1, len(missed) // 2)][:2])):
        lines.append(f"**{title}**")
        lines.append("")
        for disease, symptoms in cases:
            rank = held.rank(visible, [graph.name_of(s) for s in symptoms], limit=3)
            lines.append(f"- 症状：{'、'.join(graph.name_of(s) for s in symptoms)}。返回：{shown(rank)}。{position(rank, disease)}。")
        lines.append("")
    return lines


def build_report(results: dict, order: list[str], extra: dict) -> list[str]:
    if not results:
        raise SystemExit("还没有任何配置的评测结果")
    best = max(order, key=lambda name: results[name]["valid_mrr"])
    chosen = results[best]
    lines = [
        "# GNN 排序的检索成绩",
        "",
        "由 `scripts/gnn_ablation.py` 生成。查询、打分和判对的规则与 `reports/data_analysis/kg_retrieval.md` 相同。",
        "",
        "## 一、结论",
        "",
        (
            f"- 消融组合共 {len(order)} 个配置，按验证集上的 MRR 选出来的是 **{best}**"
            f"（{chosen['label']}）。"
        ),
    ]
    for name, label in (("written-1", "1 个症状"), ("written-2", "2 个症状"), ("written-3", "3 个症状")):
        report = chosen["written"][name]
        lines.append(
            f"- {label}时，真实疾病排第 1 的比例：现行打分 {pair(report['baseline']['hit1'])}，"
            f"GNN 单独 {pair(report['gnn']['hit1'])}，保守融合 {pair(report['fused_safe']['hit1'])}"
            f"（和现行打分一样）。"
        )
    written_order = list(WRITTEN_LABELS)
    ahead = [
        name
        for name in order
        if average(results[name]["written"], written_order, "gnn", "hit1")
        > average(results[name]["written"], written_order, "baseline", "hit1")
    ]
    lines.append(
        f"- {len(order)} 个配置里，GNN 单独排序在照图谱的写法、拆开说的 8 种查询上的平均排第 1 "
        f"高于现行打分的有 {len(ahead)} 个" + (f"（{'、'.join(ahead)}）。" if ahead else "。")
    )
    hidden_owner = pick_hidden_owner(order, results, best)
    if hidden_owner:
        report = results[hidden_owner]["hidden"]["hidden-1"]
        lines.append(
            f"- 图谱藏起 10% 的症状边后（{hidden_owner}），用被藏起来的症状单独提问，真实疾病进前 5 的比例："
            f"现行打分 {pair(report['baseline']['hit5'])}，GNN 单独 {pair(report['gnn']['hit5'])}，"
            f"保守融合 {pair(report['fused_safe']['hit5'])}。"
        )
    report = chosen["diagnosis"]
    lines += [
        (
            f"- 真实题目（MedQA 诊断题 {report['n']} 道）上，真实疾病进前 5 的比例："
            f"现行打分 {pair(report['baseline']['hit5'])}，GNN 单独 {pair(report['gnn']['hit5'])}，"
            f"保守融合 {pair(report['fused_safe']['hit5'])}。"
        ),
        "",
        "## 二、选出来的配置在三种测法上的成绩",
        "",
        (
            "四种排序：现行打分（只在和症状有关联的疾病里排）；GNN 单独（在全部疾病里排）；"
            "融合（现行打分定先后，并列时由 GNN 打破，再接上图谱没对上、GNN 认为相近的疾病）；"
            "保守的融合（图谱对上的疾病顺序和现行打分完全一样，GNN 推断的、图谱没对上的疾病接在后面，"
            "gnn_rank 工具用的是这一种）。"
        ),
        "",
        "### 照图谱的写法",
        "",
        comparison_table(chosen["written"], WRITTEN_LABELS, list(WRITTEN_LABELS)),
        "",
    ]
    if hidden_owner:
        lines += [
            f"### 图谱缺边（{hidden_owner}）",
            "",
            comparison_table(
                results[hidden_owner]["hidden"], HIDDEN_LABELS, list(HIDDEN_LABELS)
            ),
            "",
        ]
    lines += [
        "### 真实题目",
        "",
        comparison_table({"diagnosis": chosen["diagnosis"]}, {"diagnosis": "MedQA 诊断题"}, ["diagnosis"]),
        "",
    ]
    if extra.get("text"):
        lines += [
            "### 对照：不用图结构，直接比名称向量",
            "",
            (
                "GNN 的输入就是节点名称的 bge 向量。这里不经过 GNN，直接拿查询里症状名称向量的平均和"
                "疾病名称的向量比相近度，在全部疾病里排。表里 GNN 一列就是这个成绩；它和上面 GNN 单独的"
                "成绩之差，就是图结构（以及训练）带来的差别。"
            ),
            "",
            comparison_table(
                extra["text"]["written"] | {"diagnosis": extra["text"]["diagnosis"]},
                WRITTEN_LABELS | {"diagnosis": "MedQA 诊断题"},
                [*WRITTEN_LABELS, "diagnosis"],
            ),
            "",
        ]
    if extra.get("deployed"):
        lines += [
            "### 部署的模型",
            "",
            extra["deployed"]["text"],
            "",
            comparison_table(
                extra["deployed"]["reports"], WRITTEN_LABELS, list(WRITTEN_LABELS)
            ),
            "",
        ]
    lines += ["## 三、消融", "", *ablation_tables(results, order)]
    if extra.get("examples"):
        lines += ["## 四、样例", "", *extra["examples"]]
    return lines


def run_config(entry, context: dict, device: str) -> None:
    """一个配置：缺的模型训练出来，再评测，结果写进 runs/gnn/_ablation/<名字>.json。"""
    directories = {"split": GNN_DIR / entry.name}
    if entry.holdout:
        directories["holdout"] = GNN_DIR / f"{entry.name}-holdout"
    for kind, path in directories.items():
        if not (path / METRICS_FILE).exists():
            train_model(
                path.name,
                entry.config,
                "holdout" if kind == "holdout" else "train",
                device,
                entry.train,
            )
    metrics = json.loads((directories["split"] / METRICS_FILE).read_text("utf-8"))
    result = evaluate_config(**context, directories=directories)
    result.update(
        label=entry.config.label()
        + ("，训练时都有这些症状的疾病都算对" if entry.train.get("positives") == "covered" else ""),
        best_epoch=metrics["best_epoch"],
        seconds=metrics["seconds"],
        valid_mrr=mean(item["mrr"] for item in metrics["valid"].values()),
    )
    (CACHE_DIR / f"{entry.name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", nargs="*", metavar="名字", help="只跑这些消融配置")
    parser.add_argument("--report-only", action="store_true", help="不训练，用已有的结果写报告")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--jobs", type=int, default=4, help="同时跑几个配置")
    args = parser.parse_args()

    try:
        entries = load_ablation(only=args.only)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    graph = KnowledgeGraph.load(semantic=False)
    core = CoreGraph.build(graph)
    split = split_diseases(core)
    hidden = choose_hidden_edges(graph, frac=HOLDOUT_FRAC, seed=0)
    visible = graph_without_symptom_edges(graph, hidden)
    tasks = load_tasks(EVAL_DIR / "medqa_mcq.jsonl")
    diagnosis, _ = diagnosis_queries(graph, tasks)
    # 三种测法用到的查询对所有配置都一样，准备一次
    context = {
        "graph": graph,
        "core": core,
        "visible": visible,
        "visible_core": CoreGraph.build(visible),
        "written": written_queries(graph, [core.ids[row] for row in split.test]),
        "hidden_sets": hidden_queries(visible, hidden),
        "diagnosis": diagnosis,
        "twins": twin_groups(core),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pending = [entry for entry in entries if not (CACHE_DIR / f"{entry.name}.json").exists()]
    if args.report_only:
        for entry in pending:
            print(f"{entry.name}：还没有评测结果，跳过（去掉 --report-only 才会训练和评测）")
    elif pending:
        print(f"要跑的配置 {len(pending)} 个，同时跑 {args.jobs} 个", flush=True)
        failed: list[str] = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_config, entry, context, args.device): entry.name for entry in pending}
            for future in as_completed(futures):
                try:
                    future.result()
                    print(f"{futures[future]}：评测完成", flush=True)
                except Exception as exc:  # 一个配置失败不影响其它的；训练输出在 runs/gnn/<模型名>.out
                    failed.append(futures[future])
                    print(f"{futures[future]}：失败（{type(exc).__name__}: {exc}）", flush=True)
        if failed:
            raise SystemExit(f"这些配置没有跑成：{'、'.join(failed)}。重跑同一条命令会只补它们")

    results = {
        entry.name: json.loads((CACHE_DIR / f"{entry.name}.json").read_text("utf-8"))
        for entry in load_ablation()
        if (CACHE_DIR / f"{entry.name}.json").exists()
    }
    order = [entry.name for entry in load_ablation() if entry.name in results]
    best = max(order, key=lambda name: results[name]["valid_mrr"])
    extra: dict = {
        # 对照：直接比名称向量。表里只有 GNN 一列有意义
        "text": {
            "written": {
                queries.name: evaluate(
                    graph, core, core.features, queries, twins=context["twins"], n_resamples=200
                )
                for queries in context["written"]
            },
            "diagnosis": evaluate(
                graph, core, core.features, diagnosis, twins=context["twins"], n_resamples=200
            ),
        }
    }
    deployed = GNN_DIR / f"{best}-all"
    if (deployed / METRICS_FILE).exists():
        metrics = json.loads((deployed / METRICS_FILE).read_text("utf-8"))
        extra["deployed"] = {
            "text": (
                f"部署用的是 {best} 的结构在全部疾病上重新训练的版本（{deployed.name}），"
                f"最好的一轮是第 {metrics['best_epoch']} 轮。下面的查询从全部疾病里抽，"
                "和 `kg_retrieval.md` 的参照同一个口径，所以这里的数字是训练集上的成绩，"
                "不能和上面只在测试集疾病上的数字直接比。"
            ),
            "reports": metrics["reports"],
        }
        extra["examples"] = examples(graph, core, deployed, visible, pick_hidden_owner(order, results, best))
    lines = build_report(results, order, extra)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n", "utf-8")
    print(f"写入 {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
