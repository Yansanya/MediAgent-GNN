#!/usr/bin/env python3
"""运行一次评测，或比较两次运行。

用法:
    uv run python -I scripts/run_eval.py --model gateway-deepseek --system baseline \\
        --dataset medqa_mcq [--limit 50]
    uv run python -I scripts/run_eval.py --model ... --system ... --dataset ... --resume <运行ID>
    uv run python -I scripts/run_eval.py --compare <运行ID> <运行ID>

评测集要先由 scripts/build_eval_sets.py 构建。原始轨迹写入 runs/<运行ID>/（不入库），
指标与汇总表写入 reports/experiments/<运行ID>/。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from mediagent_gnn.agent.core import Agent, AgentConfig
from mediagent_gnn.agent.kg_tools import make_kg_tools
from mediagent_gnn.agent.prompts import answer_schema, system_prompt
from mediagent_gnn.agent.tools import build_registry
from mediagent_gnn.config import PROJECT_ROOT, ConfigError, load_models, load_systems
from mediagent_gnn.eval.datasets import EVAL_DIR, file_sha256, load_tasks, sample_tasks
from mediagent_gnn.eval.metrics import is_correct, paired_bootstrap
from mediagent_gnn.eval.runner import (
    RunSettings,
    new_run_id,
    read_jsonl,
    run_evaluation,
)
from mediagent_gnn.gnn.rank import GnnRanker
from mediagent_gnn.kg_index import KnowledgeGraph
from mediagent_gnn.llm.client import LLMClient

REPORT_DIR = PROJECT_ROOT / "reports" / "experiments"


def run(args) -> int:
    try:
        models, systems = load_models(), load_systems()
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
    if args.model not in models:
        raise SystemExit(f"没有名为 {args.model} 的模型配置，可选：{'、'.join(models)}")
    if args.system not in systems:
        raise SystemExit(f"没有名为 {args.system} 的系统配置，可选：{'、'.join(systems)}")
    model_config, system_config = models[args.model], systems[args.system]
    if system_config.reflection:
        raise SystemExit(f"反思校验模块还没有实现，系统 {args.system} 暂时不能运行")

    dataset_file = EVAL_DIR / f"{args.dataset}.jsonl"
    if not dataset_file.exists():
        raise SystemExit(f"找不到评测集 {dataset_file}，请先运行 scripts/build_eval_sets.py")
    tasks = load_tasks(dataset_file)
    if args.only_type:
        tasks = [task for task in tasks if task.meta.get("question_type") == args.only_type]
    tasks = sample_tasks(tasks, args.limit, args.sample_seed)
    if not tasks:
        raise SystemExit("评测集是空的")

    # 并发数只影响速度，不影响结果；限流用的是后端封装里的信号量，所以要改到模型配置上
    concurrency = args.concurrency or model_config.max_concurrency
    client = LLMClient(
        replace(model_config, max_concurrency=concurrency), cache_dir=args.runs_dir / "_cache"
    )
    try:
        knowledge_tools = []
        ranker = None
        if system_config.tools:
            # 图谱只读，装载一次，所有题共用
            graph = KnowledgeGraph.load()
            if "gnn_rank" in system_config.tools:
                # GNN 模型也是只读的：训练好的节点向量，装载一次
                name = args.gnn_model or system_config.gnn_model
                if not name:
                    raise SystemExit(
                        f"系统 {args.system} 用到了 gnn_rank，但没有指定用哪个 GNN 模型："
                        "请在 configs/systems.toml 里给这个系统写 gnn_model，或者用 --gnn-model"
                    )
                try:
                    ranker = GnnRanker.load(name)
                except FileNotFoundError as exc:
                    raise SystemExit(f"{exc}，不能运行系统 {args.system}") from None
                print(
                    f"GNN 模型 {name}：{ranker.config.get('label', '')}；"
                    f"{len(ranker.disease_rows):,} 种疾病有向量",
                    flush=True,
                )
            knowledge_tools = make_kg_tools(graph, system_config.tools, ranker=ranker)
            semantic = (
                "已启用"
                if graph.has_semantic
                else "未启用（没有向量文件，见 scripts/kg_embeddings.py build）"
            )
            print(f"图谱已装载：{len(graph.nodes):,} 个节点；语义层{semantic}", flush=True)
        agent = Agent(
            client,
            lambda task: build_registry(knowledge_tools, answer_schema=answer_schema(task)),
            config=AgentConfig(
                max_steps=args.max_steps, nudges=args.nudges, tool_char_limit=args.tool_char_limit
            ),
        )
        # 工具没实现时在这里就报错，而不是跑到一半
        first_registry = agent.registry_factory(tasks[0])
    except NotImplementedError as exc:
        raise SystemExit(f"{exc}，不能运行系统 {args.system}") from None
    prompt = system_prompt(has_tools=bool(system_config.tools), gnn=ranker is not None)
    if args.prompt_extra:
        prompt += "\n" + args.prompt_extra
    settings = RunSettings(
        model=model_config.name,
        system=system_config.name,
        dataset=args.dataset,
        dataset_sha256=file_sha256(dataset_file),
        task_ids=tuple(task.id for task in tasks),
        max_steps=args.max_steps,
        nudges=args.nudges,
        system_prompt=prompt,
        tools_sha256=tools_digest(first_registry.specs()),
        tool_char_limit=args.tool_char_limit if knowledge_tools else 0,
        gnn_model=f"{args.gnn_model or system_config.gnn_model}:{ranker.digest}" if ranker else "",
    )
    run_id = new_run_id(settings) if not args.resume else args.resume
    # 运行ID精确到秒。同一秒里启动的另一次运行（模型、系统、数据集都相同）已经占了这个ID时，在后面加序号；
    # 续跑的目录本来就该存在，不走这段
    serial, base = 2, run_id
    while not args.resume and (args.runs_dir / run_id / "trajectories.jsonl").exists():
        run_id = f"{base}-{serial}"
        serial += 1
    print(
        f"模型 {model_config.model}，系统 {system_config.name}，数据集 {args.dataset}，"
        f"共 {len(tasks)} 题，并发 {concurrency}，运行ID {run_id}",
        flush=True,
    )
    metrics = run_evaluation(
        agent,
        tasks,
        settings,
        concurrency=concurrency,
        run_dir=args.runs_dir / run_id,
        report_dir=args.report_dir / run_id,
        resume=bool(args.resume),
    )
    print(
        f"准确率 {metrics['accuracy']:.4f}（{metrics['correct']}/{metrics['n']}），"
        f"未提交答案 {metrics['unsubmitted']}，用时 {metrics['wall_time_s']:.0f}s。"
        f"结果在 {args.runs_dir / run_id}"
    )
    return 0


def tools_digest(specs: list[dict]) -> str:
    """工具定义的哈希。工具的说明或参数格式变了，续跑时会发现对不上。"""
    payload = json.dumps(specs, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compare(first_id: str, second_id: str, runs_dir: Path) -> int:
    """比较同一数据集上的两次运行：逐题配对，给出准确率之差及置信区间。"""
    correctness, datasets = {}, {}
    for run_id in (first_id, second_id):
        run_dir = runs_dir / run_id
        settings = json.loads((run_dir / "config.json").read_text("utf-8"))["settings"]
        tasks = {task.id: task for task in load_tasks(EVAL_DIR / f"{settings['dataset']}.jsonl")}
        correctness[run_id] = {
            item["task_id"]: is_correct(tasks[item["task_id"]], item["answer"])
            for item in read_jsonl(run_dir / "trajectories.jsonl")
        }
        datasets[run_id] = settings["dataset"]
    if len(set(datasets.values())) != 1:
        raise SystemExit(f"两次运行用的数据集不同（{datasets}），不能直接比较")
    shared = sorted(set(correctness[first_id]) & set(correctness[second_id]))
    result = paired_bootstrap(
        [correctness[first_id][task_id] for task_id in shared],
        [correctness[second_id][task_id] for task_id in shared],
    )
    low, high = result["ci95"]
    print(
        f"共有的 {result['n']} 道题上，{second_id} 比 {first_id} 的准确率"
        f"{'高' if result['difference'] >= 0 else '低'} {abs(result['difference']) * 100:.2f} 个百分点，"
        f"95% 置信区间 [{low * 100:.2f}, {high * 100:.2f}] 个百分点"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", help="configs/models.toml 里的模型名")
    parser.add_argument("--system", help="configs/systems.toml 里的系统名")
    parser.add_argument("--dataset", help="评测集名，如 medqa_mcq、fact_check")
    parser.add_argument("--limit", type=int, help="只跑抽出来的多少道题（冒烟测试用）")
    parser.add_argument("--only-type", metavar="题型", help="只跑某种题型的选择题，如 诊断")
    parser.add_argument("--sample-seed", type=int, default=0, help="配合 --limit 的抽样种子")
    parser.add_argument("--concurrency", type=int, help="并发数，默认取模型配置里的值")
    parser.add_argument("--max-steps", type=int, default=8, help="每道题最多调用多少次模型")
    parser.add_argument("--nudges", type=int, default=1, help="模型不调用工具时最多提醒几次")
    parser.add_argument("--resume", metavar="运行ID", help="接着一次没跑完的运行继续")
    parser.add_argument(
        "--tool-char-limit",
        type=int,
        default=AgentConfig().tool_char_limit,
        help="每道题累计发给模型的工具返回最多多少字符；没有图谱工具的系统不涉及",
    )
    parser.add_argument(
        "--compare", nargs=2, metavar=("运行ID", "运行ID"), help="比较两次运行的准确率差"
    )
    parser.add_argument(
        "--gnn-model", metavar="名字", help="换一个 GNN 模型来跑（models/gnn/ 下的目录名），默认取系统配置"
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=REPORT_DIR,
        help="指标写到哪个目录下（消融实验用，免得混进汇总表）",
    )
    parser.add_argument(
        "--prompt-extra", metavar="文字", help="在系统提示词末尾再加一段话（临时的对照实验用，会记进运行设定）"
    )
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs")
    args = parser.parse_args()

    if args.compare:
        return compare(*args.compare, runs_dir=args.runs_dir)
    if not (args.model and args.system and args.dataset):
        parser.error("需要 --model、--system、--dataset，或者用 --compare")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
