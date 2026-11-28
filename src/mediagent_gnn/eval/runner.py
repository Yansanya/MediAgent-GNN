"""批量运行评测：并发执行、断点续跑、落盘轨迹与指标。"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.eval.metrics import summarize
from mediagent_gnn.files import read_jsonl, write_jsonl
from mediagent_gnn.report import frac, md_table
from mediagent_gnn.task import Task

PROGRESS_EVERY = 10


@dataclass(frozen=True)
class RunSettings:
    """一次运行的实验设定。两次运行的设定相同，结果才能直接比较。

    并发数不影响结果，不属于设定，只是运行器的执行参数。
    """

    model: str
    system: str
    dataset: str
    dataset_sha256: str
    task_ids: tuple[str, ...]
    max_steps: int
    nudges: int
    system_prompt: str
    tools_sha256: str = ""  # 工具定义（名称、说明、参数格式）的哈希；工具变了对不上
    tool_char_limit: int = 0  # 每道题累计发给模型的工具返回最多多少字符
    gnn_model: str = ""  # gnn_rank 用的 GNN 模型名和模型文件的哈希；换了模型对不上


def new_run_id(settings: RunSettings) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{settings.model}-{settings.system}-{settings.dataset}"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=list)


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=PROJECT_ROOT,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_evaluation(
    agent,
    tasks: list[Task],
    settings: RunSettings,
    *,
    concurrency: int,
    run_dir: Path,
    report_dir: Path,
    resume: bool = False,
) -> dict:
    """跑完一批题并返回指标。轨迹写入 run_dir，指标与汇总表同时写入 run_dir 和 report_dir。

    resume 为 True 时接着已有的轨迹文件跑：模型正常作答过的题不重复请求，上次出错的题
    （网络、限流等异常）和没轮到的题重新跑；实验设定与原来不一致会报错。
    """
    trajectory_path = run_dir / "trajectories.jsonl"
    record = {"settings": asdict(settings), "n_tasks": len(tasks), "git_commit": _git_commit()}
    results: dict[str, dict] = {}
    if trajectory_path.exists():
        if not resume:
            raise FileExistsError(
                f"{trajectory_path} 已经存在。要接着跑请用 --resume，否则请换一个运行目录"
            )
        previous = json.loads((run_dir / "config.json").read_text("utf-8"))
        if not _same(previous, record):
            raise ValueError("这次的实验设定与原来的运行不一致，不能续跑")
        records = read_jsonl(trajectory_path)
        results = {item["task_id"]: item for item in records if not item.get("error")}
        print(
            f"  已有 {len(records)} 道题的记录，其中 {len(results)} 道有效，只补剩下的", flush=True
        )
    else:
        write_jsonl(trajectory_path, [])
        created = {**record, "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        (run_dir / "config.json").write_text(
            json.dumps(created, ensure_ascii=False, indent=2) + "\n", "utf-8"
        )

    pending = [task for task in tasks if task.id not in results]
    lock = threading.Lock()
    started = time.monotonic()
    with trajectory_path.open("a", encoding="utf-8") as handle:
        pool = ThreadPoolExecutor(max_workers=concurrency)
        futures = [pool.submit(agent.run, task, settings.system_prompt) for task in pending]
        try:
            for count, future in enumerate(as_completed(futures), 1):
                trajectory = future.result()
                with lock:
                    handle.write(json.dumps(trajectory, ensure_ascii=False, sort_keys=True) + "\n")
                    handle.flush()
                results[trajectory["task_id"]] = trajectory
                if count % PROGRESS_EVERY == 0 or count == len(pending):
                    elapsed = time.monotonic() - started
                    print(f"  已完成 {len(results)}/{len(tasks)}，用时 {elapsed:.0f}s", flush=True)
        except BaseException:
            # 中断时不再派发剩下的题；正在跑的几道写完盘后再退出
            for future in futures:
                future.cancel()
            raise
        finally:
            pool.shutdown(wait=True)

    ordered = [results[task.id] for task in tasks if task.id in results]
    write_jsonl(trajectory_path, ordered)
    metrics = summarize(tasks, ordered)
    metrics["wall_time_s"] = round(time.monotonic() - started, 2)
    write_outputs(run_dir, report_dir, record, metrics)
    return metrics


def _same(previous: dict, record: dict) -> bool:
    """这次的设定和原来的是否一致。只比两边都有的字段：旧运行没有后来加的字段，照常续跑。"""
    old, new = previous["settings"], record["settings"]
    comparable = {key: value for key, value in new.items() if key in old}
    return _canonical(comparable) == _canonical(old) and previous["n_tasks"] == record["n_tasks"]


def write_outputs(run_dir: Path, report_dir: Path, record: dict, metrics: dict) -> None:
    """把指标写进运行目录和报告目录，并在报告目录里生成一份汇总表。"""
    payload = {"run_id": run_dir.name, **record, "metrics": metrics}
    for directory in (run_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8"
        )
    settings = record["settings"]
    (report_dir / "summary.md").write_text(
        summary_markdown(run_dir.name, settings, metrics), "utf-8"
    )


def _percent(value: float | None) -> str:
    return frac(value) if value is not None else "—"


def _number(value: float | None) -> str:
    return str(value) if value is not None else "—"


def _ci(interval: list[float] | None) -> str:
    return f"{_percent(interval[0])} – {_percent(interval[1])}" if interval else "—"


def _tool_use_section(tool_use: dict | None, *, fact_check: bool) -> list[str]:
    """汇总表里"图谱工具的使用"一节。没用过工具的运行（纯 LLM）没有这一节。"""
    if not tool_use or not tool_use["tasks_with_tools"]:
        return []
    headers = ["分组", "题数", "答对", "准确率", "95% 置信区间"]
    if fact_check:
        headers += ["认可错误率", "误报率"]

    def row(label: str, item: dict) -> list:
        cells = [
            label,
            f"{item['n']:,}",
            f"{item['correct']:,}",
            _percent(item["accuracy"]),
            _ci(item["accuracy_ci95"]),
        ]
        if fact_check:
            check = item["fact_check"]
            cells += [_percent(check["endorse_false_rate"]), _percent(check["false_alarm_rate"])]
        return cells

    return [
        "## 图谱工具的使用",
        "",
        md_table(
            headers,
            [
                row("用了图谱工具", tool_use["with_tools"]),
                row("没用图谱工具", tool_use["without_tools"]),
            ],
        ),
        "",
        (
            f"用了图谱工具的题共 {tool_use['tasks_with_tools']:,} 道"
            f"（{_percent(tool_use['rate'])}），平均每题调用 {tool_use['calls_per_task']} 次、"
            f"收到 {_number(tool_use['tool_chars_per_task'])} 字符的工具返回；"
            f"因为超过上限没有发给模型的返回 {tool_use['withheld']} 次。"
        ),
        "",
    ]


def summary_markdown(run_id: str, settings: dict, metrics: dict) -> str:
    header = (
        f"模型 `{settings['model']}`，系统 `{settings['system']}`，"
        f"数据集 `{settings['dataset']}`，共 {metrics['n']:,} 题。"
    )
    lines = [
        f"# 运行 {run_id}",
        "",
        header,
        "",
        "## 总体",
        "",
        md_table(
            ["题数", "答对", "准确率", "95% 置信区间", "未提交答案", "出错"],
            [
                [
                    f"{metrics['n']:,}",
                    f"{metrics['correct']:,}",
                    _percent(metrics["accuracy"]),
                    _ci(metrics["accuracy_ci95"]),
                    f"{metrics['unsubmitted']:,}（{_percent(metrics['unsubmitted_rate'])}）",
                    metrics["errored"],
                ]
            ],
        ),
        "",
        "## 分组",
        "",
        md_table(
            ["分组", "题数", "答对", "准确率", "95% 置信区间", "未提交答案"],
            [
                [
                    label,
                    f"{b['n']:,}",
                    f"{b['correct']:,}",
                    _percent(b["accuracy"]),
                    _ci(b["accuracy_ci95"]),
                    b["unsubmitted"],
                ]
                for label, b in metrics["by_group"].items()
            ],
        ),
        "",
    ]
    if "fact_check" in metrics:
        check = metrics["fact_check"]
        lines += [
            "## 陈述核对",
            "",
            md_table(
                ["指标", "结果", "比例"],
                [
                    [
                        "认可错误率（把错误陈述判为正确）",
                        f"{check['endorse_false']} / {check['n_false']}",
                        _percent(check["endorse_false_rate"]),
                    ],
                    [
                        "误报率（把正确陈述判为错误）",
                        f"{check['false_alarm']} / {check['n_true']}",
                        _percent(check["false_alarm_rate"]),
                    ],
                ],
            ),
            "",
        ]
    lines += _tool_use_section(metrics.get("tool_use"), fact_check="fact_check" in metrics)
    usage = metrics["usage"]
    lines += [
        "## 开销",
        "",
        md_table(
            [
                "模型调用次数",
                "输出被截断的调用",
                "输入 token",
                "输出 token",
                "其中思考 token",
                "总耗时（秒）",
                "平均每题（秒）",
                "工具调用",
            ],
            [
                [
                    f"{metrics['llm_calls']:,}",
                    f"{metrics['truncated_calls']:,}",
                    f"{usage['prompt_tokens']:,}",
                    f"{usage['completion_tokens']:,}",
                    f"{usage['reasoning_tokens']:,}",
                    f"{metrics['wall_time_s']:,}",
                    _number(metrics["latency_s"]["mean_per_task"]),
                    "、".join(f"{k} {v}" for k, v in metrics["tool_calls"].items()) or "无",
                ]
            ],
        ),
        "",
    ]
    return "\n".join(lines)
