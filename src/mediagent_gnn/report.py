"""分析脚本共用的统计与 Markdown 输出工具。"""

from __future__ import annotations

import statistics


def quantile(ordered: list, q: float):
    """已排序列表的经验分位数（最近秩）。"""
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def describe(values: list) -> dict:
    """一组数值的常用统计量。"""
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "mean": round(statistics.fmean(ordered), 2),
        "p95": quantile(ordered, 0.95),
        "max": ordered[-1],
    }


def pct(part: int, whole: int) -> str:
    """part / whole 的百分比字符串。"""
    return f"{part / whole * 100:.1f}%"


def frac(value: float) -> str:
    """0 到 1 之间的小数写成百分比字符串。"""
    return f"{value * 100:.1f}%"


def yes_no(ok: bool) -> str:
    return "✓" if ok else "✗"


def md_table(headers: list, rows: list) -> str:
    """生成 Markdown 表格。"""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)
