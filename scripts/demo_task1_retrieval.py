"""生成任务1固定演示：口语症状成功检索与证据不足。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mediagent_gnn.kg_index import KnowledgeGraph

CASES = (
    ("colloquial", ["胸口疼", "喘不上气", "心里发慌"]),
    ("insufficient", ["最近总觉得不舒服", "情况时好时坏"]),
)


def run() -> dict:
    graph = KnowledgeGraph.load(semantic=False)
    return {
        name: {"input": symptoms, "result": graph.retrieve_candidates(symptoms, limit=5)}
        for name, symptoms in CASES
    }


def markdown(data: dict) -> str:
    lines = ["# 任务1固定检索案例", ""]
    for name, case in data.items():
        result = case["result"]
        lines += [f"## {name}", "", f"- 用户输入：{case['input']}", f"- 状态：{result['status']}"]
        if result["symptoms"]:
            lines.append("- 实体链接：")
            for symptom in result["symptoms"]:
                matches = [
                    f"{item['symptom']} ({item['symptom_id']}, {item['matched_by']})"
                    for item in symptom["matches"]
                ]
                lines.append(f"  - {symptom['query']} → {', '.join(matches)}")
        if result["unmatched"]:
            lines.append(f"- 未匹配：{result['unmatched']}")
        if result["candidates"]:
            lines.append("- Top-5：")
            for candidate in result["candidates"]:
                evidence = [item["evidence_id"] for item in candidate["evidence"]]
                lines.append(
                    f"  - {candidate['rank']}. {candidate['disease']} "
                    f"({candidate['disease_id']}, score={candidate['kg_score']})；证据={evidence}"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    data = run()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf-8")
    args.report.write_text(markdown(data), "utf-8")
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
