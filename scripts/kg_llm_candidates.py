#!/usr/bin/env python3
"""用学校网关上的模型为图谱清洗生成候选。模型只出候选，定稿靠人工逐条过目。

用法:
    uv run python -I scripts/kg_llm_candidates.py --task noise [--limit 60]
    uv run python -I scripts/kg_llm_candidates.py --task colloquial [--top 300]

noise        把症状词表分批交给模型，让它挑出不是医学症状的名称（人名、网页残留等）
colloquial   为最常见的症状给出病人口语里的说法，以及意思相同的其它图谱症状

候选写入 runs/kg_candidates/<任务>.json（不入库）。确认后的结果写进 resources/kg/curation.toml，
scripts/build_kg.py 只读那一份清单，不读这里的输出。
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT, ConfigError, load_env, load_models
from mediagent_gnn.kg import CONNECTOR, KNOWN_NOISE_SYMPTOMS, load_medical, truncated
from mediagent_gnn.llm.client import LLMClient, Reply

OUT_DIR = PROJECT_ROOT / "runs" / "kg_candidates"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "openkg_diseasekg"

NOISE_SYSTEM = (
    "你在协助清洗一个从医学网站爬取的症状词表。词表里混有爬虫噪声：源网页上医生的名字、"
    "无关的人名、职业称谓、网页残留的文字、无意义的字母或数字组合。"
)
NOISE_TOOL = {
    "type": "function",
    "function": {
        "name": "flag_noise",
        "description": "提交爬虫噪声条目，即完全不是医学内容的名称。没有要挑的条目就传空列表。",
        "parameters": {
            "type": "object",
            "properties": {
                "flagged": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "条目名称，与原文完全一致"},
                            "reason": {"type": "string", "description": "属于哪一类噪声"},
                        },
                        "required": ["name", "reason"],
                    },
                }
            },
            "required": ["flagged"],
        },
    },
}
# 标准要干脆。早先的版本问的是"是不是症状"，模型会为了一个医学词算不算症状想到输出上限。
NOISE_RULES = (
    "下面是从疾病页面抓取的症状名称（带编号）。请找出其中的爬虫噪声。\n"
    "要挑的只有这几类：人名；职业或称谓（如「医生」「营养师」）；网页残留的文字（如「测试」"
    "「保密」）；无意义的字母、数字组合；与医学无关的普通词。\n"
    "只要是医学内容就不要挑，哪怕它严格说不是症状：疾病名、综合征、体征、检查所见、解剖结构、"
    "机制、治疗操作、心理学术语、以 ... 结尾的截断片段，都不挑。\n"
    "不必逐个斟酌，直接调用 flag_noise 工具，名称要与下面完全一致。\n\n"
)

VARIANT_SYSTEM = "你在协助把一个医学症状词表和病人的口语说法对应起来，对象是中国大陆的普通患者。"
VARIANT_TOOL = {
    "type": "function",
    "function": {
        "name": "give_variants",
        "description": "为列表里的每一个症状提交它的口语说法和同义症状。",
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "symptom": {"type": "string", "description": "症状名，与原文完全一致"},
                            "colloquial": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "病人口中的说法，最多 4 个",
                            },
                            "synonyms": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "列表里意思相同的其它症状名",
                            },
                        },
                        "required": ["symptom", "colloquial", "synonyms"],
                    },
                }
            },
            "required": ["items"],
        },
    },
}
VARIANT_RULES = (
    "下面是知识图谱里的症状名（带编号）。对每一个症状：\n"
    "1. colloquial：病人口中描述它的说法，例如「腹痛」→ 肚子疼、肚子痛；「腹泻」→ 拉肚子。"
    "只写和原词不同的、患者常用的说法，最多 4 个，不要写更专业的术语。\n"
    "2. synonyms：列表里意思相同的其它症状名，例如「乏力」与「无力」。意思相近但不相同的"
    "（如「头晕」与「眩晕」）不要写，没有就留空。\n"
    "每一个症状都要给出，没有内容就传空列表。调用 give_variants 工具，名称要与下面完全一致。\n\n"
)


def symptom_vocabulary(raw_dir: Path) -> Counter:
    """症状名 -> 有多少种疾病列了它。"""
    return Counter(s for record in load_medical(raw_dir) for s in record.get("symptom", []))


def _numbered(items: list[str]) -> str:
    return "\n".join(f"{index}. {item}" for index, item in enumerate(items, 1))


def _clean(name: str) -> str:
    """模型偶尔会把编号一起写出来。"""
    return re.sub(r"^\d+[.、]\s*", "", str(name)).strip()


def _ask(client: LLMClient, system: str, rules: str, batch: list[str], tool: dict) -> Reply:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": rules + _numbered(batch)},
    ]
    return client.chat(messages, tools=[tool], tool_choice=_force(tool))


def _force(tool: dict) -> dict:
    return {"type": "function", "function": {"name": tool["function"]["name"]}}


def _in_batches(items: list, size: int) -> list[list]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def _ask_all(
    client: LLMClient, system: str, rules: str, items: list[str], tool: dict, batch_size: int
) -> tuple[list[list[str]], list[Reply]]:
    """分批询问。模型想到输出上限也没给出工具调用时，把这一批拆成两半重问。返回（各批, 对应的回复）。"""
    waiting = _in_batches(items, batch_size)
    done: list[tuple[list[str], Reply]] = []
    with ThreadPoolExecutor(max_workers=client.config.max_concurrency) as pool:
        while waiting:
            replies = list(
                pool.map(lambda batch: _ask(client, system, rules, batch, tool), waiting)
            )
            retry: list[list[str]] = []
            for batch, reply in zip(waiting, replies, strict=True):
                if reply.tool_calls or len(batch) <= 5:
                    done.append((batch, reply))
                else:
                    retry += _in_batches(batch, -(-len(batch) // 2))
            waiting = retry
    batches = [batch for batch, _ in done]
    return batches, [reply for _, reply in done]


def screen_noise(client: LLMClient, names: list[str], batch_size: int = 60) -> dict:
    """让模型挑出爬虫噪声。每批一次调用，并发由客户端限流。"""
    batches, replies = _ask_all(client, NOISE_SYSTEM, NOISE_RULES, names, NOISE_TOOL, batch_size)
    flagged, invalid, unanswered = [], [], []
    for batch, reply in zip(batches, replies, strict=True):
        found, bad = parse_flags(reply, batch)
        flagged += found
        invalid += bad
        if not reply.tool_calls:
            unanswered += batch
    return {
        "task": "noise",
        "n_names": len(names),
        "n_batches": len(batches),
        "retried": len(batches) - len(_in_batches(names, batch_size)),
        "flagged": flagged,
        "invalid": sorted(set(invalid)),
        "unanswered": unanswered,
        "usage": _usage(replies),
    }


def parse_flags(reply: Reply, batch: list[str]) -> tuple[list[dict], list[str]]:
    """取出被标记的名称；不在这一批里的名称视为模型写错了，单独记下。"""
    valid, invalid = [], []
    for call in reply.tool_calls:
        if call.name != "flag_noise":
            continue
        for item in call.arguments.get("flagged", []):
            name = _clean(item.get("name", ""))
            if name in batch:
                valid.append({"name": name, "reason": str(item.get("reason", "")).strip()})
            else:
                invalid.append(name)
    return valid, invalid


def propose_variants(client: LLMClient, symptoms: list[str], batch_size: int = 30) -> dict:
    """让模型为每个症状给出口语说法和列表内的同义症状。"""
    batches, replies = _ask_all(
        client, VARIANT_SYSTEM, VARIANT_RULES, symptoms, VARIANT_TOOL, batch_size
    )
    proposed, invalid, missing = {}, [], []
    for batch, reply in zip(batches, replies, strict=True):
        found, bad = parse_variants(reply, batch)
        proposed.update(found)
        invalid += bad
        missing += [name for name in batch if name not in found]
    return {
        "task": "colloquial",
        "n_symptoms": len(symptoms),
        "n_batches": len(batches),
        "variants": [proposed.get(name, {"colloquial": [], "synonyms": []}) for name in symptoms],
        "symptoms": symptoms,
        "invalid": sorted(set(invalid)),
        "missing": missing,
        "usage": _usage(replies),
    }


def parse_variants(reply: Reply, batch: list[str]) -> tuple[dict[str, dict], list[str]]:
    found: dict[str, dict] = {}
    invalid = []
    for call in reply.tool_calls:
        if call.name != "give_variants":
            continue
        for item in call.arguments.get("items", []):
            name = _clean(item.get("symptom", ""))
            if name in batch:
                found[name] = {
                    "colloquial": sorted(
                        {_clean(c) for c in item.get("colloquial", []) if _clean(c)}
                    ),
                    "synonyms": sorted({_clean(c) for c in item.get("synonyms", []) if _clean(c)}),
                }
            else:
                invalid.append(name)
    return found, invalid


def _usage(replies: list[Reply]) -> dict:
    keys = ("prompt_tokens", "completion_tokens", "reasoning_tokens")
    return {key: sum(reply.usage.get(key, 0) for reply in replies) for key in keys}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", choices=("noise", "colloquial"), required=True)
    parser.add_argument("--model", default="gateway-deepseek")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, help="noise：只看前多少个名称（试跑用）")
    parser.add_argument("--top", type=int, default=300, help="colloquial：覆盖最常见的多少个症状")
    args = parser.parse_args()

    load_env()
    try:
        model_config = load_models()[args.model]
    except (KeyError, ConfigError) as exc:
        raise SystemExit(f"没有名为 {args.model} 的模型配置，或者缺少密钥：{exc}") from None
    client = LLMClient(
        replace(model_config, max_concurrency=args.concurrency), cache_dir=OUT_DIR.parent / "_cache"
    )

    vocabulary = symptom_vocabulary(RAW_DIR)
    if args.task == "noise":
        names = sorted(vocabulary)
        if args.limit:
            names = names[: args.limit]
        result = screen_noise(client, names)
        print(f"看了 {result['n_names']} 个名称，挑出 {len(result['flagged'])} 个：")
        for item in result["flagged"]:
            print(f"  {item['name']}（{vocabulary.get(item['name'], 0)} 种疾病）：{item['reason']}")
        print(
            f"写错的名称 {len(result['invalid'])} 个，没有工具调用的名称 {len(result['unanswered'])} 个"
        )
    else:
        plain = [
            name
            for name, _ in vocabulary.most_common()
            if name not in KNOWN_NOISE_SYMPTOMS
            and not truncated(name)
            and not CONNECTOR.search(name)
        ]
        symptoms = plain[: args.top]
        result = propose_variants(client, symptoms)
        for name, item in zip(symptoms, result["variants"], strict=True):
            print(
                f"{name}（{vocabulary[name]}）| 口语：{'、'.join(item['colloquial'])} | 同义：{'、'.join(item['synonyms'])}"
            )
        print(f"写错的名称 {len(result['invalid'])} 个，没有给出的症状 {len(result['missing'])} 个")

    result["model"] = model_config.model
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"{args.task}-{args.model}.json"
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    print(f"用量 {result['usage']}，结果在 {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
