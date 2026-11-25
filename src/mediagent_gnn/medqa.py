"""MedQA（官方 data_clean 数据包）原始数据的加载与基础工具。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase

# data_clean/questions 下的题目文件：语言版本 -> {划分: 相对路径}
#   Mainland          中国大陆执业医师考试题（简体中文），每题 5 个选项
#   Mainland-4options 同一批题的 4 选项版
#   US                美国 USMLE 题目（英文），每题 5 个选项（部分由更多选项删减而来）
#   US-4options       同一批题的 4 选项版；官方只随 MetaMap 短语文件一起发布，文件名带 phrases
#   Taiwan            台湾考试题（繁体中文），每题 4 个选项
#   Taiwan-zh         台湾题的简体中文转写版
QUESTION_FILES = {
    "Mainland": {
        "train": "Mainland/train.jsonl",
        "dev": "Mainland/dev.jsonl",
        "test": "Mainland/test.jsonl",
    },
    "Mainland-4options": {
        "train": "Mainland/4_options/train.jsonl",
        "dev": "Mainland/4_options/dev.jsonl",
        "test": "Mainland/4_options/test.jsonl",
    },
    "US": {
        "train": "US/train.jsonl",
        "dev": "US/dev.jsonl",
        "test": "US/test.jsonl",
    },
    "US-4options": {
        "train": "US/4_options/phrases_no_exclude_train.jsonl",
        "dev": "US/4_options/phrases_no_exclude_dev.jsonl",
        "test": "US/4_options/phrases_no_exclude_test.jsonl",
    },
    "Taiwan": {
        "train": "Taiwan/train.jsonl",
        "dev": "Taiwan/dev.jsonl",
        "test": "Taiwan/test.jsonl",
    },
    "Taiwan-zh": {
        "train": "Taiwan/tw_translated_jsonl/zh/train-2zh.jsonl",
        "dev": "Taiwan/tw_translated_jsonl/zh/dev-2zh.jsonl",
        "test": "Taiwan/tw_translated_jsonl/zh/test-2zh.jsonl",
    },
}

# 题库全量文件（answer 是正确选项的字母），用于与划分文件对账。
# 大陆、台湾题库的 options 是不带字母的列表，美国题库的 options 是带字母的字典。
QBANK_FILES = {
    "Mainland": "Mainland/chinese_qbank.jsonl",
    "US": "US/US_qbank.jsonl",
    "Taiwan": "Taiwan/taiwanese_qbank.jsonl",
}

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Question:
    """一道选择题。"""

    question: str
    options: tuple[tuple[str, str], ...]  # （选项字母, 选项内容），按字母排序
    answer_key: str  # 正确选项字母
    answer_text: str  # 正确选项内容
    meta_info: str  # 题目来源/章节

    @property
    def n_options(self) -> int:
        return len(self.options)

    def option_texts(self) -> list[str]:
        return [text for _, text in self.options]


def _reject_constant(value: str) -> None:
    raise ValueError(f"非法的 JSON 常量 {value}")


def read_questions(path: Path, *, strict: bool = True) -> list[Question]:
    """读取一个 jsonl 文件里的全部题目。

    题库全量文件里有少量 NaN 这样的非法 JSON 常量（官方划分文件里没有）。strict=True 时
    遇到就报错并指出行号；否则按 Python 的 float 保留原值，交给调用方处理。
    """
    parse_constant = _reject_constant if strict else float
    questions = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line, parse_constant=parse_constant)
            except ValueError as exc:
                raise ValueError(f"{path} 第 {lineno} 行：{exc}") from exc
            questions.append(_parse(record))
    return questions


def _parse(d: dict) -> Question:
    """把一条记录转成 Question。

    划分文件里 answer 是正确选项的内容，并带有 answer_idx；
    题库全量文件里 answer 是正确选项的字母。
    """
    options = d["options"]
    if isinstance(options, dict):
        pairs = sorted(options.items())
    else:  # 大陆、台湾的题库全量文件：options 是不带字母的列表
        pairs = sorted(zip(ascii_uppercase[: len(options)], options, strict=True))
    key = d.get("answer_idx")
    if key is None:
        key = d["answer"]
        text = dict(pairs)[key]
    else:
        text = d["answer"]
    return Question(
        question=d["question"],
        options=tuple(pairs),
        answer_key=key,
        answer_text=text,
        meta_info=d.get("meta_info", ""),
    )
