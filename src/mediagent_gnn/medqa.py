"""MedQA（官方 data_clean 数据包）原始数据的加载与基础工具。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# data_clean/questions 下的题目文件：语言版本 -> {划分: 相对路径}
#   Mainland  中国大陆执业医师考试题（简体中文），每题 5 个选项
#   US        美国 USMLE 题目（英文），每题 4~6 个选项；train/dev/test 即其中的 4 选项子集
#   Taiwan    台湾考试题（繁体中文），每题 4 个选项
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
    "Taiwan": {
        "train": "Taiwan/train.jsonl",
        "dev": "Taiwan/dev.jsonl",
        "test": "Taiwan/test.jsonl",
    },
    # 台湾题的简体中文转写版
    "Taiwan-zh": {
        "train": "Taiwan/tw_translated_jsonl/zh/train-2zh.jsonl",
        "dev": "Taiwan/tw_translated_jsonl/zh/dev-2zh.jsonl",
        "test": "Taiwan/tw_translated_jsonl/zh/test-2zh.jsonl",
    },
}

# 题库全量文件（options 为列表、answer 为字母），用于与划分文件对账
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


def read_questions(path: Path) -> list[Question]:
    """读取一个 jsonl 文件（官方划分文件格式）里的全部题目。"""
    questions = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(_parse(line))
    return questions


def _parse(line: str) -> Question:
    d = json.loads(line)
    options = d["options"]
    if isinstance(options, dict):
        pairs = sorted(options.items())
    else:  # 题库全量文件：options 是列表
        keys = "ABCDEFG"
        pairs = sorted(zip(keys, options, strict=True))
    key = d.get("answer_idx")
    text = d["answer"]
    if key is None:  # 题库全量文件：answer 是字母
        key, text = text, dict(pairs)[text]
    return Question(
        question=d["question"],
        options=tuple(pairs),
        answer_key=key,
        answer_text=text,
        meta_info=d.get("meta_info", ""),
    )
