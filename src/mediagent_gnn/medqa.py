"""MedQA（官方 data_clean 数据包）原始数据的加载与基础工具。"""

from __future__ import annotations

import json
import re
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


def question_key(q: Question) -> tuple:
    """题干、各选项内容、正确答案都相同，才算同一道题。"""
    return (q.question.strip(), tuple(sorted(str(t) for t in q.option_texts())), q.answer_text)


def question_text(q: Question) -> str:
    return q.question.strip()


# 题型判断：取题干末句里紧挨括号之前的一小段，按优先级匹配关键词
QUESTION_TYPES = (
    ("诊断", re.compile(r"诊断|最可能(的)?(是|为|的疾病)|考虑")),
    ("治疗", re.compile(r"治疗|处理|措施|药|手术|疗法")),
    ("检查", re.compile(r"检查|确诊|影像|穿刺|活检|化验|监测|筛查|试验")),
)
TYPE_NAMES = ("诊断", "治疗", "检查", "其他")


def question_type(text: str) -> str:
    """按题干末句里紧挨括号之前的关键词粗分题型。

    题干常以"（　　）。"结尾，按句号切分后末尾会是空串，所以取最后一个非空的分句。
    """
    segments = [s for s in re.split(r"[。；;]", text) if s.strip()]
    tail = re.split(r"[（(]", segments[-1])[0][-12:]
    for name, pattern in QUESTION_TYPES:
        if pattern.search(tail):
            return name
    return "其他"


# 病例题：题干以患者的性别描述开头，或开头 40 个字里出现年龄
CASE_START = re.compile(r"^(患者)?[，,、]?(男|女)")
CASE_AGE = re.compile(r"\d+\s*岁")


def is_case_question(text: str) -> bool:
    return bool(CASE_START.match(text) or CASE_AGE.search(text[:40]))


# "判断题"：问哪一项正确或错误。选项本身是一条条医学陈述，对错由命题人给定。
_JUDGE_WORDS = re.compile(r"正确|错误|合理|合适|恰当|相符|符合|准确")
_NEGATIVE = re.compile(
    r"错误|不正确|不对|不准确|不合理|不合适|不恰当|不相符|不符合|除外|不是|不属于"
)
# 提问部分的写法："下列/以下" + "哪项/哪一个/哪一组" + 至多 6 个字的动词短语（如"处理""诊断"）
# + 判别词 + "的是"。带否定词的写法要排在前面，否则"不相符合"会被切成"不相" + "符合"。
_ASK_END = re.compile(
    r"(下列|以下)?(?:(哪(一|些)?[项种个组])([^，,。；;？?]{0,6}?))?(最)?(是|属于)?"
    r"(不相符(合)?|不符合|不正确|不对|不准确|不合理|不合适|不恰当"
    r"|正确|错误|合理|合适|恰当|相符|符合|准确|不准确)"
    r"(的)?(是|项|说法|叙述|描述)?[？?]?$"
)
_GENERIC_END = re.compile(
    r"(说法|叙述|描述|选项|各项|哪(一|些)?[项种个组]|项|中|的|是|下列|以下)+$"
)
_OPTION_REFERENCE = re.compile(
    r"[（(][A-D][）)]|选项|以上|上述|均(正确|错误|不对|不)|都(正确|错误|不对|不)|都对|全都"
)


@dataclass(frozen=True)
class JudgementQuestion:
    """一道判断题拆出来的两部分。polarity 为 "pos" 表示选正确的，"neg" 表示选错误的。"""

    polarity: str
    topic: str  # 提问之前的内容，加上提问所在分句里除去提问的部分
    ask: str  # 提问部分


def _split_end(text: str, pattern: re.Pattern) -> tuple[str, str]:
    """按 pattern 从末尾切下一段，返回（剩下部分, 切下的部分）；切不了时后一段为空串。"""
    for match in pattern.finditer(text):
        if match.end() == len(text):
            return text[: match.start()], text[match.start() :]
    return text, ""


def _drop_generic(text: str) -> str:
    """去掉话题里的"下列、说法、的是"这类不承载内容的词。"""
    # "下列/以下"出现在开头或任一分句的开头
    text = re.sub(r"(?:^|(?<=[，,。；;]))\s*(下列|以下)", "", text).strip("，,。；; ")
    while True:
        stripped = _GENERIC_END.sub("", text).strip("，,。；; ")
        if stripped == text:
            return text
        text = stripped


def split_judgement(question: str) -> JudgementQuestion | None:
    """把判断题的题干拆成话题和提问两部分。

    不是判断题、或者提问部分去不干净时（如"不符合……的是"，去掉提问后陈述的语义会变），返回 None。
    """
    text = re.sub(r"[（(]\s*[）)][。？?]?\s*$", "", question.strip())
    clauses = [clause for clause in re.split(r"(?<=[，,。；;])", text) if clause.strip()]
    for index in range(len(clauses) - 1, -1, -1):
        clause = clauses[index]
        if _JUDGE_WORDS.search(clause) and re.search(r"是|项|说法|叙述|描述|有|包括", clause):
            head, ask = _split_end(clause, _ASK_END)
            topic = _drop_generic("".join(clauses[:index]) + head).strip("，,。；; ")
            negation_left = _JUDGE_WORDS.search(topic) or _NEGATIVE.search(topic)
            if negation_left or topic.endswith(("不", "非", "无", "未", "没")):
                return None
            polarity = "neg" if _NEGATIVE.search(ask or clause) else "pos"
            return JudgementQuestion(polarity, topic, ask)
    return None


def statement_like(text: str) -> bool:
    """选项是否是一条可以单独拿出来判断的陈述（而不是"以上都对"、单纯的数字等）。"""
    return len(text) >= 12 and not _OPTION_REFERENCE.search(text)
