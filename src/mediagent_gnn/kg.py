"""OpenKG DiseaseKG（常见疾病信息知识图谱）原始数据的加载与基础工具。

原始文件（见 scripts/download_data.py）:
    medical.json    MongoDB 导出格式，一行一条疾病记录
    entities.json   实体列表，8 类实体
    relations.json  按关系类型分组的三元组，11 类关系
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# 人工检查症状词表时发现的爬虫噪声：多为源网页里"驻站医生"的人名或残片，
# 其中"驻站医"被挂到了 422 种疾病上。这份清单来自人工抽查，并不完备；
# 预处理时还需要配合规则（如纯英文字母、截断的名称）一起剔除。
KNOWN_NOISE_SYMPTOMS = frozenset(
    {
        "驻站医",
        "衣玉品",
        "闫铁",
        "官爵银",
        "代超",
        "商鲁翔",
        "岳军",
        "毓卓",
        "医生",
        "医师",
        "保密",
        "Doc",
        "TOM",
        "Irl",
        "WUJ",
        "HGX",
        "XYW",
        "C",
    }
)

# medical.json 中的列表字段 -> relations.json 中的（关系类型, 尾实体类型）
FIELD_RELATIONS = {
    "symptom": ("has_symptom", "Symptom"),
    "acompany": ("acompany_with", "Disease"),
    "cure_department": ("belongs_to", "Department"),
    "cure_way": ("cure_way", "Cure"),
    "check": ("need_check", "Check"),
    "common_drug": ("common_drug", "Drug"),
    "recommand_drug": ("recommand_drug", "Drug"),
    "do_eat": ("do_eat", "Food"),
    "not_eat": ("no_eat", "Food"),
    "recommand_eat": ("recommand_eat", "Food"),
}

# medical.json 中的文本属性字段
TEXT_FIELDS = (
    "desc",
    "prevent",
    "cause",
    "yibao_status",
    "get_prob",
    "get_way",
    "cure_lasttime",
    "cured_prob",
    "cost_money",
    "easy_get",
)

RELATION_NAMES = {
    "has_symptom": "症状",
    "acompany_with": "并发症",
    "belongs_to": "所属科室",
    "cure_way": "治疗方法",
    "need_check": "诊断检查",
    "common_drug": "常用药品",
    "recommand_drug": "好评药品",
    "do_eat": "宜吃",
    "no_eat": "忌吃",
    "recommand_eat": "推荐食谱",
    "drugs_of": "生产药品",
}


@dataclass(frozen=True)
class Triple:
    """一条关系：头实体 --rel_type--> 尾实体。"""

    head_type: str
    head: str
    rel_type: str
    tail_type: str
    tail: str


def normalize_name(name: str) -> str:
    """实体名规范化：统一全角/半角（NFKC）、去掉所有空白、拉丁字母转小写。"""
    return "".join(unicodedata.normalize("NFKC", name).split()).lower()


# 复合症状名里的连接词：「发热伴寒战」「腰骶部或下腰部疼痛」「咽炎、舌炎、龈炎」这类没拆开的描述
CONNECTOR = re.compile(r"[，,、；;]|伴|合并|和|及|或|与|以及")
SPLIT_PATTERN = re.compile(r"[，,、；;]|伴有|伴随|伴|合并|以及|和|及|或|与")
_ELLIPSIS = re.compile(r"(\.\.\.|…)$")


def truncated(name: str) -> bool:
    """名称是否以省略号结尾，即从网页截取时被截断，如「发热伴咳嗽、咯...」。"""
    return bool(_ELLIPSIS.search(name))


# 图谱药品名里常见的剂型后缀
DOSAGE_FORMS = (
    "薄膜衣片",
    "肠溶胶囊",
    "缓释胶囊",
    "控释片",
    "缓释片",
    "分散片",
    "肠溶片",
    "咀嚼片",
    "泡腾片",
    "软胶囊",
    "胶囊",
    "颗粒剂",
    "颗粒",
    "注射液",
    "注射用",
    "口服溶液",
    "口服液",
    "糖浆",
    "混悬液",
    "滴眼液",
    "滴丸",
    "喷雾剂",
    "气雾剂",
    "洗剂",
    "凝胶",
    "合剂",
    "溶液",
    "乳膏",
    "丸",
    "片",
    "膏",
    "贴",
    "栓",
    "散",
    "酊",
)


def drug_base_name(name: str) -> str:
    """去掉药品名末尾的剂型，如"硝苯地平缓释片" -> "硝苯地平"。"""
    for form in sorted(DOSAGE_FORMS, key=len, reverse=True):
        if name.endswith(form) and len(name) > len(form):
            return name[: -len(form)]
    return name


def load_medical(raw_dir: Path) -> list[dict]:
    """读取 medical.json，返回疾病记录列表。"""
    lines = (raw_dir / "medical.json").read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def entity_name(entity: dict) -> str:
    """entities.json 的 name 字段：疾病是字典，其余类型是字符串。"""
    name = entity["name"]
    return name["name"] if isinstance(name, dict) else name


def load_entities(raw_dir: Path) -> list[tuple[str, str]]:
    """读取 entities.json，返回（实体类型, 实体名称）列表。"""
    entities = json.loads((raw_dir / "entities.json").read_text("utf-8"))
    return [(e["label"], entity_name(e)) for e in entities]


def load_relations(raw_dir: Path) -> list[Triple]:
    """读取 relations.json，展开成三元组列表。"""
    groups = json.loads((raw_dir / "relations.json").read_text("utf-8"))
    triples = []
    for group in groups:
        for rel in group["rels"]:
            triples.append(
                Triple(
                    head_type=group["start_entity_type"],
                    head=rel["start_entity_name"],
                    rel_type=group["rel_type"],
                    tail_type=group["end_entity_type"],
                    tail=rel["end_entity_name"],
                )
            )
    return triples


def names_by_type(entities: list[tuple[str, str]]) -> dict[str, list[str]]:
    """按实体类型分组实体名。"""
    grouped: dict[str, list[str]] = {}
    for label, name in entities:
        grouped.setdefault(label, []).append(name)
    return grouped


class EntityMatcher:
    """在文本中查找图谱实体名（最长匹配）。

    匹配在规范化后的文本上进行（见 normalize_name），因此对全角/半角、
    空白、英文字母大小写不敏感。长度小于 min_len 的实体名不参与匹配。
    """

    def __init__(self, names: set[str], min_len: int = 2):
        self.min_len = min_len
        # 规范化名 -> 原始名（同一个规范名对应多个原写法时取排序后的第一个）
        self.raw_of: dict[str, str] = {}
        for name in sorted(names):
            key = normalize_name(name)
            if len(key) >= min_len:
                self.raw_of.setdefault(key, name)
        self.keys = set(self.raw_of)
        # 首字符 -> 该字符开头的实体名有哪些长度，按长度降序
        self.lengths_by_first: dict[str, list[int]] = {}
        for key in self.keys:
            self.lengths_by_first.setdefault(key[0], set()).add(len(key))
        self.lengths_by_first = {
            c: sorted(lengths, reverse=True) for c, lengths in self.lengths_by_first.items()
        }

    def find(self, text: str) -> set[str]:
        """返回文本中出现的实体原始名（已被更长的匹配覆盖的短名不计）。"""
        norm = normalize_name(text)
        found: set[str] = set()
        i = 0
        while i < len(norm):
            matched = None
            for length in self.lengths_by_first.get(norm[i], ()):
                if norm[i : i + length] in self.keys:
                    matched = norm[i : i + length]
                    break
            if matched is None:
                i += 1
                continue
            found.add(self.raw_of[matched])
            i += len(matched)
        return found
