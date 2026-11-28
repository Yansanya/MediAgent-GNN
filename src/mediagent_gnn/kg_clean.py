"""图谱预处理：把 OpenKG DiseaseKG 的原始记录清洗成节点表、边表和词典。

原始数据不动。规则分三类：
- 写法的规范化：统一全角半角、空白、大小写，不改变含义；
- 剔除确定的噪声：爬虫噪声、从括号药名里拆出来的碎片、自环、空记录。官方 relations.json
  里的每一条关系都能在这里查到去向：保留、剔除（附原因）或未采用；
- 补充检索入口：复合症状拆出的片段、病人的口语说法。这两类只增加入口，原图谱的边一条不改。

需要人来判断的清单（哪些症状是噪声、口语说法对应哪个症状）在 resources/kg/curation.toml。
"""

from __future__ import annotations

import re
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.kg import (
    CONNECTOR,
    FIELD_RELATIONS,
    SPLIT_PATTERN,
    TEXT_FIELDS,
    Triple,
    drug_base_name,
    normalize_name,
    truncated,
)

CURATION_FILE = PROJECT_ROOT / "resources" / "kg" / "curation.toml"

# 清洗后的图里的关系：中文名，以及在项目里的用途。core 进 GNN 的核心图，attribute 是疾病的属性。
RELATIONS = {
    "has_symptom": ("症状", "core"),
    "has_symptom_part": ("症状（从复合症状里拆出）", "core"),
    "common_drug": ("常用药品", "core"),
    "recommand_drug": ("好评药品", "core"),
    "acompany_with": ("并发症", "core"),
    "belongs_to": ("所属科室", "attribute"),
    "need_check": ("诊断检查", "attribute"),
    "cure_way": ("治疗方法", "attribute"),
}
PART_RELATION = "has_symptom_part"
DRUG_RELATIONS = ("common_drug", "recommand_drug")
# 每种关系的尾实体类型，用来检查边的两端是否对得上
TAIL_TYPES = {
    "has_symptom": "Symptom",
    "has_symptom_part": "Symptom",
    "common_drug": "Drug",
    "recommand_drug": "Drug",
    "acompany_with": "Disease",
    "belongs_to": "Department",
    "need_check": "Check",
    "cure_way": "Cure",
}
# 题目只要求疾病、症状、药物，食物相关的三类关系不进图
FOOD_FIELDS = ("do_eat", "not_eat", "recommand_eat")
# 官方关系里不由 medical.json 的列表产生的两类
NOT_SOURCED = {
    "drugs_of": "not_used:producer_drug",  # 在售药品（药品 -> 生产厂家）
    "Department": "not_used:department_hierarchy",  # 科室的上下级
}
OUTCOME_NAMES = {
    "kept": "保留",
    "dropped:noise_entity": "剔除：噪声症状",
    "dropped:self_loop": "剔除：自环",
    "dropped:drug_fragment": "剔除：药品碎片",
    "dropped:test_entry": "剔除：测试条目",
    "not_used:food": "未采用：食物",
    "not_used:producer_drug": "未采用：在售药品",
    "not_used:department_hierarchy": "未采用：科室上下级",
}

_CJK = re.compile(r"[\u4e00-\u9fff]")
TEST_ENTRY_SUFFIX = "-测试"  # 源网站的测试条目在名称后面带着这几个字


@dataclass(frozen=True)
class Curation:
    """人工确认过的清单。名称都是规范化之后的形式。"""

    drop: dict[str, frozenset[str]]  # 实体类型 -> 整体剔除的名称
    colloquial: dict[str, tuple[str, ...]]  # 口语说法 -> 图谱里的症状
    synonym_groups: tuple[tuple[str, ...], ...]  # 意思相同的图谱症状，只归组，不合并实体
    provenance: dict  # 清单是怎么来的，只用于写报告


@dataclass
class Graph:
    nodes: list[dict]
    edges: list[dict]
    lexicon: dict[str, list[dict]]
    stats: dict


def load_curation(path: Path = CURATION_FILE) -> Curation:
    """读清单。[drop] 是 实体类型 -> 要剔除的名称；[colloquial] 是 图谱症状 -> 它的口语说法。

    清单按"症状 -> 说法"写，方便人核对；这里倒过来存成 说法 -> 症状，供查词典用。
    """
    data = tomllib.loads(path.read_text("utf-8"))
    colloquial: dict[str, list[str]] = defaultdict(list)
    for symptom, forms in sorted(data.get("colloquial", {}).items()):
        for form in forms:
            colloquial[normalize_name(form)].append(normalize_name(symptom))
    return Curation(
        drop={
            kind: frozenset(map(normalize_name, names))
            for kind, names in data.get("drop", {}).items()
        },
        colloquial={form: tuple(targets) for form, targets in colloquial.items()},
        synonym_groups=tuple(
            tuple(map(normalize_name, group["names"])) for group in data.get("synonym_groups", [])
        ),
        provenance=dict(data.get("provenance", {})),
    )


def entity_id(entity_type: str, raw_name: str) -> str:
    """实体ID = 类型 + 规范化名。同一个名称可以既是疾病又是症状，所以类型必须进ID。"""
    return f"{entity_type}:{normalize_name(raw_name)}"


def drug_base(name: str) -> str:
    """去掉剂型后的通用名，如「硝苯地平缓释片」->「硝苯地平」。

    去掉后只剩一个字的（「单糖浆」->「单」）不是通用名，保留原名。
    """
    base = drug_base_name(name)
    return name if len(base) <= 1 else base


def symptom_parts(
    name: str, symptom_keys: set[str], colloquial: dict[str, tuple[str, ...]]
) -> list[str]:
    """复合症状名按连接词切开，返回其中本身就是图谱症状的片段（症状ID）。

    连接词两侧不一定是两个症状：「腰骶部或下腰部疼痛」拆出的「腰骶部」、「颈动脉搏动减弱或消失」
    拆出的「消失」都不是症状。所以只有本身是症状名的片段才保留；不在词表里但口语表能对上的
    （「发热伴寒战」里的「发热」）也算。
    """
    itself = normalize_name(name)
    targets: list[str] = []
    for piece in SPLIT_PATTERN.split(name):
        piece = normalize_name(piece).strip(".")
        if not piece or piece == itself:
            continue
        for key in (piece,) if piece in symptom_keys else colloquial.get(piece, ()):
            if (entity := f"Symptom:{key}") not in targets:
                targets.append(entity)
    return targets


def _has_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _union(first, second) -> list:
    """两个列表取并集，保持先后顺序。"""
    return list(dict.fromkeys([*(first or []), *(second or [])]))


def merge_records(records: list[dict]) -> tuple[list[dict], int]:
    """重名的疾病记录合并成一条：列表字段取并集，文本字段取第一条非空的。

    几条记录的各种写法留在 spellings 里，不因为合并而丢掉。返回（合并后的记录, 被合并掉的条数）。
    """
    merged: dict[str, dict] = {}
    spellings: dict[str, list[str]] = defaultdict(list)  # 规范化名 -> 各种原始写法
    for record in records:
        key = normalize_name(record["name"])
        spellings[key].append(record["name"])
        if key not in merged:
            merged[key] = {**record}
            continue
        target = merged[key]
        for field in FIELD_RELATIONS:
            target[field] = _union(target.get(field), record.get(field))
        for field in TEXT_FIELDS:
            if not _has_text(target.get(field)) and record.get(field) is not None:
                target[field] = record[field]
    for key, record in merged.items():
        record["spellings"] = spellings[key]
    return list(merged.values()), len(records) - len(merged)


class _Registry:
    """按（类型, 规范化名）登记实体，记下原始写法，用来定展示名和别名。"""

    def __init__(self) -> None:
        self.spellings: dict[str, Counter] = defaultdict(Counter)  # 实体ID -> 原始写法 -> 次数
        self.aliases: dict[str, set[str]] = defaultdict(set)  # 实体ID -> 别名

    def add(self, entity_type: str, raw_name: str) -> str:
        entity = entity_id(entity_type, raw_name)
        self.spellings[entity][raw_name] += 1
        return entity

    def display_name(self, entity: str) -> str:
        """展示名：出现最多的原始写法；次数相同取排序在前的，保证可复现。"""
        return min(self.spellings[entity].items(), key=lambda item: (-item[1], item[0]))[0]

    def keys(self, entity_type: str) -> set[str]:
        prefix = f"{entity_type}:"
        return {entity[len(prefix) :] for entity in self.spellings if entity.startswith(prefix)}

    def to_nodes(self, flags: dict, attrs: dict) -> list[dict]:
        nodes = []
        for entity in sorted(self.spellings):
            name = self.display_name(entity)
            nodes.append(
                {
                    "id": entity,
                    "type": entity.split(":", 1)[0],
                    "name": name,
                    "aliases": sorted(
                        (set(self.spellings[entity]) | self.aliases[entity]) - {name}
                    ),
                    "flags": flags.get(entity, []),
                    **attrs.get(entity, {}),
                }
            )
        return nodes


class _Cleaning:
    """一次清洗的中间状态。"""

    def __init__(self, records: list[dict], curation: Curation) -> None:
        self.curation = curation
        self.diseases, self.merged_away = merge_records(records)
        self.registry = _Registry()
        self.edges: dict[tuple[str, str, str], set[str]] = defaultdict(
            set
        )  # (头, 关系, 尾) -> 原始尾实体名
        self.fate: dict[tuple[str, str, str], str] = {}  # (关系, 头, 尾的原始名) -> 去向
        self.diseases_of: dict[str, set[str]] = defaultdict(set)  # 症状ID -> 列出它的疾病
        self.flags: dict[str, list[str]] = defaultdict(list)
        self.dropped: Counter = Counter()  # (类型, 名称) -> 牵连的关系数
        self.duplicates: Counter = Counter()  # 关系 -> 同一疾病列表内重复的条数
        self.list_items: Counter = Counter()  # 关系 -> medical.json 列表里的条数
        self.raw_names: Counter = Counter()  # (类型, 原始名) -> 次数
        self.empty_records: list[str] = []
        self.test_entries: list[str] = []  # 名称以「-测试」结尾，是源网站的测试数据
        self.self_looped: set[str] = set()  # 作为自环被丢弃的症状名（规范化后）
        self.part_targets: dict[str, list[str]] = {}  # 复合症状ID -> 片段对应的症状ID

    def run(self, official: list[Triple]) -> Graph:
        for disease in self.diseases:
            self._link(disease)
        self._split_symptoms()
        reconciliation = self._reconcile(official)
        nodes = self.registry.to_nodes(self.flags, _attributes(self.diseases))
        lexicon = build_lexicon(nodes, self.curation)
        return Graph(
            nodes=nodes,
            edges=[
                {"head": head, "relation": relation, "tail": tail, "raw": sorted(raw)}
                for (head, relation, tail), raw in sorted(self.edges.items())
            ],
            lexicon=lexicon,
            stats=self._stats(reconciliation, lexicon),
        )

    def _link(self, disease: dict) -> None:
        """把一条疾病记录的各个列表连成边，同时记下每一项的去向。"""
        head_key = normalize_name(disease["name"])
        if head_key.endswith(TEST_ENTRY_SUFFIX):
            self._drop_test_entry(disease, head_key)
            return
        disease_id = entity_id("Disease", disease["name"])
        for spelling in disease["spellings"]:  # 重名的几条记录，各种写法都登记
            self.registry.add("Disease", spelling)
        seen: set[tuple[str, str]] = set()
        kept = 0
        for field, (relation, tail_type) in FIELD_RELATIONS.items():
            for raw_tail in disease.get(field) or []:
                self.list_items[relation] += 1
                tail_key = normalize_name(raw_tail)
                if (relation, tail_key) in seen:
                    self.duplicates[relation] += 1
                seen.add((relation, tail_key))
                if field not in FOOD_FIELDS:
                    self.raw_names[(tail_type, raw_tail)] += 1
                tail_id, outcome = self._place(field, relation, tail_type, raw_tail, head_key)
                self.fate[(relation, head_key, tail_key)] = outcome
                if outcome.startswith("dropped:") and outcome != "dropped:self_loop":
                    self.dropped[(tail_type, tail_key)] += 1
                if outcome == "dropped:self_loop" and relation == "has_symptom":
                    self.self_looped.add(tail_key)
                if tail_id is None:
                    continue
                self.edges[(disease_id, relation, tail_id)].add(raw_tail)
                kept += 1
                if relation == "has_symptom":
                    self.diseases_of[tail_id].add(disease_id)
        if not kept and not _has_text(disease.get("desc")):
            # 简介为空、又没有任何关系：爬到的是一个空页面
            del self.registry.spellings[disease_id]
            self.empty_records.append(disease["name"])

    def _drop_test_entry(self, disease: dict, head_key: str) -> None:
        """源网站的测试条目（「乳腺结节-测试」）：整条不进图，它的关系逐条记为剔除。"""
        self.test_entries.append(disease["name"])
        for field, (relation, tail_type) in FIELD_RELATIONS.items():
            for raw_tail in disease.get(field) or []:
                self.list_items[relation] += 1
                self.fate[(relation, head_key, normalize_name(raw_tail))] = "dropped:test_entry"

    def _place(
        self, field: str, relation: str, tail_type: str, raw_tail: str, head_key: str
    ) -> tuple[str | None, str]:
        """决定一条列表项的去向，返回（尾实体ID 或 None, 去向）。"""
        if field in FOOD_FIELDS:
            return None, "not_used:food"
        tail_key = normalize_name(raw_tail)
        if tail_key in self.curation.drop.get(tail_type, ()):
            return None, "dropped:noise_entity"
        if field in ("symptom", "acompany") and tail_key == head_key:
            return None, "dropped:self_loop"
        if tail_type == "Drug":
            # 「肠内营养混悬液(SP)」「多维元素片(21)」这类药名，括号里的部分被爬虫拆成了单独的药品
            base = drug_base(raw_tail)
            if not _CJK.search(base):
                return None, "dropped:drug_fragment"
            tail_id = self.registry.add("Drug", base)
            if base != raw_tail:
                self.registry.aliases[tail_id].add(raw_tail)
            return tail_id, "kept"
        return self.registry.add(tail_type, raw_tail), "kept"

    def _split_symptoms(self) -> None:
        symptom_keys = self.registry.keys("Symptom")
        _check_curation(self.curation, symptom_keys)
        for symptom in sorted(self.registry.spellings):
            if not symptom.startswith("Symptom:"):
                continue
            key = symptom.split(":", 1)[1]
            if truncated(key):
                self.flags[symptom].append("truncated")
            if not CONNECTOR.search(key):
                continue
            self.flags[symptom].append("compound")
            targets = symptom_parts(
                self.registry.display_name(symptom), symptom_keys, self.curation.colloquial
            )
            if targets:
                self.part_targets[symptom] = targets
        for symptom, targets in self.part_targets.items():
            for disease_id in self.diseases_of[symptom]:
                for target in targets:
                    self.edges[(disease_id, PART_RELATION, target)].add(
                        self.registry.display_name(symptom)
                    )

    def _reconcile(self, official: list[Triple]) -> dict:
        """官方关系逐条对账：每条关系归到保留、剔除（附原因）或未采用。"""
        table: dict[str, dict] = {}
        for triple in official:
            group = f"{triple.rel_type}|{triple.head_type}"
            row = table.setdefault(group, {"raw": 0, "kept": 0, "dropped": {}, "not_used": {}})
            row["raw"] += 1
            outcome = self._outcome_of(triple)
            if outcome == "kept":
                row["kept"] += 1
            elif outcome.startswith("dropped:"):
                row["dropped"][outcome] = row["dropped"].get(outcome, 0) + 1
            else:
                row["not_used"][outcome] = row["not_used"].get(outcome, 0) + 1
        return dict(sorted(table.items()))

    def _outcome_of(self, triple: Triple) -> str:
        if triple.rel_type in NOT_SOURCED:
            return NOT_SOURCED[triple.rel_type]
        if triple.head_type in NOT_SOURCED:
            return NOT_SOURCED[triple.head_type]
        outcome = self.fate.get(
            (triple.rel_type, normalize_name(triple.head), normalize_name(triple.tail))
        )
        if outcome is None:
            raise ValueError(f"官方关系在 medical.json 里找不到来源：{triple}")
        return outcome

    def _stats(self, reconciliation: dict, lexicon: dict) -> dict:
        registry = self.registry
        node_counts = Counter(entity.split(":", 1)[0] for entity in registry.spellings)
        raw_by_type = Counter(kind for kind, _ in self.raw_names)
        raw_by_type["Disease"] = len(self.diseases) + self.merged_away
        names = {}
        for entity_type in sorted(node_counts):
            spellings = [
                raw
                for entity, counts in registry.spellings.items()
                if entity.startswith(f"{entity_type}:")
                for raw in counts
            ]
            names[entity_type] = {
                "raw": raw_by_type[entity_type],
                "kept_spellings": len(spellings),
                "rewritten": sum(normalize_name(raw) != raw for raw in spellings),
            }

        edge_counts = Counter(relation for _, relation, _ in self.edges)
        per_disease: dict[str, set[str]] = defaultdict(set)
        for head, relation, _ in self.edges:
            per_disease[head].add(relation)
        with_symptom = [d for d, rels in per_disease.items() if "has_symptom" in rels]
        with_drug = [d for d, rels in per_disease.items() if set(DRUG_RELATIONS) & rels]
        symptom_count = Counter(
            head for head, relation, _ in self.edges if relation == "has_symptom"
        )
        symptom_degree = Counter(
            tail for _, relation, tail in self.edges if relation == "has_symptom"
        )
        symptom_flags = [f for entity, f in self.flags.items() if entity.startswith("Symptom:")]
        dropped_by_type: dict[str, dict] = {}
        for (entity_type, name), count in sorted(self.dropped.items()):
            dropped_by_type.setdefault(entity_type, {})[name] = count
        kinds = Counter(entry["kind"] for entries in lexicon.values() for entry in entries)
        known = set(registry.spellings)

        return {
            "input": {
                "records": len(self.diseases) + self.merged_away,
                "relations": sum(row["raw"] for row in reconciliation.values()),
            },
            "nodes": dict(sorted(node_counts.items())),
            "edges": dict(sorted(edge_counts.items())),
            "names": names,
            "diseases": {
                "merged_away": self.merged_away,
                "empty_records": self.empty_records,
                "test_entries": self.test_entries,
                "with_symptom": len(with_symptom),
                "with_3_symptoms": sum(n >= 3 for n in symptom_count.values()),
                "with_drug": len(with_drug),
                "with_symptom_and_drug": len(set(with_symptom) & set(with_drug)),
                # 每条边的头都是疾病，所以不在 per_disease 里的疾病就是没有任何关系的
                "isolated": sorted(
                    entity
                    for entity in registry.spellings
                    if entity.startswith("Disease:") and entity not in per_disease
                ),
            },
            "shared_names": len(registry.keys("Disease") & registry.keys("Symptom")),
            "dropped": dropped_by_type,
            "duplicates": dict(sorted(self.duplicates.items())),
            "list_items": dict(sorted(self.list_items.items())),
            "reconciliation": reconciliation,
            "symptoms": {
                "truncated": sum("truncated" in f for f in symptom_flags),
                "compound": sum("compound" in f for f in symptom_flags),
                "split": len(self.part_targets),
                "part_edges": edge_counts.get(PART_RELATION, 0),
                "single_disease": sum(n == 1 for n in symptom_degree.values()),
                "fifty_or_more": sum(n >= 50 for n in symptom_degree.values()),
                # 只在"疾病把自己列为症状"里出现过的名称，清洗后不成其为症状节点
                "self_loop_only": len(self.self_looped - registry.keys("Symptom")),
                "top": [
                    [tail.split(":", 1)[1], n]
                    for tail, n in sorted(symptom_degree.items(), key=lambda kv: (-kv[1], kv[0]))[
                        :10
                    ]
                ],
            },
            "drugs": {
                "raw_names": sum(1 for kind, _ in self.raw_names if kind == "Drug"),
                "with_alias": sum(
                    bool(registry.aliases[entity])
                    for entity in registry.spellings
                    if entity.startswith("Drug:")
                ),
            },
            "lexicon": {
                "entries": len(lexicon),
                **{kind: kinds.get(kind, 0) for kind in ("name", "alias", "colloquial")},
                "colloquial_forms": len(self.curation.colloquial),
                "synonym_groups": len(self.curation.synonym_groups),
            },
            "checks": {
                "dangling_edges": sum(
                    1 for head, _, tail in self.edges if head not in known or tail not in known
                ),
                "malformed_edges": sum(
                    1
                    for head, relation, tail in self.edges
                    if not self._well_formed(head, relation, tail)
                ),
            },
        }

    @staticmethod
    def _well_formed(head: str, relation: str, tail: str) -> bool:
        """边的头都是疾病，尾的类型由关系决定。"""
        return head.startswith("Disease:") and tail.startswith(f"{TAIL_TYPES.get(relation, '?')}:")


def clean(records: list[dict], curation: Curation, official: list[Triple]) -> Graph:
    """清洗原始的疾病记录，返回节点、边、词典和统计数字。

    official 是官方 relations.json 里的全部关系，逐条对账：有一条对不上就报错。
    """
    return _Cleaning(records, curation).run(official)


def _check_curation(curation: Curation, symptom_keys: set[str]) -> None:
    """清单不能指向图谱里没有的症状；口语说法本身也不能是图谱里已有的症状名。

    已经是症状名的写法（「低烧」之于「低热」）属于同义词，应该放进同义组，而不是口语条目。
    """
    wanted = {t for targets in curation.colloquial.values() for t in targets}
    wanted |= {m for group in curation.synonym_groups for m in group}
    if missing := sorted(wanted - symptom_keys):
        raise ValueError(f"curation.toml 指向了图谱里没有的症状：{missing[:8]}")
    if clash := sorted(set(curation.colloquial) & symptom_keys):
        raise ValueError(f"口语说法本身就是图谱里的症状名，应该放进同义组：{clash[:8]}")


def _attributes(diseases: list[dict]) -> dict[str, dict]:
    """疾病的文本属性（去掉空值）和分类路径，放在节点的 attrs 字段里。"""
    attrs = {}
    for disease in diseases:
        values = {
            field: disease[field].strip() for field in TEXT_FIELDS if _has_text(disease.get(field))
        }
        values["category"] = list(disease.get("category") or [])
        attrs[entity_id("Disease", disease["name"])] = {"attrs": values}
    return attrs


def build_lexicon(nodes: list[dict], curation: Curation) -> dict[str, list[dict]]:
    """词典：各种写法 -> 实体。kind 是 name（展示名）、alias（别的写法或药品全名）或 colloquial（口语说法）。"""
    lexicon: dict[str, list[dict]] = defaultdict(list)
    for node in nodes:
        if "truncated" in node["flags"]:
            continue  # 截断的名称没法被完整写出来，不做匹配入口
        lexicon[normalize_name(node["name"])].append({"id": node["id"], "kind": "name"})
        for alias in node["aliases"]:
            lexicon[normalize_name(alias)].append({"id": node["id"], "kind": "alias"})
    for form, targets in curation.colloquial.items():
        for target in targets:
            lexicon[form].append({"id": f"Symptom:{target}", "kind": "colloquial"})
    return {
        form: sorted(entries, key=lambda entry: (entry["id"], entry["kind"]))
        for form, entries in sorted(lexicon.items())
    }
