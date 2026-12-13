"""清洗后的图谱在内存里的索引：名称怎么对到节点、疾病详情、按症状筛查。供 Agent 的图谱工具使用。

图谱不大（两万多个节点、二十多万条边），整个放进内存，用字典和倒排索引就够了，不需要检索引擎。
这个类的对象建好之后只读，可以多线程共用。
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.files import read_jsonl
from mediagent_gnn.kg import EntityMatcher, normalize_name

KG_DIR = PROJECT_ROOT / "data" / "processed" / "kg"
VECTORS_FILE = "vectors.npz"  # 旧 GNN 加载器使用；保持任务间路径不变
SEMANTIC_VECTORS_FILE = "semantic_vectors.npz"  # 任务一的多表述语义索引

TYPE_LABELS = {
    "Disease": "疾病",
    "Symptom": "症状",
    "Drug": "药品",
    "Check": "检查项目",
    "Cure": "治疗方法",
    "Department": "科室",
}
LABEL_TYPES = {label: entity_type for entity_type, label in TYPE_LABELS.items()}
# kg_search 默认查这三类
SEARCH_TYPES = ("Disease", "Symptom", "Drug")

# 怎么对上的，从最可靠到最不可靠。前一层有结果就不再往下。
MATCH_LABELS = {
    "name": "规范名",
    "alias": "别名",
    "colloquial": "口语说法",
    "contain": "包含",
    "fuzzy": "模糊",
    "semantic": "语义相近",
}
# 同一个病的两种写法之间常差的字（综合征 / 综合症、黏膜 / 粘膜、疱疹 / 泡疹）；名称末尾多一个
# 「病」或「症」也算。医学名称里差一个字往往就是不同的病（「甲状腺」和「甲状旁腺」、
# 「支原体肺炎」和「衣原体肺炎」），所以「模糊」只认这几种固定的写法差异。
VARIANT_CHARS = (frozenset("症征"), frozenset("黏粘"), frozenset("疱泡"))
TAIL_CHARS = "症病"
# 清单里的项数到了这些数，多半是网页上的前几项被截断了
PARTIAL_AT = {"need_check": 8, "has_symptom": 10, "recommand_drug": 10, "common_drug": 4}
SEMANTIC_MAX_CHARS = 12  # 长句子按语义找短名称不可靠
SEMANTIC_LIMIT = 3  # 语义层最多给几个候选
SEMANTIC_EXPANDED_TYPES = ("Symptom",)  # 用户输入是症状；药品/疾病别名保留给精确词典层
NEAR_IDENTICAL = 0.9  # 包含层已经有结果时，语义相近度不低于这个数的名称也一并给出
# 名称里的限定词。限定词不同的两个名称是不同的病（「急性阑尾炎」和「慢性阑尾炎」），而嵌入模型
# 给它们的相近度和真正的同义词一样高，光靠阈值分不开。所以语义层只在限定词相同的名称里找。
QUALIFIERS = (
    "急性",
    "慢性",
    "亚急性",
    "过敏性",
    "病毒性",
    "细菌性",
    "真菌性",
    "结核性",
    "化脓性",
    "风湿性",
    "恶性",
    "良性",
    "原发性",
    "继发性",
    "先天性",
    "后天性",
    "流行性",
    "传染性",
    "出血性",
    "缺血性",
    "阻塞性",
    "梗阻性",
    "功能性",
    "单纯性",
    "外伤性",
    "药物性",
    "药源性",
    "中毒性",
    "老年性",
    "新生儿",
    "小儿",
    "儿童",
    "老年人",
    "老年",
    "妊娠期",
    "妊娠",
    "产后",
    "癌",
    "肉瘤",
)
# 左右不算限定词：「右侧面神经麻痹」就是「面神经麻痹」，只是多说了部位。

# 意思相对的词，成对出现。一个名称里有这一边的词、另一个名称里有另一边的词，就不是同一个东西。
# 嵌入模型几乎分不清「心室颤动」和「心房颤动」、「心跳过慢」和「心跳过速」，相近度都在 0.9 以上，
# 验证时发现的最危险的几处配错都是这一类。
CONTRASTS = (
    (("心室", "室性", "室间隔", "室上"), ("心房", "房性", "房间隔")),
    (
        ("过速", "过快", "增快", "增多", "增高", "升高", "偏高", "过高", "亢进", "高"),
        (
            "过缓",
            "过慢",
            "减慢",
            "减少",
            "减低",
            "降低",
            "下降",
            "偏低",
            "过低",
            "低下",
            "减退",
            "低",
        ),
    ),
    (("甲状腺",), ("甲状旁腺",)),
    (("二尖瓣",), ("三尖瓣",)),
    (("主动脉",), ("肺动脉",)),
    (("胃",), ("肠",)),
)


def spelling_variant(first: str, second: str) -> bool:
    """两个名称是不是同一个病的不同写法：只差一个固定的字，或者末尾多一个「病」「症」。"""
    if len(first) == len(second):
        diff = [(a, b) for a, b in zip(first, second, strict=True) if a != b]
        return len(diff) == 1 and frozenset(diff[0]) in VARIANT_CHARS
    short, long = sorted((first, second), key=len)
    return len(long) - len(short) == 1 and long[:-1] == short and long[-1] in TAIL_CHARS


def qualifiers(name: str) -> set[str]:
    """一个名称里出现的全部限定词。"""
    return {word for word in QUALIFIERS if word in name}


def contrasting(first: str, second: str) -> bool:
    """两个名称里有没有意思相对的词：一个说心室、一个说心房，一个说增多、一个说减少。

    两个名称里两边都有的（「房室传导阻滞」「胃肠道癌」）不算相对。
    """
    for left, right in CONTRASTS:
        pairs = [(first, second), (second, first)]
        for one, other in pairs:
            one_side = any(word in one for word in left) and not any(word in one for word in right)
            other_side = any(word in other for word in right) and not any(
                word in other for word in left
            )
            if one_side and other_side:
                return True
    return False


NOT_FOUND_NOTE = (
    "图谱里没有找到。图谱只收录常见疾病，查不到不代表不存在；可以换成规范名称再查一次。"
)
FUZZY_NOTE = "这是按字面相近找到的，名称并不完全相同，请核对。"
SEMANTIC_NOTE = "这是按语义相近找到的，名称并不相同，请自行判断是不是同一个东西。"
PARTIAL_NOTE = "清单只列了网页上的前几项，没有列出的不代表没有。"

# 疾病详情里各个列表最多列几项；没写的列表原样返回（数据本身有上限）
CAPS = {"recommand_drug": 10, "acompany_with": 8, "need_check": 8, "cure_way": 6}
LIST_FIELDS = (
    ("belongs_to", "department"),
    ("has_symptom", "symptoms"),
    ("common_drug", "common_drugs"),
    ("recommand_drug", "recommand_drugs"),
    ("acompany_with", "complications"),
    ("need_check", "checks"),
    ("cure_way", "cure_way"),
)
SHORT_FIELDS = (
    "cure_lasttime",
    "cured_prob",
    "yibao_status",
    "easy_get",
    "get_way",
    "get_prob",
    "cost_money",
)
# 简略模式和详细模式下，各段文字最多保留多少字
TEXT_LIMITS = {"brief": {"desc": 200}, "full": {"desc": 500, "cause": 500, "prevent": 500}}
PART_WEIGHT = 0.5  # 从复合症状里拆出的间接症状，算半个


@dataclass(frozen=True)
class Match:
    """一个说法对上了一个节点。"""

    entity: str  # 实体ID
    name: str  # 展示名
    kind: str  # 怎么对上的，见 MATCH_LABELS
    score: float | None = None  # 模糊、语义相近时才有
    matched_form: str | None = None  # 语义检索实际命中的名称、别名或口语表述


def clip(text: str, limit: int) -> str:
    """把一段文字压成一行并截到 limit 字以内，尽量停在句号处。"""
    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    head = flat[:limit]
    cut = max(head.rfind("。"), head.rfind("；"))
    return (head[: cut + 1] if cut >= limit // 2 else head) + "…"


def levenshtein(first: str, second: str) -> int:
    """编辑距离：替换、插入、删除各算一步。"""
    if len(first) < len(second):
        first, second = second, first
    previous = list(range(len(second) + 1))
    for i, char_first in enumerate(first, 1):
        current = [i]
        for j, char_second in enumerate(second, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_first != char_second),
                )
            )
        previous = current
    return previous[-1]


class KnowledgeGraph:
    def __init__(
        self,
        nodes: list[dict],
        edges: list[dict],
        lexicon: dict[str, list[dict]],
        synonym_groups: Sequence[Sequence[str]] = (),
    ) -> None:
        self.nodes = {node["id"]: node for node in nodes}
        self.lexicon = lexicon
        self.synonym_groups = [tuple(group) for group in synonym_groups]

        self.out: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self.diseases_of: dict[str, set[str]] = defaultdict(set)  # 症状 -> 直接列出它的疾病
        self.diseases_of_part: dict[str, set[str]] = defaultdict(
            set
        )  # 症状 -> 经复合症状间接关联的疾病
        for edge in edges:
            self.out[edge["head"]][edge["relation"]].append(edge["tail"])
            if edge["relation"] == "has_symptom":
                self.diseases_of[edge["tail"]].add(edge["head"])
            elif edge["relation"] == "has_symptom_part":
                self.diseases_of_part[edge["tail"]].add(edge["head"])
        self.symptom_count = {
            disease: len(relations["has_symptom"]) for disease, relations in self.out.items()
        }
        # 越少见的症状权重越高：log(有症状的疾病数 / 有这个症状的疾病数)
        n_diseases = sum(1 for relations in self.out.values() if relations["has_symptom"])
        self.idf = {s: math.log(n_diseases / len(ds)) for s, ds in self.diseases_of.items()}

        # 名称匹配用的索引，每类实体一套。词典里的每种写法（规范名、别名、口语说法）都记下它对应的实体；
        # 截断的名称不在词典里
        self._forms: dict[str, set[str]] = defaultdict(set)
        self._entries: dict[tuple[str, str], list[dict]] = defaultdict(
            list
        )  # (类型, 写法) -> 词典条目
        for form, entries in lexicon.items():
            for entry in entries:
                entity_type = entry["id"].split(":", 1)[0]
                self._forms[entity_type].add(form)
                self._entries[(entity_type, form)].append(entry)
        # 在一句话里切出图谱写法用的匹配器，按类型的组合缓存。同一次查找里各类实体的写法放在一起、
        # 按最长的切，否则「热咳」这个疾病名会把「发热咳嗽」从中间切开
        self._segmenters: dict[tuple[str, ...], EntityMatcher | _EmptyMatcher] = {}
        self._bigrams: dict[str, dict[str, set[str]]] = {}
        for entity_type, forms in self._forms.items():
            index: dict[str, set[str]] = defaultdict(set)
            for form in forms:
                for i in range(len(form) - 1):
                    index[form[i : i + 2]].add(form)
            self._bigrams[entity_type] = index

        self._embedder = None
        self._vectors: np.ndarray | None = None
        self._vector_ids: list[str] = []
        self._vector_forms: list[str] = []
        self._vector_kinds: list[str] = []
        self._rows: dict[str, np.ndarray] = {}
        self._threshold = 0.0

    @classmethod
    def load(cls, directory: Path = KG_DIR, *, semantic: bool = True) -> KnowledgeGraph:
        """从清洗产物装载。semantic 为 True 且已经算好向量时，顺带装上语义层。"""
        from mediagent_gnn.kg_clean import load_curation  # 延迟导入：kg_clean 不依赖本模块

        graph = cls(
            read_jsonl(directory / "nodes.jsonl"),
            read_jsonl(directory / "edges.jsonl"),
            {entry["form"]: entry["entities"] for entry in read_jsonl(directory / "lexicon.jsonl")},
            # 清单里的同义组写的是症状名，这里换成实体ID
            [
                tuple(f"Symptom:{name}" for name in group)
                for group in load_curation().synonym_groups
            ],
        )
        if semantic and (directory / SEMANTIC_VECTORS_FILE).exists():
            from mediagent_gnn.kg_embed import load_vectors

            graph.attach_semantic(*load_vectors(directory / SEMANTIC_VECTORS_FILE))
        return graph

    def name_of(self, entity: str) -> str:
        return self.nodes[entity]["name"]

    @property
    def has_semantic(self) -> bool:
        """语义层装上了没有：要有嵌入模型的文件和算好的向量。"""
        return self._embedder is not None

    def entry(self, match: Match) -> dict:
        """一个匹配结果给 Agent 看的样子：名称、类型、怎么对上的，模糊和语义相近的带相似度。"""
        entity_type = match.entity.split(":", 1)[0]
        item = {
            "name": match.name,
            "type": TYPE_LABELS[entity_type],
            "matched_by": MATCH_LABELS[match.kind],
        }
        if match.score is not None:
            item["similarity"] = match.score
        if match.matched_form is not None and match.matched_form != match.name:
            item["matched_form"] = match.matched_form
        if entity_type == "Symptom":
            item["n_diseases"] = len(self.diseases_of.get(match.entity, ()))
        return item

    # ---- 名称怎么对到节点 ----

    def find(
        self,
        query: str,
        types: Sequence[str] | None = None,
        *,
        limit: int = 5,
        semantic: bool = True,
    ) -> list[Match]:
        """一个说法对应的节点，前一层有结果就不再往下。

        依次是：规范名、别名或口语说法（查词典）；写法差异（综合征 / 综合症、末尾多一个病字）；
        包含（说法里带着图谱名称）；语义相近。写法差异排在包含前面，是因为它和某个名称只差一个
        固定的字，比"包含另一个更短的名称"更说明它想找的就是那个名称。

        types 限定实体的类型（Disease、Symptom、Drug 等），不限定就各类都查。
        """
        key = normalize_name(str(query or ""))
        allowed = tuple(types) if types else tuple(TYPE_LABELS)
        if not key or limit <= 0:
            return []
        matches = self._by_lexicon(key, allowed)
        if not matches:
            matches = self._by_fuzzy(key, allowed)
        if not matches:
            matches = self._by_containment(key, allowed)
            if matches and semantic and self._embedder is not None:
                # 「躯体疾病伴发精神障碍」含着「精神障碍」，但还有一个只多一个「的」字的名称，
                # 语义上几乎相同，补在后面
                near = self._by_semantics(key, allowed, floor=NEAR_IDENTICAL, limit=2)
                matches += [
                    match for match in near if match.entity not in {m.entity for m in matches}
                ]
        if not matches and semantic and self._embedder is not None:
            matches = self._by_semantics(key, allowed)
        return matches[:limit]

    def _by_lexicon(self, key: str, allowed: tuple[str, ...]) -> list[Match]:
        order = {kind: i for i, kind in enumerate(("name", "alias", "colloquial"))}
        found = [
            (order.get(entry["kind"], 9), allowed.index(entry["id"].split(":", 1)[0]), entry)
            for entry in self.lexicon.get(key, ())
            if entry["id"].split(":", 1)[0] in allowed
        ]
        return [
            Match(entry["id"], self.name_of(entry["id"]), entry["kind"])
            for _, _, entry in sorted(found, key=lambda item: item[:2])
        ]

    def mentions(
        self, text: str, types: Sequence[str] | None = None, *, limit: int = 50
    ) -> list[Match]:
        """一段话里出现的图谱实体（规范名、别名或口语说法），按最长的写法切分。

        「患儿发热咳嗽三天」里的「发热」和「咳嗽」都能找出来；各类实体的写法放在一起切，
        所以「热咳」这个疾病名不会把「发热咳嗽」从中间切开。
        """
        key = normalize_name(str(text or ""))
        allowed = tuple(types) if types else tuple(TYPE_LABELS)
        found: dict[str, str] = {}  # 实体ID -> 怎么对上的
        for form in self._segmenter(allowed).find(key):
            for entity_type in allowed:
                for entry in self._entries.get((entity_type, form), ()):
                    kind = entry["kind"] if entry["kind"] != "name" else "contain"
                    found.setdefault(entry["id"], kind)
        order = {entity_type: i for i, entity_type in enumerate(allowed)}
        ranked = sorted(found, key=lambda e: (order[e.split(":", 1)[0]], -len(self.name_of(e)), e))
        return [Match(entity, self.name_of(entity), found[entity]) for entity in ranked[:limit]]

    def _by_containment(self, key: str, allowed: tuple[str, ...]) -> list[Match]:
        """说法里含有图谱里的一种写法。越接近说法的长短越靠前。"""
        found: dict[str, str] = {}  # 实体ID -> 怎么对上的
        # 说法里含有写法：「右股骨颈骨折」里的「股骨颈骨折」，「发热咳嗽三天」里的「发热」「咳嗽」
        for match in self.mentions(key, allowed, limit=100):
            found.setdefault(match.entity, match.kind)
        # 不做反方向的包含（图谱名称比说法多几个字）：一个不在图谱里的泛称会被硬塞给某个恰好
        # 包含它的具体疾病，「血清」对上「血清病」、「臀部」对上「婴儿臀部肉芽肿」。实测下来基本是错的。
        ranked = sorted(found, key=lambda entity: abs(len(self.name_of(entity)) - len(key)))
        return [Match(entity, self.name_of(entity), found[entity]) for entity in ranked]

    def _segmenter(self, allowed: tuple[str, ...]) -> EntityMatcher | _EmptyMatcher:
        """把这几类实体的写法放在一起的匹配器，建一次以后复用。"""
        if allowed not in self._segmenters:
            forms: set[str] = set()
            for entity_type in allowed:
                forms |= self._forms.get(entity_type, set())
            self._segmenters[allowed] = EntityMatcher(forms) if forms else _EMPTY_MATCHER
        return self._segmenters[allowed]

    def _by_fuzzy(self, key: str, allowed: tuple[str, ...]) -> list[Match]:
        """同一个病的不同写法：只差「症 / 征」「黏 / 粘」「疱 / 泡」一个字，或者末尾多一个「病」「症」。

        医学名称里差一个字往往就是不同的病，所以别的字面相近一律不算，交给后面的层。
        """
        if len(key) < 2:
            return []
        wanted = qualifiers(key)
        matches = []
        for entity_type in allowed:
            index = self._bigrams.get(entity_type)
            if not index:
                continue
            candidates: set[str] = set()
            for i in range(len(key) - 1):
                candidates |= index.get(key[i : i + 2], set())
            for form in sorted(candidates):
                if form == key or not spelling_variant(key, form):
                    continue
                if qualifiers(form) != wanted or contrasting(key, form):
                    continue
                similarity = round(1 - 1 / max(len(key), len(form)), 3)
                for entry in self._entries[(entity_type, form)]:
                    if entry["kind"] != "colloquial":  # 对上的是名称本身，不是口语说法
                        matches.append(
                            Match(entry["id"], self.name_of(entry["id"]), "fuzzy", similarity)
                        )
        return sorted(matches, key=lambda match: (-match.score, match.entity))

    def _by_semantics(
        self,
        key: str,
        allowed: tuple[str, ...],
        *,
        floor: float | None = None,
        limit: int = SEMANTIC_LIMIT,
    ) -> list[Match]:
        """按语义相近找，但只在这样的名称里找：限定词相同，并且不含意思相对的词。

        找「慢性阑尾炎」时不会把「急性阑尾炎」配上来，找「心室颤动」时不会把「心房颤动」配上来。
        """
        if not (2 <= len(key) <= SEMANTIC_MAX_CHARS):
            return []
        wanted = qualifiers(key)
        matches = []
        floor = self._threshold if floor is None else floor
        for entity, score, matched_form, _form_kind in self.nearest(
            key, allowed, limit=20, threshold=floor
        ):
            name = self.name_of(entity)
            if (
                qualifiers(matched_form) == wanted
                and not contrasting(key, matched_form)
                and not contrasting(key, name)
            ):
                matches.append(
                    Match(entity, name, "semantic", round(score, 3), matched_form)
                )
                if len(matches) >= limit:
                    break
        return matches

    def nearest(
        self,
        text: str,
        types: Sequence[str] | None = None,
        *,
        limit: int = 3,
        threshold: float | None = None,
        exclude: str | None = None,
    ) -> list[tuple[str, float, str, str]]:
        """按表述行检索，再按概念去重，保留每个概念得分最高的表述。"""
        if self._vectors is None or self._embedder is None:
            return []
        allowed = tuple(types) if types else tuple(self._rows)
        rows = (
            np.concatenate(
                [self._rows[entity_type] for entity_type in allowed if entity_type in self._rows]
            )
            if any(entity_type in self._rows for entity_type in allowed)
            else None
        )
        if rows is None or not len(rows):
            return []
        scores = self._vectors[rows] @ self._embedder.embed([text])[0]
        best = np.argsort(-scores)
        result = []
        seen: set[str] = set()
        for index in best:
            entity = self._vector_ids[rows[index]]
            if entity in seen or entity == exclude:
                continue
            if threshold is not None and scores[index] < threshold:
                break
            seen.add(entity)
            row = rows[index]
            result.append(
                (
                    entity,
                    float(scores[index]),
                    self._vector_forms[row],
                    self._vector_kinds[row],
                )
            )
            if len(result) >= limit:
                break
        return result

    def attach_semantic(
        self,
        embedder,
        ids: list[str],
        forms: list[str],
        kinds: list[str],
        vectors: np.ndarray,
        threshold: float,
    ) -> None:
        """装上语义层。每一行是一种表述，并归属到 ids 里的医学概念。"""
        if not (len(ids) == len(forms) == len(kinds) == len(vectors)):
            raise ValueError("ids、forms、kinds 和 vectors 的行数必须一致")
        self._embedder = embedder
        self._vector_ids = ids
        self._vector_forms = forms
        self._vector_kinds = kinds
        self._vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._threshold = threshold
        rows: dict[str, list[int]] = defaultdict(list)
        for index, (entity, kind) in enumerate(zip(ids, kinds, strict=True)):
            entity_type = entity.split(":", 1)[0]
            # 药品全名、商品名高度相似，若都参加向量最大值竞争会挤掉正确通用名。
            # 它们仍在 lexicon 中做精确匹配；只有症状按任务需要扩展语义表述。
            if kind == "name" or entity_type in SEMANTIC_EXPANDED_TYPES:
                rows[entity_type].append(index)
        self._rows = {entity_type: np.array(indices) for entity_type, indices in rows.items()}

    def synonyms(self, entity: str) -> list[str]:
        """和这个节点意思相同的其它节点（清单里归在同义组里的）。"""
        for group in self.synonym_groups:
            if entity in group:
                return [member for member in group if member != entity]
        return []

    # ---- 疾病详情 ----

    def disease(self, name: str, *, detail: str = "brief") -> dict:
        """一种疾病在图谱里的信息。对不上时如实说明，并提示可以换个说法。

        字面相近（写错了字）的对上了就照常返回，并注明；按语义相近找到的名称不同，是不是
        同一个东西要由调用方判断，所以只给候选，不替它选。
        """
        if detail not in TEXT_LIMITS:
            detail = "brief"
        matches = self.find(name, types=("Disease",), limit=3)
        if not matches:
            return {"error": f"图谱里没有找到名为「{name}」的疾病", "note": NOT_FOUND_NOTE}
        best = matches[0]
        if best.kind == "semantic":
            return {
                "error": f"图谱里没有找到名为「{name}」的疾病",
                "candidates": [self.entry(match) for match in matches],
                "note": SEMANTIC_NOTE + "如果其中有你要找的疾病，请用它的名称再查一次。",
            }
        record = self.disease_record(best.entity, detail=detail)
        record["matched_by"] = MATCH_LABELS[best.kind]
        if self._lists_look_cut(best.entity):
            record["note"] = "；".join(filter(None, [record.get("note"), PARTIAL_NOTE]))
        if best.score is not None:
            record["similarity"] = best.score
        if best.kind == "fuzzy":
            record["note"] = FUZZY_NOTE
        others = [match.name for match in matches[1:] if match.kind != "semantic"]
        if others:
            record["other_matches"] = others
        return record

    def _lists_look_cut(self, entity: str) -> bool:
        """某个清单的项数到了网页截断的位置：这时「没有列出」多半只是没列上。"""
        relations = self.out.get(entity, {})
        return any(
            len(relations.get(relation, ())) >= size for relation, size in PARTIAL_AT.items()
        )

    def disease_record(self, entity: str, *, detail: str = "brief") -> dict:
        """节点的属性和各类关联，列表有上限，长文字截短。没有的字段不写。"""
        node = self.nodes[entity]
        attrs = node.get("attrs", {})
        relations = self.out.get(entity, {})
        record: dict = {"disease": node["name"]}
        for relation, field in LIST_FIELDS:
            items = [self.name_of(tail) for tail in relations.get(relation, ())][
                : CAPS.get(relation, 100)
            ]
            if items:
                record[field] = items
        for field in SHORT_FIELDS:
            if attrs.get(field):
                record[field] = attrs[field]
        if attrs.get("category"):
            record["category"] = attrs["category"][-1]
        for field, limit in TEXT_LIMITS[detail].items():
            if attrs.get(field):
                record[field] = clip(attrs[field], limit)
        return record

    # ---- 按症状筛查 ----

    def resolve(
        self, symptoms: Sequence[str]
    ) -> tuple[list[dict], list[str], list[list[tuple[str, str]]]]:
        """把一组说法对到症状。返回 (给 Agent 看的对照, 没对上的说法, 每个说法对上的 (症状ID, 展示名))。"""
        resolved: list[dict] = []
        unmatched: list[str] = []
        groups: list[list[tuple[str, str]]] = []
        for text in symptoms:
            found = self.find(text, types=("Symptom",), limit=3)
            if not found:
                unmatched.append(str(text))
                continue
            item = {"query": str(text), "matched": [match.name for match in found]}
            if found[0].kind != "name":
                item["matched_by"] = MATCH_LABELS[found[0].kind]
            resolved.append(item)
            groups.append([(match.entity, match.name) for match in found])
        return resolved, unmatched, groups

    def weigh(
        self, groups: Sequence[Sequence[tuple[str, str]]]
    ) -> tuple[dict[str, float], dict[str, list[str]]]:
        """按现行打分给疾病打分，分数大于 0 的疾病才有。返回每个疾病的 (分数, 命中的症状名)。

        分数是命中症状的权重之和，越少见的症状权重越高，间接关联的症状算半个。
        """
        scores: dict[str, float] = defaultdict(float)
        hits: dict[str, list[str]] = defaultdict(list)
        for group in groups:
            touched: set[str] = set()
            for symptom, _ in group:
                touched |= self.diseases_of.get(symptom, set())
                touched |= self.diseases_of_part.get(symptom, set())
            for disease in touched:
                # 一个说法对上几个同义症状时（「没劲」对上乏力、无力、疲乏），按其中权重最高的算一次
                best = max(self._weight(group, disease))
                if best[0] > 0:
                    scores[disease] += best[0]
                    hits[disease].append(best[1])
        return scores, hits

    def retrieve_candidates(self, symptoms: Sequence[str], *, limit: int = 20) -> dict:
        """返回供 Agent、GNN 和评测共用的结构化疾病候选与可追溯证据。

        排序与 screen 完全相同；这个内部接口不受 LLM 工具展示上限约束。
        """
        resolved, unmatched, groups = self.resolve(symptoms)
        scores, _ = self.weigh(groups)
        ranked = sorted(scores, key=lambda d: (-scores[d], self.symptom_count.get(d, 0), d))

        structured_symptoms = []
        for item, group in zip(resolved, groups, strict=True):
            matched_by = item.get("matched_by", MATCH_LABELS["name"])
            structured_symptoms.append(
                {
                    "query": item["query"],
                    "matches": [
                        {
                            "symptom_id": symptom,
                            "symptom": name,
                            "matched_by": matched_by,
                        }
                        for symptom, name in group
                    ],
                }
            )

        candidates = []
        for rank, disease in enumerate(ranked[: max(limit, 0)], start=1):
            evidence = []
            for group in groups:
                weighted = []
                for symptom, name in group:
                    if disease in self.diseases_of.get(symptom, ()):
                        factor, relation = 1.0, "has_symptom"
                    elif disease in self.diseases_of_part.get(symptom, ()):
                        factor, relation = PART_WEIGHT, "has_symptom_part"
                    else:
                        factor, relation = 0.0, ""
                    weighted.append(
                        (self.idf.get(symptom, 0.0) * factor, symptom, name, relation)
                    )
                best = max(weighted)
                if best[0] > 0:
                    _, symptom, name, relation = best
                    evidence.append(
                        {
                            "symptom_id": symptom,
                            "symptom": name,
                            "relation": relation,
                            "evidence_id": f"{disease}|{relation}|{symptom}",
                        }
                    )
            candidates.append(
                {
                    "disease_id": disease,
                    "disease": self.name_of(disease),
                    "kg_score": round(scores[disease], 2),
                    "rank": rank,
                    "n_symptoms": self.symptom_count.get(disease, 0),
                    "evidence": evidence,
                }
            )

        return {
            "status": "found" if scores else "insufficient",
            "symptoms": structured_symptoms,
            "unmatched": unmatched,
            "candidates": candidates,
            "n_candidates": len(scores),
        }

    def screen(self, symptoms: Sequence[str], *, limit: int = 5) -> dict:
        """根据一组说法筛查可能的疾病：先把说法对到症状，再按命中的症状给疾病打分。

        分数是命中症状的权重之和，越少见的症状权重越高，间接关联的症状算半个；
        并列时症状少的疾病排前面（它的症状被覆盖得更全）。
        """
        detailed = self.retrieve_candidates(symptoms, limit=limit)
        result: dict = {
            "symptoms": [
                {
                    "query": item["query"],
                    "matched": [match["symptom"] for match in item["matches"]],
                    **(
                        {"matched_by": item["matches"][0]["matched_by"]}
                        if item["matches"][0]["matched_by"] != MATCH_LABELS["name"]
                        else {}
                    ),
                }
                for item in detailed["symptoms"]
            ]
        }
        if detailed["unmatched"]:
            result["unmatched"] = detailed["unmatched"]
        result["candidates"] = [
            {
                "disease": candidate["disease"],
                "matched": [evidence["symptom"] for evidence in candidate["evidence"]],
                "score": candidate["kg_score"],
                "n_symptoms": candidate["n_symptoms"],
            }
            for candidate in detailed["candidates"]
        ]
        result["n_candidates"] = detailed["n_candidates"]
        if detailed["status"] == "insufficient":
            result["note"] = "这些说法都没有对上图谱里的症状，无法筛查。" + NOT_FOUND_NOTE
        return result

    def _weight(self, group: list[tuple[str, str]], disease: str) -> tuple[float, str]:
        """这个疾病从一个说法的各个症状上能拿到的 (权重, 症状名)。"""
        return [
            (
                self.idf.get(symptom, 0.0)
                * (
                    1
                    if disease in self.diseases_of.get(symptom, ())
                    else PART_WEIGHT
                    if disease in self.diseases_of_part.get(symptom, ())
                    else 0
                ),
                name,
            )
            for symptom, name in group
        ]


class _EmptyMatcher:
    """某一类实体没有可匹配的名称时用它，省得到处判空。"""

    def find(self, text: str) -> set[str]:
        return set()


_EMPTY_MATCHER = _EmptyMatcher()
