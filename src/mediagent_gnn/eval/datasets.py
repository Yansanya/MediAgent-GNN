"""评测集的读写与构建。"""

from __future__ import annotations

import collections
import hashlib
import json
import random
import re
from pathlib import Path

from mediagent_gnn import kg as kgio
from mediagent_gnn import medqa as mq
from mediagent_gnn.config import PROJECT_ROOT
from mediagent_gnn.task import Task

EVAL_DIR = PROJECT_ROOT / "data" / "processed" / "eval"

# 选择题的来源：MedQA 大陆 4 选项版的测试集
MCQ_QUESTIONS = Path("medqa/data_clean/questions/Mainland/4_options/test.jsonl")
# 陈述核对从训练集和验证集里抽，测试集留给选择题，两边不重叠
FACT_CHECK_SPLITS = ("train", "dev")

# 选择题的"图谱可覆盖"子集：(标记名, 中文说明)
SUBSET_LABELS = {
    "all_options_disease": "四个选项都是图谱疾病",
    "answer_disease": "答案是图谱疾病",
    "answer_drug": "答案是图谱药品（去剂型后）",
}

_CLINICAL = re.compile(r"第.+[部分篇]")


def write_tasks(path: Path, tasks: list[Task]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(task.to_dict(), ensure_ascii=False, sort_keys=True) for task in tasks]
    text = "\n".join(lines)
    path.write_text(text + "\n" if text else "", "utf-8")


def load_tasks(path: Path) -> list[Task]:
    with path.open(encoding="utf-8") as handle:
        return [Task.from_dict(json.loads(line)) for line in handle if line.strip()]


def sample_tasks(tasks: list[Task], limit: int | None, seed: int) -> list[Task]:
    """固定种子抽样（用于冒烟测试）；不给 limit 或 limit 不小于题数时原样返回。"""
    if limit is None or limit >= len(tasks):
        return list(tasks)
    picked = random.Random(seed).sample(tasks, limit)
    return sorted(picked, key=lambda task: task.id)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EntityLinker:
    """名称与图谱实体的对应（规范化后精确匹配），以及在文本里查找图谱实体名。"""

    def __init__(self, names: dict[str, list[str]]):
        drug_names = names["Drug"]
        self._keys = {
            "disease": {kgio.normalize_name(n) for n in names["Disease"]},
            "drug": {kgio.normalize_name(n) for n in drug_names}
            | {kgio.normalize_name(kgio.drug_base_name(n)) for n in drug_names},
        }
        self._matchers = [
            kgio.EntityMatcher(set(names["Disease"])),
            kgio.EntityMatcher(set(names["Symptom"]) - kgio.KNOWN_NOISE_SYMPTOMS),
            kgio.EntityMatcher({kgio.drug_base_name(n) for n in drug_names} | set(drug_names)),
        ]

    def is_disease(self, text: str) -> bool:
        return kgio.normalize_name(text) in self._keys["disease"]

    def links(self, text: str) -> set[str]:
        """名称对应的实体类型，是 disease、drug 中的一个或两个；对不上时为空集。"""
        key = kgio.normalize_name(text)
        return {kind for kind, keys in self._keys.items() if key in keys}

    def mentions(self, text: str) -> bool:
        """文本里是否出现图谱里的疾病、症状或药品名。"""
        return any(matcher.find(text) for matcher in self._matchers)


def build_medqa_mcq(raw_dir: Path, linker: EntityLinker) -> list[Task]:
    """大陆 4 选项版测试集，每题带上题型、是否病例题、属于哪些图谱可覆盖子集。"""
    questions = mq.read_questions(raw_dir / MCQ_QUESTIONS)
    texts = collections.Counter(mq.question_text(q) for q in questions)
    tasks = []
    for index, q in enumerate(questions):
        subsets = []
        if all(linker.is_disease(text) for text in q.option_texts()):
            subsets.append("all_options_disease")
        if "disease" in (answer_links := linker.links(q.answer_text)):
            subsets.append("answer_disease")
        if "drug" in answer_links:
            subsets.append("answer_drug")
        tasks.append(
            Task(
                id=f"medqa_mcq/test/{index:04d}",
                dataset="medqa_mcq",
                task_type="mcq",
                input={"question": q.question, "options": dict(q.options)},
                gold={"answer_key": q.answer_key, "answer_text": q.answer_text},
                meta={
                    "meta_info": q.meta_info,
                    "question_type": mq.question_type(q.question),
                    "case_question": mq.is_case_question(q.question),
                    "duplicate_in_split": texts[mq.question_text(q)] > 1,
                    "subsets": subsets,
                },
            )
        )
    return tasks


def build_fact_check(
    raw_dir: Path, linker: EntityLinker, n_per_class: int = 500, seed: int = 0
) -> list[Task]:
    """从"下列说法正确/错误的是"类题目里抽带标准答案的陈述，正误各 n_per_class 条。

    只用命题人明确认定了对错的选项：
    - 错误陈述：选错误的题目里被选中的那个选项；
    - 正确陈述：选正确的题目里被选中的选项，以及选错误的题目里其余的选项。
    "选正确的"题目里没被选中的选项不用：它们不一定错，可能只是"不是最佳答案"。
    题干去掉提问部分后作为陈述的话题。
    """
    questions_dir = raw_dir / "medqa/data_clean/questions"
    true_items: dict[tuple, tuple] = {}
    false_items: dict[tuple, tuple] = {}
    for split in FACT_CHECK_SPLITS:
        path = questions_dir / f"Mainland/4_options/{split}.jsonl"
        for index, q in enumerate(mq.read_questions(path)):
            if (judgement := mq.split_judgement(q.question)) is None:
                continue
            for letter, text in q.options:
                if not mq.statement_like(text):
                    continue
                keyed = letter == q.answer_key
                if judgement.polarity == "neg":  # 选错误的题目
                    items = false_items if keyed else true_items
                    source = f"neg_{'keyed' if keyed else 'other'}"
                elif keyed:  # 选正确的题目，只用被选中的选项
                    items, source = true_items, "pos_keyed"
                else:
                    continue
                items.setdefault(
                    (judgement.topic, text),
                    (split, index, letter, text, judgement.topic, q.meta_info, source),
                )
    # 同一条陈述在一道题里是正确选项、在另一道题里是被选中的错误选项时，标签矛盾，剔除
    for key in set(true_items) & set(false_items):
        del true_items[key], false_items[key]
    if len(true_items) < n_per_class or len(false_items) < n_per_class:
        raise ValueError(
            f"带标准答案的陈述不够：正确 {len(true_items)} 条，错误 {len(false_items)} 条，"
            f"各需要 {n_per_class} 条"
        )
    rng = random.Random(seed)
    picked = [(item, "正确") for item in rng.sample(sorted(true_items.values()), n_per_class)]
    picked += [(item, "错误") for item in rng.sample(sorted(false_items.values()), n_per_class)]
    rng.shuffle(picked)
    return [_fact_task(item, verdict, linker) for item, verdict in picked]


def _fact_task(item: tuple, verdict: str, linker: EntityLinker) -> Task:
    split, index, letter, text, topic, meta_info, source = item
    return Task(
        id=f"fact_check/{split}/{index:05d}/{letter}",
        dataset="fact_check",
        task_type="fact_check",
        input={"topic": topic, "statement": text},
        gold={"verdict": verdict},
        meta={
            "clinical": bool(_CLINICAL.search(meta_info)),
            "kg_related": linker.mentions(f"{topic}\n{text}"),
            "source": source,
        },
    )


def build_all(
    raw_dir: Path, out_dir: Path = EVAL_DIR, *, n_statements: int = 500, seed: int = 0
) -> dict:
    """构建全部评测集，返回写出的清单（各数据集的题数与 sha256）。"""
    linker = EntityLinker(kgio.names_by_type(kgio.load_entities(raw_dir / "openkg_diseasekg")))
    tasks = {
        "medqa_mcq": build_medqa_mcq(raw_dir, linker),
        "fact_check": build_fact_check(raw_dir, linker, n_statements, seed),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "n_statements_per_class": n_statements, "datasets": {}}
    for name, task_list in tasks.items():
        path = out_dir / f"{name}.jsonl"
        write_tasks(path, task_list)
        manifest["datasets"][name] = {
            "file": path.name,
            "n_tasks": len(task_list),
            "sha256": file_sha256(path),
        }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    return manifest
