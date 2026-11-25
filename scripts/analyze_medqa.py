#!/usr/bin/env python3
"""分析 MedQA 官方数据（data_clean）：规模、划分、重复、题型，以及与图谱的对应情况。

用法:
    uv run python -I scripts/analyze_medqa.py [--raw-dir data/raw] [--out-dir reports/data_analysis]

输出（写入 --out-dir）:
    medqa_stats.json        全部统计数字
    medqa_summary.md        汇总表
    figures/medqa_*.png     图
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pyarrow.parquet as pq

from mediagent_gnn import kg as kgio
from mediagent_gnn import medqa as mq
from mediagent_gnn.plotting import save_figure, use_chinese_font
from mediagent_gnn.report import describe, md_table, pct

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VERSION_NAMES = {
    "Mainland": "大陆（5 选项）",
    "Mainland-4options": "大陆（4 选项）",
    "US": "美国（5 选项）",
    "US-4options": "美国（4 选项）",
    "Taiwan": "台湾（繁体）",
    "Taiwan-zh": "台湾（简体转写）",
}
SPLIT_NAMES = {"train": "训练集", "dev": "验证集", "test": "测试集"}
BIGBIO_SPLIT_FILES = {"train": "train", "dev": "validation", "test": "test"}

# bigbio/med_qa 镜像里与官方 4 选项版对应的两个配置（只下载了它们的 parquet）
BIGBIO_CONFIG = {"Mainland-4options": "zh_4options", "US-4options": "en_4options"}

# 简体中文的版本才能与中文图谱做实体匹配；大陆版是与图谱配套的主力版本
PRIMARY_VERSION = "Mainland-4options"
CHINESE_VERSIONS = (PRIMARY_VERSION, "Taiwan-zh")

# 题型判断：取题干末句里紧挨括号之前的一小段，按优先级匹配关键词
QUESTION_TYPES = (
    ("诊断", re.compile(r"诊断|最可能(的)?(是|为|的疾病)|考虑")),
    ("治疗", re.compile(r"治疗|处理|措施|药|手术|疗法")),
    ("检查", re.compile(r"检查|确诊|影像|穿刺|活检|化验|监测|筛查|试验")),
)
TYPE_NAMES = ("诊断", "治疗", "检查", "其他")

# 病例题：题干以患者的性别描述开头，或开头 40 个字里出现年龄
CASE_START = re.compile(r"^(患者)?[，,、]?(男|女)")
CASE_AGE = re.compile(r"\d+\s*岁")

# 图谱药品名里常见的剂型后缀；去掉后才能和题目里的通用药名对上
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

# 汇总和图里要展示的对应指标：(统计量的键, 中文名)
COVERAGE_LABELS = (
    ("question_mentions_symptom", "题干里出现图谱的症状名（字符串匹配）"),
    ("answer_linked", "正确答案能对应到图谱实体"),
    ("answer_disease", "正确答案是图谱中的疾病"),
    ("answer_drug", "正确答案是图谱中的药品（去剂型后）"),
    ("all_options_disease", "所有选项都是图谱中的疾病"),
    ("diagnosis_answer_disease", "诊断题，且答案是图谱中的疾病"),
    (
        "diagnosis_answer_disease_with_symptom_evidence",
        "上一项中，题干症状与该疾病的图谱症状有交集",
    ),
)

# kg_coverage 里统计的各项指标
COVERAGE_KEYS = (
    "n",
    "answer_disease",
    "answer_symptom",
    "answer_drug",
    "answer_linked",
    "all_options_disease",
    "all_options_linked",
    "no_option_linked",
    "question_mentions_symptom",
    "question_mentions_disease",
    "diagnosis_answer_disease",
    "diagnosis_answer_disease_with_symptom_evidence",
)


def item_key(q: mq.Question) -> tuple:
    """题干、各选项内容、正确答案都相同，才算同一道题。"""
    return (q.question.strip(), tuple(sorted(str(t) for t in q.option_texts())), q.answer_text)


def text_key(q: mq.Question) -> str:
    return q.question.strip()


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


def is_case_question(text: str) -> bool:
    return bool(CASE_START.match(text) or CASE_AGE.search(text[:40]))


def drug_base_name(name: str) -> str:
    """去掉药品名末尾的剂型，如"硝苯地平缓释片" -> "硝苯地平"。"""
    for form in sorted(DOSAGE_FORMS, key=len, reverse=True):
        if name.endswith(form) and len(name) > len(form):
            return name[: -len(form)]
    return name


def percent(part: int, whole: int) -> str:
    return pct(part, whole) if whole else "—"


# ---------------------------------------------------------------- 各版本的统计


def split_stats(questions: list[mq.Question], simplified: bool = True) -> dict:
    """simplified 为 False 时不统计病例题（判定规则只适用于简体中文）。"""
    return {
        "n": len(questions),
        "options_per_question": dict(
            sorted(collections.Counter(q.n_options for q in questions).items())
        ),
        "answer_keys": dict(sorted(collections.Counter(q.answer_key for q in questions).items())),
        "question_chars": describe([len(q.question) for q in questions]),
        "option_chars": describe([len(t) for q in questions for t in q.option_texts()]),
        "case_questions": (
            sum(is_case_question(q.question) for q in questions) if simplified else None
        ),
    }


def integrity(questions: list[mq.Question]) -> dict:
    texts = collections.Counter(text_key(q) for q in questions)
    items = collections.Counter(item_key(q) for q in questions)
    return {
        "answer_text_mismatch": sum(
            1 for q in questions if dict(q.options).get(q.answer_key) != q.answer_text
        ),
        "duplicate_question_rows": sum(n - 1 for n in texts.values() if n > 1),
        "duplicate_item_rows": sum(n - 1 for n in items.values() if n > 1),
    }


def overlap(splits: dict[str, list[mq.Question]]) -> dict:
    """各划分之间题干相同、或整道题都相同的题目数量。"""
    texts = {s: collections.Counter(text_key(q) for q in qs) for s, qs in splits.items()}
    items = {s: collections.Counter(item_key(q) for q in qs) for s, qs in splits.items()}
    return {
        f"{a}&{b}": {
            "shared_question_rows": sum((texts[a] & texts[b]).values()),
            "shared_item_rows": sum((items[a] & items[b]).values()),
        }
        for a, b in itertools.combinations(mq.SPLITS, 2)
    }


def qbank_check(version: str, splits: dict, questions_dir: Path) -> dict:
    """划分文件与题库全量文件的对应关系。"""
    bank = mq.read_questions(questions_dir / mq.QBANK_FILES[version], strict=False)
    bank_by_text = collections.defaultdict(list)
    for q in bank:
        bank_by_text[text_key(q)].append(q)
    questions = [q for s in mq.SPLITS for q in splits[s]]
    split_texts = collections.Counter(text_key(q) for q in questions)
    identical = fewer = 0
    for q in questions:
        options = set(map(str, q.option_texts()))
        matches = [c for c in bank_by_text.get(text_key(q), ()) if c.answer_text == q.answer_text]
        if any(options == set(map(str, c.option_texts())) for c in matches):
            identical += 1
        elif any(options < set(map(str, c.option_texts())) for c in matches):
            fewer += 1
    bank_texts = collections.Counter(text_key(q) for q in bank)
    return {
        "bank_n": len(bank),
        "bank_malformed_rows": sum(
            1 for q in bank if not all(isinstance(t, str) for t in q.option_texts())
        ),
        "bank_options_per_question": dict(
            sorted(collections.Counter(q.n_options for q in bank).items())
        ),
        "bank_duplicate_question_rows": sum(n - 1 for n in bank_texts.values() if n > 1),
        "split_n": len(questions),
        "split_question_rows_found_in_bank": sum(
            n for t, n in split_texts.items() if t in bank_texts
        ),
        "split_items_identical_to_bank": identical,
        "split_items_with_fewer_options_than_bank": fewer,
        "bank_rows_not_in_any_split": sum(n for t, n in bank_texts.items() if t not in split_texts),
    }


def mirror_key(row: dict) -> tuple:
    """bigbio 镜像里一道题的比对键：题干、带字母的选项、正确答案的内容。"""
    options = [(o["key"], o["value"]) for o in row["options"]]
    return (row["question"].strip(), tuple(sorted(options)), dict(options)[row["answer_idx"]])


def bigbio_check(raw_dir: Path, config: str, splits: dict) -> dict:
    """官方 4 选项版与 bigbio/med_qa 镜像逐条比对。"""
    out = {}
    for split, name in BIGBIO_SPLIT_FILES.items():
        path = (
            raw_dir / "medqa_bigbio" / f"med_qa_{config}_source" / f"{name}-00000-of-00001.parquet"
        )
        rows = pq.read_table(path).to_pylist()
        official = collections.Counter(
            (text_key(q), tuple(sorted(q.options)), q.answer_text) for q in splits[split]
        )
        mirror = collections.Counter(mirror_key(row) for row in rows)
        out[split] = {
            "official": len(splits[split]),
            "mirror": len(rows),
            "identical": official == mirror,
            "only_official": sum((official - mirror).values()),
            "only_mirror": sum((mirror - official).values()),
        }
    return out


def types_stats(questions: list[mq.Question]) -> dict:
    counts, cases = collections.Counter(), collections.Counter()
    lengths = collections.defaultdict(list)
    for q in questions:
        qtype = question_type(q.question)
        counts[qtype] += 1
        cases[qtype] += is_case_question(q.question)
        lengths[qtype].append(len(q.question))
    return {
        t: {"n": counts[t], "case_questions": cases[t], "question_chars": describe(lengths[t])}
        for t in TYPE_NAMES
    }


def meta_info_top(questions: list[mq.Question], k: int = 15) -> list:
    counts = collections.Counter(q.meta_info for q in questions)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def textbooks(raw_dir: Path) -> list:
    """数据包附带的教科书：各目录的文件数与总大小。"""
    root = raw_dir / "medqa/data_clean/textbooks"
    out = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        sizes = [f.stat().st_size for f in directory.iterdir() if f.is_file()]
        out.append(
            {
                "directory": directory.name,
                "files": len(sizes),
                "bytes": sum(sizes),
                "titles": sorted(f.stem for f in directory.iterdir() if f.is_file()),
            }
        )
    return out


# ---------------------------------------------------------------- 与图谱的对应


def kg_coverage(
    questions: list[mq.Question],
    disease_names: set[str],
    symptom_names: set[str],
    drug_names: set[str],
    symptoms_of: dict[str, set[str]],
) -> dict:
    """一批题目与图谱实体能对上多少。

    选项或答案与图谱实体的对应按规范化后的名称精确匹配（药品另允许去掉剂型后缀）；
    题干里提到的症状、疾病用最长匹配查找，已知噪声症状不参与。
    """
    disease_keys = {kgio.normalize_name(n) for n in disease_names}
    symptom_keys = {kgio.normalize_name(n) for n in symptom_names}
    drug_keys = {kgio.normalize_name(n) for n in drug_names}
    drug_keys |= {kgio.normalize_name(drug_base_name(n)) for n in drug_names}
    symptom_matcher = kgio.EntityMatcher(symptom_names - kgio.KNOWN_NOISE_SYMPTOMS)
    disease_matcher = kgio.EntityMatcher(disease_names)
    symptoms_by_disease = {
        kgio.normalize_name(d): {kgio.normalize_name(s) for s in ss}
        for d, ss in symptoms_of.items()
    }

    def links(text: str) -> set[str]:
        key = kgio.normalize_name(text)
        found = set()
        if key in disease_keys:
            found.add("disease")
        if key in symptom_keys:
            found.add("symptom")
        if key in drug_keys:
            found.add("drug")
        return found

    overall = empty_counter()
    by_type = {t: empty_counter() for t in TYPE_NAMES}
    examples = []
    for q in questions:
        answer_links = links(q.answer_text)
        option_links = [links(t) for t in q.option_texts()]
        qtype = question_type(q.question)
        diseases_mentioned = {kgio.normalize_name(d) for d in disease_matcher.find(q.question)}
        mentioned = {kgio.normalize_name(s) for s in symptom_matcher.find(q.question)}
        # 已识别出的疾病名里的字不再算作症状，如"糖尿病"不应记为症状"糖尿"
        mentioned = {s for s in mentioned if not any(s in d for d in diseases_mentioned)}
        evidence = mentioned & symptoms_by_disease.get(kgio.normalize_name(q.answer_text), set())
        for counter in (overall, by_type[qtype]):
            counter["n"] += 1
            counter["answer_disease"] += "disease" in answer_links
            counter["answer_symptom"] += "symptom" in answer_links
            counter["answer_drug"] += "drug" in answer_links
            counter["answer_linked"] += bool(answer_links)
            counter["all_options_disease"] += all("disease" in x for x in option_links)
            counter["all_options_linked"] += all(bool(x) for x in option_links)
            counter["no_option_linked"] += not any(option_links)
            counter["question_mentions_symptom"] += bool(mentioned)
            counter["question_mentions_disease"] += bool(diseases_mentioned)
            counter["diagnosis_answer_disease"] += qtype == "诊断" and "disease" in answer_links
            counter["diagnosis_answer_disease_with_symptom_evidence"] += qtype == "诊断" and bool(
                evidence
            )
        if qtype == "诊断" and evidence and len(examples) < 5:
            examples.append(
                {
                    "question": q.question,
                    "answer": q.answer_text,
                    "mentioned_symptoms_of_answer": sorted(evidence),
                }
            )
    return {
        "overall": overall,
        "by_type": by_type,
        "examples": examples,
    }


def empty_counter() -> dict:
    """一项统计的初始值：所有指标都显式置 0，避免累加后缺键。"""
    return dict.fromkeys(COVERAGE_KEYS, 0)


def add_coverage(target: dict, other: dict) -> None:
    """把一批题目的统计累加到另一批上。"""
    for key, value in other["overall"].items():
        target["overall"][key] += value
    for qtype, counter in other["by_type"].items():
        for key, value in counter.items():
            target["by_type"][qtype][key] += value


def coverage_for_version(
    splits: dict[str, list[mq.Question]], names: dict[str, list[str]], symptoms_of: dict
) -> dict:
    """按划分各算一遍，再累加出整体结果；示例只取测试集里的。"""
    args = (set(names["Disease"]), set(names["Symptom"]), set(names["Drug"]), symptoms_of)
    by_split = {split: kg_coverage(questions, *args) for split, questions in splits.items()}
    total = {
        "overall": empty_counter(),
        "by_type": {t: empty_counter() for t in TYPE_NAMES},
        "examples": [],
    }
    for result in by_split.values():
        add_coverage(total, result)
    return {
        "overall": total["overall"],
        "by_type": total["by_type"],
        "by_split": {split: result["overall"] for split, result in by_split.items()},
        "examples": by_split["test"]["examples"],
    }


# ---------------------------------------------------------------- 图


def plot_scale(data: dict, out_dir: Path) -> None:
    versions = list(data)
    x, width = range(len(versions)), 0.27
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, (split, color) in enumerate(zip(mq.SPLITS, ("#4c72b0", "#dd8452", "#55a868"))):
        values = [len(data[v][split]) for v in versions]
        ax.bar(
            [p + (i - 1) * width for p in x], values, width, label=SPLIT_NAMES[split], color=color
        )
        for p, v in zip(x, values, strict=True):
            ax.text(p + (i - 1) * width, v, f"{v:,}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels([VERSION_NAMES[v] for v in versions])
    ax.set_ylabel("题目数")
    ax.set_ylim(0, max(len(qs) for v in versions for qs in data[v].values()) * 1.12)
    ax.set_title("MedQA 各版本的题目数")
    ax.legend()
    save_figure(fig, out_dir / "figures" / "medqa_scale.png")


def plot_answer_keys(stats: dict, out_dir: Path) -> None:
    versions = [v for v in stats["splits"] if v.endswith("4options") or v == "Taiwan"]
    keys = sorted(
        {
            k
            for v in versions
            for s in stats["splits"][v]
            for k in stats["splits"][v][s]["answer_keys"]
        }
    )
    x, width = range(len(keys)), 0.8 / len(versions)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, version in enumerate(versions):
        counts = collections.Counter()
        for split in stats["splits"][version]:
            counts.update(stats["splits"][version][split]["answer_keys"])
        total = sum(counts.values())
        shares = [counts[k] / total * 100 for k in keys]
        ax.bar(
            [p - 0.4 + width * (i + 0.5) for p in x],
            shares,
            width,
            label=VERSION_NAMES[version],
        )
        for p, share in zip(x, shares, strict=True):
            ax.text(
                p - 0.4 + width * (i + 0.5),
                share,
                f"{share:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels(keys)
    ax.set_ylim(0, 34)
    ax.set_ylabel("占比（%）")
    ax.set_title("正确答案所在选项字母的分布（4 选项的版本）")
    ax.legend()
    save_figure(fig, out_dir / "figures" / "medqa_answer_keys.png")


def plot_question_lengths(lengths: dict[str, list[int]], out_dir: Path) -> None:
    """各版本题干字数的分布（各占自己题目数的百分比，并列柱）。"""
    bounds = [0, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 600, 1200, 3000]
    labels = [f"{lo}–{hi - 1}" for lo, hi in itertools.pairwise(bounds)]
    x, width = range(len(labels)), 0.8 / len(lengths)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, ((version, values), color) in enumerate(
        zip(lengths.items(), ("#4c72b0", "#dd8452", "#55a868"), strict=True)
    ):
        shares = [
            sum(1 for n in values if lo <= n < hi) / len(values) * 100
            for lo, hi in itertools.pairwise(bounds)
        ]
        ax.bar(
            [p - 0.4 + width * (i + 0.5) for p in x],
            shares,
            width,
            color=color,
            label=VERSION_NAMES[version],
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("题干字数")
    ax.set_ylabel("占本版本题目的比例（%）")
    ax.set_title("题干长度分布")
    ax.legend()
    save_figure(fig, out_dir / "figures" / "medqa_question_lengths.png")


def plot_types(types: dict, out_dir: Path) -> None:
    cases = [types[t]["case_questions"] for t in TYPE_NAMES]
    others = [types[t]["n"] - c for t, c in zip(TYPE_NAMES, cases, strict=True)]
    total = sum(types[t]["n"] for t in TYPE_NAMES)
    x = range(len(TYPE_NAMES))
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.bar(x, others, label="非病例题", color="#4c72b0")
    ax.bar(x, cases, bottom=others, label="病例题", color="#dd8452")
    for p, t in zip(x, TYPE_NAMES, strict=True):
        ax.text(
            p,
            types[t]["n"],
            f"{types[t]['n']:,}\n{percent(types[t]['n'], total)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels(TYPE_NAMES)
    ax.set_ylabel("题目数")
    ax.set_ylim(0, max(o + c for o, c in zip(others, cases, strict=True)) * 1.22)
    ax.set_title("大陆 4 选项版的题型分布（按题干关键词粗分）")
    ax.legend()
    save_figure(fig, out_dir / "figures" / "medqa_question_types.png")


def plot_coverage(coverage: dict, out_dir: Path) -> None:
    overall = coverage["overall"]
    rows = [(label, overall[key]) for key, label in COVERAGE_LABELS][::-1]
    values = [n / overall["n"] * 100 for _, n in rows]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.barh([label for label, _ in rows], values, color="#c44e52")
    for i, (_, n) in enumerate(rows):
        ax.text(values[i], i, f" {n:,} 题（{values[i]:.1f}%）", va="center", fontsize=9)
    ax.set_xlim(0, max(values) * 1.45)
    ax.set_xlabel("占全部题目的比例（%）")
    ax.set_title(f"{VERSION_NAMES[PRIMARY_VERSION]}与图谱的对应情况")
    save_figure(fig, out_dir / "figures" / "medqa_kg_coverage.png")


# ---------------------------------------------------------------- 汇总


def write_summary(stats: dict, books: list, path: Path) -> None:
    L: list[str] = ["# MedQA 数据分析", "", "由 `scripts/analyze_medqa.py` 自动生成。", ""]

    # 1. 规模
    totals = {
        lang: sum(s["n"] for s in stats["splits"][version].values())
        for lang, version in (("大陆", "Mainland"), ("美国", "US"), ("台湾", "Taiwan"))
    }
    L += [
        "## 1. 规模与划分",
        "",
        "三个语言版本互不重复，合计 "
        + "、".join(f"{lang} {n:,} 题" for lang, n in totals.items())
        + f"，共 {sum(totals.values()):,} 题。",
        "",
    ]
    rows = []
    for version, splits in stats["splits"].items():
        rows.append(
            [
                VERSION_NAMES[version],
                "合计",
                f"{sum(s['n'] for s in splits.values()):,}",
                "",
                "",
                "",
            ]
        )
        for split, s in splits.items():
            chars = s["question_chars"]
            rows.append(
                [
                    "",
                    SPLIT_NAMES[split],
                    f"{s['n']:,}",
                    "/".join(str(k) for k in s["options_per_question"]),
                    f"{chars['median']:g} / {chars['p95']}",
                    "—" if s["case_questions"] is None else percent(s["case_questions"], s["n"]),
                ]
            )
    L += [
        md_table(
            ["版本", "划分", "题目数", "每题选项数", "题干字数：中位数 / 95 分位", "病例题占比"],
            rows,
        ),
        "",
        "病例题指题干以患者性别描述开头、或开头 40 个字里出现年龄的题目；只对简体中文的版本统计。",
        "",
    ]

    # 2. 完整性与重复
    L += ["## 2. 完整性与重复", ""]
    rows = [
        [
            VERSION_NAMES[v],
            SPLIT_NAMES[s],
            i["answer_text_mismatch"],
            i["duplicate_question_rows"],
            i["duplicate_item_rows"],
        ]
        for v, splits in stats["integrity"].items()
        for s, i in splits.items()
    ]
    L += [
        md_table(["版本", "划分", "答案与选项不一致", "题干重复的行数", "整题重复的行数"], rows),
        "",
        "各划分之间的重叠（官方是按随机划分，同一题干会出现在不同划分里）：",
        "",
        md_table(
            ["版本", "划分对", "题干相同的题目数", "整题相同的题目数"],
            [
                [
                    VERSION_NAMES[v],
                    " / ".join(SPLIT_NAMES[s] for s in pair.split("&")),
                    o["shared_question_rows"],
                    o["shared_item_rows"],
                ]
                for v, pairs in stats["overlap"].items()
                for pair, o in pairs.items()
            ],
        ),
        "",
    ]

    # 3. 题库对账
    L += ["## 3. 与题库全量文件的对账", ""]
    rows = []
    for version, c in stats["qbank"].items():
        options = "、".join(f"{k} 个选项:{n:,}" for k, n in c["bank_options_per_question"].items())
        rows.append(
            [
                VERSION_NAMES[version],
                f"{c['bank_n']:,}",
                c["bank_malformed_rows"],
                options,
                f"{c['split_n']:,}",
                c["split_question_rows_found_in_bank"],
                c["split_items_identical_to_bank"],
                c["split_items_with_fewer_options_than_bank"],
                c["bank_rows_not_in_any_split"],
            ]
        )
    L += [
        md_table(
            [
                "版本",
                "题库题目数",
                "含非法 JSON 的行数",
                "题库中各种选项数的题目数",
                "划分文件合计",
                "题干能在题库找到",
                "与题库完全相同",
                "选项比题库少",
                "题库中未进划分",
            ],
            rows,
        ),
        "",
        "「含非法 JSON 的行数」指选项里出现 NaN 的记录；官方划分文件里没有这种问题。",
        "",
    ]

    # 4. bigbio
    L += ["## 4. 与 bigbio/med_qa 镜像的逐条比对", ""]
    rows = [
        [
            VERSION_NAMES[v],
            SPLIT_NAMES[s],
            b["official"],
            b["mirror"],
            "一致" if b["identical"] else "不一致",
            b["only_official"],
            b["only_mirror"],
        ]
        for v, splits in stats["bigbio"].items()
        for s, b in splits.items()
    ]
    L += [md_table(["版本", "划分", "官方", "镜像", "比对结果", "仅官方有", "仅镜像有"], rows), ""]

    # 5. 答案分布
    L += ["## 5. 正确答案的选项字母分布", ""]
    keys = sorted(
        {k for s in stats["splits"].values() for x in s.values() for k in x["answer_keys"]}
    )
    rows = []
    for version, splits in stats["splits"].items():
        counts = collections.Counter()
        for split in splits:
            counts.update(splits[split]["answer_keys"])
        total = sum(counts.values())
        rows.append([VERSION_NAMES[version], *[percent(counts[k], total) for k in keys]])
    L += [md_table(["版本", *keys], rows), ""]

    # 6. 题型
    L += ["## 6. 题型（按题干关键词粗分）", ""]
    for version, types in stats["types"].items():
        total = sum(t["n"] for t in types.values())
        rows = [
            [
                t,
                f"{types[t]['n']:,}",
                percent(types[t]["n"], total),
                types[t]["case_questions"],
                f"{types[t]['question_chars'].get('median', 0):g}",
            ]
            for t in TYPE_NAMES
        ]
        L += [
            f"{VERSION_NAMES[version]}（{total:,} 题）：",
            "",
            md_table(["题型", "题目数", "占比", "其中病例题", "题干字数中位数"], rows),
            "",
        ]
    L += [
        f"{VERSION_NAMES[PRIMARY_VERSION]}的题目来源（meta_info，前 15）：",
        "",
        md_table(
            ["来源", "题目数"],
            [[name, f"{n:,}"] for name, n in stats["meta_info"][PRIMARY_VERSION]],
        ),
        "",
    ]

    # 7. 与图谱的对应
    L += ["## 7. 与图谱的对应情况", ""]
    for version, cov in stats["kg_coverage"].items():
        overall = cov["overall"]
        rows = [
            [label, f"{overall[key]:,}", percent(overall[key], overall["n"])]
            for key, label in COVERAGE_LABELS
        ]
        L += [f"{VERSION_NAMES[version]}（{overall['n']:,} 题）：", ""]
        L += [md_table(["项目", "题目数", "占比"], rows), ""]
    cov = stats["kg_coverage"][PRIMARY_VERSION]
    L += [
        f"{VERSION_NAMES[PRIMARY_VERSION]}按题型拆开：",
        "",
        md_table(
            [
                "题型",
                "题目数",
                "答案是图谱中的疾病",
                "答案是图谱中的药品",
                "所有选项都是图谱中的疾病",
                "题干提到图谱中的症状",
            ],
            [
                [
                    t,
                    c["n"],
                    percent(c["answer_disease"], c["n"]),
                    percent(c["answer_drug"], c["n"]),
                    c["all_options_disease"],
                    percent(c["question_mentions_symptom"], c["n"]),
                ]
                for t, c in cov["by_type"].items()
            ],
        ),
        "",
        "按划分拆开（后三列是可用于图谱相关评测的题目数）：",
        "",
        md_table(
            [
                "划分",
                "题目数",
                "答案是图谱中的疾病",
                "答案是图谱中的药品",
                "所有选项都是图谱中的疾病",
                "诊断题且题干症状对得上答案的图谱症状",
            ],
            [
                [
                    SPLIT_NAMES[s],
                    c["n"],
                    c["answer_disease"],
                    c["answer_drug"],
                    c["all_options_disease"],
                    c["diagnosis_answer_disease_with_symptom_evidence"],
                ]
                for s, c in cov["by_split"].items()
            ],
        ),
        "",
        "示例（测试集里的诊断题：答案是图谱中的疾病，且题干症状出现在该疾病的图谱症状里）：",
        "",
    ]
    for e in cov["examples"]:
        L += [
            f"- {e['question'][:80]}",
            f"  - 答案：{e['answer']}；对上的图谱症状：{'、'.join(e['mentioned_symptoms_of_answer'])}",
        ]
    L += ["", "英文版（美国题目）与中文图谱没有可直接对应的实体名，未做匹配。", ""]

    # 8. 教科书
    L += ["## 8. 数据包附带的教科书", ""]
    L += [
        md_table(
            ["目录", "文件数", "总大小（MB）", "书目"],
            [
                [b["directory"], b["files"], f"{b['bytes'] / 1e6:.1f}", "、".join(b["titles"])]
                for b in books
            ],
        ),
        "",
    ]

    path.write_text("\n".join(L), "utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports/data_analysis")
    args = parser.parse_args()

    use_chinese_font()
    questions_dir = args.raw_dir / "medqa/data_clean/questions"
    data = {
        version: {split: mq.read_questions(questions_dir / rel) for split, rel in files.items()}
        for version, files in mq.QUESTION_FILES.items()
    }
    everything = {v: [q for s in mq.SPLITS for q in data[v][s]] for v in data}

    stats = {"splits": {}, "integrity": {}, "overlap": {}, "qbank": {}, "bigbio": {}, "types": {}}
    for version, splits in data.items():
        stats["splits"][version] = {
            s: split_stats(questions, version in CHINESE_VERSIONS)
            for s, questions in splits.items()
        }
        stats["integrity"][version] = {s: integrity(questions) for s, questions in splits.items()}
        stats["overlap"][version] = overlap(splits)
    for version in mq.QBANK_FILES:
        stats["qbank"][version] = qbank_check(version, data[version], questions_dir)
    for version, config in BIGBIO_CONFIG.items():
        stats["bigbio"][version] = bigbio_check(args.raw_dir, config, data[version])
    for version in CHINESE_VERSIONS:
        stats["types"][version] = types_stats(everything[version])
    stats["meta_info"] = {PRIMARY_VERSION: meta_info_top(everything[PRIMARY_VERSION])}

    kg_dir = args.raw_dir / "openkg_diseasekg"
    names = kgio.names_by_type(kgio.load_entities(kg_dir))
    symptoms_of = {d["name"]: set(d.get("symptom") or []) for d in kgio.load_medical(kg_dir)}
    stats["kg_coverage"] = {
        version: coverage_for_version(data[version], names, symptoms_of)
        for version in CHINESE_VERSIONS
    }

    books = textbooks(args.raw_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(stats, ensure_ascii=False, indent=2)
    (args.out_dir / "medqa_stats.json").write_text(text + "\n", "utf-8")
    write_summary(stats, books, args.out_dir / "medqa_summary.md")
    plot_scale(data, args.out_dir)
    plot_answer_keys(stats, args.out_dir)
    lengths = {
        v: [len(q.question) for q in everything[v]] for v in CHINESE_VERSIONS + ("US-4options",)
    }
    plot_question_lengths(lengths, args.out_dir)
    plot_types(stats["types"][PRIMARY_VERSION], args.out_dir)
    plot_coverage(stats["kg_coverage"][PRIMARY_VERSION], args.out_dir)
    print(f"分析结果已写入 {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
