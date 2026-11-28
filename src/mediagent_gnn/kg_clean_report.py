"""图谱清洗报告（Markdown）：把清洗时统计出的数字写成一份能单独读懂的报告。"""

from __future__ import annotations

from mediagent_gnn.kg_clean import OUTCOME_NAMES, RELATIONS
from mediagent_gnn.report import frac, md_table

TYPE_NAMES = {
    "Disease": "疾病",
    "Symptom": "症状",
    "Drug": "药品",
    "Check": "检查项目",
    "Cure": "治疗方法",
    "Department": "科室",
}
# 对账表里每一行关系的名字和先后顺序：关系类型|头实体类型
GROUP_NAMES = {
    "has_symptom|Disease": "症状",
    "acompany_with|Disease": "并发症",
    "common_drug|Disease": "常用药品",
    "recommand_drug|Disease": "好评药品",
    "need_check|Disease": "诊断检查",
    "cure_way|Disease": "治疗方法",
    "belongs_to|Disease": "所属科室",
    "do_eat|Disease": "宜吃",
    "no_eat|Disease": "忌吃",
    "recommand_eat|Disease": "推荐食谱",
    "drugs_of|Producer": "在售药品",
    "belongs_to|Department": "科室的上下级",
}
# 不进图的三类，以及原因
UNUSED_WHY = {
    "not_used:food": ("食物：宜吃、忌吃、推荐食谱", "题目只要求疾病、症状、药物"),
    "not_used:producer_drug": ("在售药品（药品和厂家的对应）", "与题目无关"),
    "not_used:department_hierarchy": ("科室的上下级", "没有用到"),
}
PROVENANCE_LABELS = {
    "model": "出候选用的模型",
    "cross_check_model": "交叉核对用的模型",
    "noise_screened": "筛查过的症状名称",
    "noise_flagged": "主模型挑出的噪声候选",
    "noise_flagged_cross": "交叉核对模型挑出的",
    "noise_flagged_both": "两个模型都挑出的",
    "noise_kept": "确认是噪声、写进清单的",
    "colloquial_symptoms": "请模型给出说法的症状",
    "colloquial_candidates": "模型给出的口语说法（去重后）",
    "colloquial_kept": "过目后写进词典的说法",
    "synonym_candidates": "模型给出的同义组",
    "synonym_kept": "清单里的同义组（含人工补的）",
}
COUNTS = {
    "noise_screened",
    "noise_flagged",
    "noise_flagged_cross",
    "noise_flagged_both",
    "noise_kept",
    "colloquial_symptoms",
    "colloquial_candidates",
    "colloquial_kept",
    "synonym_candidates",
    "synonym_kept",
}
USES = {"core": "核心图，进 GNN", "attribute": "疾病的属性，供工具查询"}


def _n(value: int) -> str:
    return f"{value:,}"


def _listing(counts: dict[str, int]) -> str:
    """「名称」条数、…，按条数从多到少。"""
    order = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return "、".join(f"「{name}」{_n(count)}" for name, count in order)


def _reason(outcomes: dict[str, int]) -> str:
    """把一类去向写成"标签 条数；标签 条数"，条数从多到少。"""
    parts = sorted(outcomes.items(), key=lambda item: (-item[1], item[0]))
    return "；".join(f"{OUTCOME_NAMES[key].split('：')[1]} {_n(count)}" for key, count in parts)


def report_markdown(stats: dict, provenance: dict) -> str:
    s = stats
    lines = [
        "# 医学知识图谱预处理报告",
        "",
        "由 `scripts/build_kg.py` 生成，数字全部来自当次构建；改了规则或清单后重跑即可更新。",
        "",
        (
            f"输入是 OpenKG DiseaseKG 的 `medical.json`（{_n(s['input']['records'])} 条疾病记录）和"
            f" `relations.json`（{_n(s['input']['relations'])} 条关系）。输出在 `data/processed/kg/`："
            "节点表 `nodes.jsonl`、边表 `edges.jsonl`、词典 `lexicon.jsonl`，"
            "以及记录关系用途和全部统计数字的 `meta.json`。"
        ),
        "",
    ]
    lines += _before_after(s)
    lines += _rules(s)
    lines += _reconciliation(s)
    lines += _checks(s)
    lines += _graph(s)
    lines += _provenance(provenance)
    lines += [
        "## 七、复现",
        "",
        "```bash",
        "uv run python -I scripts/build_kg.py",
        "```",
        "",
        "构建是确定性的：同样的原始数据和清单，连续两次构建的输出逐字节相同。",
        "",
    ]
    return "\n".join(lines)


def _before_after(s: dict) -> list[str]:
    nodes, names, dropped = s["nodes"], s["names"], s["dropped"]
    reasons = {
        "Disease": (
            f"合并重名 {s['diseases']['merged_away']} 组，"
            f"剔除空记录 {len(s['diseases']['empty_records'])} 条，"
            f"测试条目 {len(s['diseases'].get('test_entries', []))} 条"
        ),
        "Symptom": (
            f"剔除噪声症状 {_n(len(dropped.get('Symptom', {})))} 个；"
            f"另有 {s['symptoms']['self_loop_only']} 个名称只在「疾病把自己列为症状」时出现，"
            "不单算症状"
        ),
        "Drug": (
            f"剔除碎片 {_n(len(dropped.get('Drug', {})))} 个；其余 "
            f"{_n(names['Drug']['raw'] - len(dropped.get('Drug', {})))} 个名称按通用名合并"
        ),
    }
    rows = []
    for entity_type, label in TYPE_NAMES.items():
        if entity_type not in nodes:
            continue
        merged = names[entity_type]["raw"] - len(dropped.get(entity_type, {})) - nodes[entity_type]
        why = reasons.get(entity_type) or (
            f"写法不同的重名合并 {merged} 组" if merged else "没有变化"
        )
        unit = "条记录" if entity_type == "Disease" else "个名称"
        rows.append([label, f"{_n(names[entity_type]['raw'])} {unit}", _n(nodes[entity_type]), why])
    kept = sum(row["kept"] for row in s["reconciliation"].values())
    part = s["symptoms"]["part_edges"]
    rows.append(
        [
            "关系",
            f"{_n(s['input']['relations'])} 条",
            (
                f"保留 {_n(kept)} 条，对应图里 {_n(sum(s['edges'].values()) - part)} 条边"
                f"（见第三节的说明）；另加间接症状 {_n(part)} 条"
            ),
            "见第三节",
        ]
    )
    return ["## 一、清洗前后", "", md_table(["对象", "原始", "清洗后", "变化的原因"], rows), ""]


def _rules(s: dict) -> list[str]:
    names, dropped, symptoms, lexicon, drugs = (
        s["names"],
        s["dropped"],
        s["symptoms"],
        s["lexicon"],
        s["drugs"],
    )
    rewritten = "、".join(
        f"{label} {_n(names[t]['rewritten'])}"
        for t, label in TYPE_NAMES.items()
        if t in names and names[t]["rewritten"]
    )
    rewritten_total = sum(names[t]["rewritten"] for t in names)
    merged_spellings = (
        sum(
            names[t]["raw"] - len(dropped.get(t, {})) - s["nodes"][t]
            for t in ("Symptom", "Check", "Cure", "Department")
        )
        - symptoms["self_loop_only"]
    )
    duplicates = "、".join(
        f"{GROUP_NAMES[f'{relation}|Disease']} {_n(count)} 条"
        for relation, count in sorted(s["duplicates"].items(), key=lambda item: (-item[1], item[0]))
        if f"{relation}|Disease" in GROUP_NAMES and relation in s["edges"]
    )
    loops = s["reconciliation"]
    symptom_noise = dropped.get("Symptom", {})
    drug_fragments = dropped.get("Drug", {})

    normal = [
        "## 二、清洗规则",
        "",
        "### 2.1 写法（不改变含义）",
        "",
        md_table(
            ["编号", "问题", "处理办法", "规模"],
            [
                [
                    "N1",
                    (
                        "同一个名称有多种写法：全角和半角的括号、空格、字母大小写、"
                        "罗马数字（「人凝血因子Ⅷ」与「人凝血因子VIII」）"
                    ),
                    (
                        "统一成规范化名（全角转半角、去空白、转小写）作为实体键。"
                        "展示名取最常见的写法，其余写法作为别名进词典"
                    ),
                    (
                        f"改写了 {_n(rewritten_total)} 个写法（{rewritten}），"
                        f"合并了 {merged_spellings} 组重名"
                    ),
                ],
                [
                    "N2",
                    "疾病记录重名",
                    "合并成一条：列表取并集，文本取第一条非空的",
                    f"{s['diseases']['merged_away']} 组（「胎膜早破」）",
                ],
                [
                    "N3",
                    "同一疾病的列表里有重复项",
                    "按规范化名去重",
                    duplicates or "没有",
                ],
                [
                    "N4",
                    "同一个名称既是疾病又是症状（如「咯血」）",
                    "实体ID带上类型，两者各算各的",
                    f"{_n(s['shared_names'])} 个名称",
                ],
            ],
        ),
        "",
    ]
    noise = [
        "### 2.2 剔除噪声",
        "",
        md_table(
            ["编号", "问题", "处理办法", "规模"],
            [
                [
                    "D1",
                    "爬虫噪声：源网页上医生的名字等被当成了症状，「驻站医」挂在 422 种疾病上",
                    "整体剔除这些症状和它们的关系。清单的来历见第六节",
                    (f"{len(symptom_noise)} 个名称，牵连 {_n(sum(symptom_noise.values()))} 条关系"),
                ],
                [
                    "D2",
                    (
                        "药品碎片：带括号的药名被爬虫拆开，括号里的部分成了单独的「药品」，"
                        "如「肠内营养混悬液(SP)」里的「SP」、「多维元素片(21)」里的「21」"
                    ),
                    "规则：去掉剂型后不含汉字的药品名就是碎片，整体剔除",
                    (
                        f"{len(drug_fragments)} 个名称，"
                        f"牵连 {_n(sum(drug_fragments.values()))} 条关系"
                    ),
                ],
                [
                    "D3",
                    "自环：疾病把自己列为症状，或把并发症写成自己",
                    "删除",
                    (
                        f"症状 {_n(loops['has_symptom|Disease']['dropped'].get('dropped:self_loop', 0))} 条，"
                        f"并发症 {_n(loops['acompany_with|Disease']['dropped'].get('dropped:self_loop', 0))} 条"
                    ),
                ],
                [
                    "D4",
                    "空记录：简介为空，又没有任何关系，是爬到的一个空页面",
                    "删除",
                    (
                        f"{len(s['diseases']['empty_records'])} 条："
                        + "、".join(f"「{name}」" for name in s["diseases"]["empty_records"])
                    ),
                ],
                [
                    "D5",
                    "测试条目：名称后面带着「-测试」，是源网站的测试数据",
                    "删除",
                    (
                        f"{len(s['diseases'].get('test_entries', []))} 条："
                        + "、".join(f"「{name}」" for name in s["diseases"].get("test_entries", []))
                    ),
                ],
            ],
        ),
        "",
        (
            "判断的标准是「是不是医学内容」，不是「严格说是不是症状」。网站把发病机制、治疗操作、"
            "解剖结构列在症状下面的（如「心肌耗氧量增加」「泌尿生殖窦」），是原网站的归类问题，"
            "不是噪声，所以保留。"
        ),
        "",
    ]
    if symptom_noise:
        noise += [
            f"被剔除的症状名称（括号里是牵连的关系数）：{_listing(symptom_noise)}。",
            "",
        ]
    if drug_fragments:
        noise += [f"被剔除的药品碎片：{_listing(drug_fragments)}。", ""]
    keep = [
        "### 2.3 保留、但要留意",
        "",
        md_table(
            ["编号", "问题", "处理办法", "规模"],
            [
                [
                    "K1",
                    "被截断的名称，如「发热伴咳嗽、咯...」，是网页截取时超长被截断的",
                    (
                        "保留并标记 truncated。不进词典，因为没有人会这样写；"
                        "其中能拆出症状片段的按 K2 处理"
                    ),
                    f"{_n(symptoms['truncated'])} 个",
                ],
                [
                    "K2",
                    (
                        "复合症状：一个名称里有几个症状，或者带着部位和修饰，"
                        "如「发热伴寒战」「腰骶部或下腰部疼痛」「颈动脉搏动减弱或消失」"
                    ),
                    (
                        "原名原样保留，原图的边不动。另外按连接词切开，"
                        "只保留本身就是症状名的片段，给疾病补一条 `has_symptom_part` 边；"
                        "「腰骶部」「消失」这类片段丢掉"
                    ),
                    (
                        f"{_n(symptoms['compound'])} 个复合名称，其中 {symptoms['split']} 个拆出了片段，"
                        f"共 {_n(symptoms['part_edges'])} 条间接关系"
                    ),
                ],
                [
                    "K3",
                    "列表只截取了网页上的前几项：每种疾病最多 12 个症状、10 项检查、4 种常用药品",
                    "不做补全。图谱里没有的不等于错误，工具和评测都要记住这一点",
                    "—",
                ],
            ],
        ),
        "",
    ]
    extra = [
        "### 2.4 补充检索入口（不改原图的边）",
        "",
        md_table(
            ["编号", "问题", "处理办法", "规模"],
            [
                [
                    "A1",
                    "病人的口语说法在图谱里找不到，如「头疼」「拉肚子」",
                    "词典里加口语条目：口语说法 → 图谱里的症状。清单的来历见第六节",
                    (
                        f"{_n(lexicon['colloquial_forms'])} 个说法，"
                        f"{_n(lexicon['colloquial'])} 条词典条目（一个说法可以对应几个相近的症状）"
                    ),
                ],
                [
                    "A2",
                    "意思相同的症状各算各的，如乏力、无力、疲乏、疲劳",
                    "归成同义组，检索时可以一并取出；实体不合并",
                    f"{lexicon['synonym_groups']} 组",
                ],
                [
                    "A3",
                    "药品名带着剂型，如「硝苯地平缓释片」「硝苯地平片」",
                    "通用名作为节点，带剂型的全名作为别名进词典",
                    f"{_n(drugs['with_alias'])} 个药品带有别名",
                ],
            ],
        ),
        "",
    ]
    unused: dict[str, int] = {}
    for row in s["reconciliation"].values():
        for outcome, count in row["not_used"].items():
            unused[outcome] = unused.get(outcome, 0) + count
    out = [
        "### 2.5 不进图的部分",
        "",
        md_table(
            ["内容", "条数", "原因"],
            [
                [what, _n(unused[outcome]), why]
                for outcome, (what, why) in UNUSED_WHY.items()
                if outcome in unused
            ],
        ),
        "",
    ]
    return normal + noise + keep + extra + out


def _reconciliation(s: dict) -> list[str]:
    order = list(GROUP_NAMES)
    rows = []
    total = {"raw": 0, "kept": 0, "dropped": 0, "not_used": 0}
    for group in sorted(s["reconciliation"], key=lambda g: order.index(g) if g in order else 99):
        row = s["reconciliation"][group]
        relation = group.split("|")[0]
        rows.append(
            [
                GROUP_NAMES.get(group, group),
                _n(row["raw"]),
                _n(row["kept"]),
                _reason(row["dropped"]) or "—",
                _reason(row["not_used"]) or "—",
                _n(s["edges"].get(relation, 0)) if row["kept"] else "—",
            ]
        )
        total["raw"] += row["raw"]
        total["kept"] += row["kept"]
        total["dropped"] += sum(row["dropped"].values())
        total["not_used"] += sum(row["not_used"].values())
    rows.append(
        [
            "合计",
            _n(total["raw"]),
            _n(total["kept"]),
            _n(total["dropped"]),
            _n(total["not_used"]),
            "",
        ]
    )
    sourced = [group for group in s["reconciliation"] if group.endswith("|Disease")]
    extra = sum(s["list_items"].values()) - sum(
        s["reconciliation"][group]["raw"] for group in sourced
    )
    duplicates = sum(s["duplicates"].values())
    department_rows = s["reconciliation"]["belongs_to|Disease"]["raw"]
    department_items = s["list_items"].get("belongs_to", 0)
    return [
        "## 三、与原始数据逐条对账",
        "",
        (
            "官方 `relations.json` 里的每一条关系都查了去向。每行的原始条数等于保留、剔除、"
            "未采用三项之和。"
        ),
        "",
        md_table(["关系", "原始", "保留", "剔除", "未采用", "图里的边数"], rows),
        "",
        (
            f"- 原始 {_n(total['raw'])} 条 = 保留 {_n(total['kept'])} + 剔除 {_n(total['dropped'])} + "
            f"未采用 {_n(total['not_used'])}。"
        ),
        (
            "- 「图里的边数」与「保留」不同有两个原因。同一疾病、同一关系下的不同写法并成了一条边，"
            "主要是同一药品的不同剂型，所以药品的边数比保留少；科室则相反，见下一条。"
        ),
        (
            f"- `medical.json` 的列表比官方关系多 {_n(extra)} 条。其中 {duplicates} 条是同一疾病"
            "列表内的重复，官方构建时已去掉。科室官方只保留每个疾病的最后一级"
            f"（{_n(department_rows)} 条），这里把列表里的全部层级都保留（共 {_n(department_items)} 条），"
            "所以所属科室的边数比保留多。"
        ),
        "",
    ]


def _checks(s: dict) -> list[str]:
    isolated = s["diseases"]["isolated"]
    isolated_text = str(len(isolated))
    if isolated:
        isolated_text += "：" + "、".join(f"「{d.split(':', 1)[1]}」" for d in isolated)
    return [
        "## 四、质量检查",
        "",
        md_table(
            ["检查项", "结果"],
            [
                ["悬空边（头或尾实体不在节点表里）", str(s["checks"]["dangling_edges"])],
                ["边的两端类型与关系对不上的", str(s["checks"]["malformed_edges"])],
                ["没有任何关系的疾病", isolated_text],
                ["清单指向的症状都在图谱里", "通过（否则构建直接报错）"],
                ["官方关系都能在 medical.json 里找到来源", "通过（否则构建直接报错）"],
            ],
        ),
        "",
    ]


def _graph(s: dict) -> list[str]:
    nodes = s["nodes"]
    diseases = s["diseases"]
    symptoms = s["symptoms"]
    lexicon = s["lexicon"]
    top = "、".join(f"「{name}」{_n(count)}" for name, count in symptoms["top"])
    return [
        "## 五、清洗后的图",
        "",
        md_table(
            ["节点", "数量"],
            [[TYPE_NAMES[t], _n(n)] for t, n in sorted(nodes.items(), key=lambda item: -item[1])],
        ),
        "",
        md_table(
            ["关系", "边数", "用途"],
            [
                [RELATIONS[relation][0], _n(count), USES[RELATIONS[relation][1]]]
                for relation, count in sorted(s["edges"].items(), key=lambda item: -item[1])
            ],
        ),
        "",
        (
            f"- 疾病：有症状的 {_n(diseases['with_symptom'])} 个"
            f"（{frac(diseases['with_symptom'] / nodes['Disease'])}），其中 3 个以上症状的 "
            f"{_n(diseases['with_3_symptoms'])} 个；有药品信息的 {_n(diseases['with_drug'])} 个；"
            f"两者都有的 {_n(diseases['with_symptom_and_drug'])} 个。"
        ),
        (
            f"- 症状：{_n(nodes['Symptom'])} 个，其中只对应 1 种疾病的 "
            f"{_n(symptoms['single_disease'])} 个，对应 50 种以上疾病的 "
            f"{_n(symptoms['fifty_or_more'])} 个。对应疾病最多的是：{top}。"
        ),
        (
            f"- 词典：{_n(lexicon['entries'])} 种写法，其中规范名 {_n(lexicon['name'])}、"
            f"别名 {_n(lexicon['alias'])}、口语说法 {_n(lexicon['colloquial'])} 条。"
            "同一个写法可以对应多个实体，例如既是疾病又是症状的名称。"
        ),
        "",
    ]


def _provenance(provenance: dict) -> list[str]:
    lines = [
        "## 六、需要人判断的清单是怎么定下来的",
        "",
        (
            "有两件事没法用规则判断，交给学校网关上的模型出候选，再逐条过目后才写进 "
            "`resources/kg/curation.toml`。构建只读这份清单，不读模型的输出。"
        ),
        "",
    ]
    if provenance:
        lines += [
            md_table(
                ["项目", "数量"],
                [
                    [PROVENANCE_LABELS.get(key, key), _n(value) if key in COUNTS else str(value)]
                    for key, value in provenance.items()
                ],
            ),
            "",
        ]
    added = provenance.get("synonym_kept", 0) - provenance.get("synonym_candidates", 0)
    lines += [
        (
            "- **噪声症状（规则 D1）**：先由人工抽查得到 18 个。再把全部症状名称分批交给模型，"
            "让它只挑爬虫噪声，也就是人名、职业称谓、网页残留、无意义字符；"
            "又用另一个模型独立筛了一遍做交叉核对。候选逐条看过，是噪声的才写进清单。"
        ),
        (
            "- **口语说法（规则 A1）**：对最常见的症状，请模型给出病人口中的说法，逐条过目。"
            "只留病人真会说的，去掉更像术语换写的；已经是图谱症状名的说法（「低烧」之于「低热」）"
            "改放进同义组。"
        ),
        (
            f"- **同义组（规则 A2）**：模型明确提出的只有 {provenance.get('synonym_candidates', 0)} 组；"
            f"过目口语候选时，把名称不同但意思相同的症状另补了 {added} 组。"
            "意思相近但不相同的（如「头晕」与「眩晕」）不归组。"
        ),
        "- 候选由 `scripts/kg_llm_candidates.py` 生成，结果在 `runs/kg_candidates/`（不入库）。",
        "",
    ]
    return lines
