# MediAgent-GNN

**题目 11：面向医疗问诊辅助的大模型智能体（结合 GNN 医学知识图谱）**

基于 OpenKG 公开医学知识图谱（疾病-症状-药物关系）与 MedQA 医学问答数据集，构建一个能自主调用医学知识图谱工具、用 GNN 对疾病-症状子图编码的医疗问诊辅助智能体，以降低大模型的医学幻觉。

完整任务清单、数据概况与实施路线见 [TODO.md](TODO.md)。

## 环境

使用 [uv](https://docs.astral.sh/uv/) 管理 Python 版本与依赖：

```bash
uv sync              # 创建 .venv，并按 uv.lock 精确安装依赖
uv run python <脚本>  # 在项目环境中运行
```

依赖通过国内 PyPI 镜像安装（中科大，清华备用），配置在 `pyproject.toml` 的 `[[tool.uv.index]]`。

## 目录结构

```
.
├── data/                    # 数据
│   ├── raw/                 #   原始数据集，由脚本下载，不入库
│   ├── processed/           #   预处理产物（待生成），不入库
│   └── manifest.json        #   原始数据的来源、版本与 sha256，入库
├── scripts/                 # 可执行脚本：下载、分析
├── src/mediagent_gnn/       # Python 包：数据加载与分析用的库代码
└── reports/data_analysis/   # 数据分析报告与图表
```

## 数据

原始数据不入 git，用下面的命令下载、校验并解压：

```bash
uv run python -I scripts/download_data.py            # 已存在的文件校验通过后会跳过
uv run python -I scripts/download_data.py --verify-only
```

下载优先使用国内源，每个文件都带版本与 sha256：

| 数据 | 来源 | 校验依据 |
|---|---|---|
| OpenKG DiseaseKG（`medical.json`、`entities.json`、`relations.json`、帮助文档） | OpenKG 官方站 `data.openkg.cn`（备用：GitHub 副本经国内加速） | sha256；`medical.json` 另与 GitHub 副本的 git blob 哈希一致 |
| MedQA 官方数据包 `data_clean.zip` | ModelScope `AI-ModelScope/med_qa` | 平台公布的 sha256 |
| bigbio/med_qa 的部分 parquet（仅作校验样本） | hf-mirror.com | HuggingFace 的 LFS sha256 |

几个值得知道的事实（详见 `reports/data_analysis/`）：

- MedQA 官方数据发布在 Google Drive，本机访问不了。ModelScope 上的镜像就是官方的 `data_clean.zip`。
- 官方划分文件是干净的；题库全量文件 `*qbank.jsonl` 里有 2 行含 `NaN`，加载时默认会报错。
- 大陆测试集里有 379 道题与训练集题干相同，做 few-shot 举例时要避开。

## 数据分析

```bash
uv run python -I scripts/analyze_kg.py       # 图谱：规模、对账、质量、图结构
uv run python -I scripts/analyze_medqa.py    # MedQA：规模、重复、题型、与图谱的对应
```

结果写入 `reports/data_analysis/`：

- `kg_summary.md`、`medqa_summary.md`：汇总表
- `kg_stats.json`、`medqa_stats.json`：全部统计数字
- `figures/`：图

两个脚本固定了随机种子与输出顺序，连续运行的结果完全一致。

## 约定

- 原始数据是不可信的外部文件：脚本不放进数据目录，一律用 `python -I`（隔离模式）运行，数据路径通过参数传入。
- 提交信息用 `类型: 描述`，类型包括 `feat`、`fix`、`docs`、`data`、`chore`。
