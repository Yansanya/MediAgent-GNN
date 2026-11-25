# MediAgent-GNN

**题目 11：面向医疗问诊辅助的大模型智能体（结合 GNN 医学知识图谱）**

基于 OpenKG 公开医学知识图谱（疾病-症状-药物关系）与 MedQA 医学问答数据集，构建一个能自主调用医学知识图谱工具、用 GNN 对疾病-症状子图编码的医疗问诊辅助智能体，以降低大模型的医学幻觉。

完整任务清单与实施路线见 [TODO.md](TODO.md)。

## 环境

使用 [uv](https://docs.astral.sh/uv/) 管理 Python 版本与依赖：

```bash
uv sync              # 创建 .venv，并按 uv.lock 精确安装依赖
uv run python <脚本>  # 在项目环境中运行
```

## 目录结构

```
.
├── data/                    # 数据（原始数据与中间产物不入库）
│   ├── raw/                 #   原始数据集，由脚本下载
│   ├── processed/           #   预处理产物
│   └── manifest.json        # 原始数据来源、版本与 sha256（入库）
├── scripts/                 # 可执行脚本：下载、预处理、分析、实验
├── src/mediagent_gnn/       # Python 包：可复用的库代码
├── reports/                 # 分析报告、图表
└── experiments/             # 实验配置与结果
```

## 数据

原始数据不入 git，用下面的命令下载并校验：

```bash
uv run python -I scripts/download_data.py
```

来源与版本记录在 `data/manifest.json`。
