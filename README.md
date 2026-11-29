# MediAgent-GNN

**题目 11：面向医疗问诊辅助的大模型智能体（结合 GNN 医学知识图谱）**

基于 OpenKG 公开医学知识图谱（疾病-症状-药物关系）与 MedQA 医学问答数据集，构建一个能自主调用医学知识图谱工具、用 GNN 对疾病-症状子图编码的医疗问诊辅助智能体，以降低大模型的医学幻觉。

完整任务清单、数据概况、设计决定与实施路线见 [TODO.md](TODO.md)。

## 环境

使用 [uv](https://docs.astral.sh/uv/) 管理 Python 版本与依赖：

```bash
uv sync               # 创建 .venv，并按 uv.lock 精确安装依赖
uv run python -I <脚本>  # 在项目环境中以隔离模式运行
```

依赖通过国内 PyPI 镜像安装（中科大，清华备用），配置在 `pyproject.toml` 的 `[[tool.uv.index]]`。

## 密钥

```bash
cp .env.example .env   # 然后填入 TONGJI_AGI_API_KEY
```

`.env` 已被 git 忽略。密钥只放在这里，不写进配置文件、代码和日志。

## 目录结构

```
.
├── configs/                 # 配置：各模型后端（models.toml）、各系统（systems.toml）、GNN 的默认配置与消融组合（gnn.toml）
├── data/
│   ├── raw/                 #   原始数据集，由脚本下载，不入库
│   ├── processed/eval/      #   评测集，由脚本构建，不入库
│   ├── processed/kg/        #   清洗后的图谱，由脚本构建，不入库
│   └── manifest.json        #   原始数据的来源、版本与 sha256，入库
├── resources/kg/            #   图谱清洗用到的人工确认清单，入库
├── models/                  #   本地部署的开源模型和嵌入模型，由脚本下载，不入库；训练出来的 GNN 模型也在这里（gnn/）
│   └── manifest.json        #   模型的来源、版本与 sha256，入库
├── envs/gpu/                #   只在显卡上训练 GNN 时用的环境（torch 的 CUDA 版），有独立的锁文件
├── scripts/                 # 可执行脚本：下载、分析、图谱预处理、构建评测集、训练 GNN、运行评测
├── src/mediagent_gnn/       # Python 包
│   ├── agent/               #   Agent 循环、工具注册表、提示词、图谱工具
│   ├── eval/                #   评测集、运行器、指标
│   ├── gnn/                 #   GNN 子图编码：核心图数据、编码器、训练、评测、运行时的排序
│   ├── llm/                 #   LLM 后端封装
│   └── kg.py、medqa.py 等    #   图谱与 MedQA 的数据加载、绘图、报告工具
├── tests/                   # 单元测试（不联网）
├── runs/                    #   每次评测的原始轨迹与响应缓存，不入库
└── reports/                 #   数据分析（data_analysis/）与实验指标（experiments/），入库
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

- MedQA 官方数据发布在 Google Drive，直连访问不了。ModelScope 上的镜像就是官方的 `data_clean.zip`。
- 官方划分文件是干净的；题库全量文件 `*qbank.jsonl` 里有 2 行含 `NaN`，加载时默认会报错。
- 大陆测试集里有 379 道题与训练集题干相同，做 few-shot 举例时要避开。

## 本地模型

除了学校网关上的模型，还可以用本地部署的开源模型。权重不入 git，下载和校验的办法与原始数据相同：

```bash
uv run python -I scripts/download_models.py            # 已存在的文件校验通过后会跳过；中断后重跑会续传
uv run python -I scripts/download_models.py --verify-only
```

| 模型 | 来源 | 许可 | 大小 |
|---|---|---|---|
| 通义千问 Qwen3.5-9B | ModelScope `Qwen/Qwen3.5-9B`（备用：hf-mirror.com） | Apache-2.0 | 19.3 GB |

每个文件固定到具体提交并带 sha256。sha256 取自 ModelScope 的 LFS 元数据，权重和 `tokenizer.json` 另与 HuggingFace 的 LFS 元数据核对一致；其余小文件在 HuggingFace 上不经 LFS 存储，用它的 git blob 哈希校验。

用 vLLM 起一个 OpenAI 兼容的服务。vLLM 不在项目的 uv 环境里，要单独装一个环境（本仓库实测：Python 3.12，vLLM 0.22.1rc1 开发版、torch 2.11.0，均为 CUDA 12.9 版）。`scripts/serve_local_model.sh` 把启动、等待就绪和关闭都包好了：

```bash
scripts/serve_local_model.sh               # 后台启动，等到服务就绪才返回；日志在 runs/local_qwen_vllm.log
scripts/serve_local_model.sh --stop        # 用完以后关掉，释放显存
scripts/serve_local_model.sh --foreground  # 在前台运行、直接看日志，Ctrl+C 关闭
```

脚本开头写全了说明：服务地址、模型名、怎么判断就绪、有哪些参数。几个要点：

- vLLM 按这个顺序找：环境变量 `QWEN_VLLM_ENV` 指定的环境根目录；`$HOME/miniconda3/envs/qwen35`；当前 PATH 里的 `vllm`（例如已经 `conda activate` 了的环境）。都没有时脚本报错退出，不会启动。
- 启动前会检查权重、显卡和端口；服务已经在运行时直接返回，不会重复启动。权重不在了就回到上面的下载命令。
- 显卡可能是和别人共用的，用完记得 `--stop`。服务占用的显存约为"显存总量 × `--gpu-memory-utilization`"，默认 0.6；在一块 48 GB 的显卡上实测约 29 GB（其中权重 16.8 GiB、KV 缓存 9 GiB）。
- vLLM 的参数照 Qwen3.5 官方模型卡的写法：`--language-model-only` 只加载语言模型、跳过视觉编码器（评测全是文本）；`--enable-auto-tool-choice` 和 `--tool-call-parser qwen3_coder` 开启原生工具调用，少了它们 `check_backend.py` 不会通过；`--reasoning-parser qwen3` 让思考内容单独放在 `reasoning_content` 里。
- 端口默认 8000，与 `configs/models.toml` 里 `local-qwen3-5-9b` 的 `base_url` 对应，改端口要两处一起改。

服务起来后，对应的模型配置是 `local-qwen3-5-9b`，照常检查后端、运行评测：

```bash
uv run python -I scripts/check_backend.py --model local-qwen3-5-9b
uv run python -I scripts/run_eval.py --model local-qwen3-5-9b --system baseline --dataset medqa_mcq --limit 50
```

这份配置关掉了 Qwen3.5 默认开启的思考模式，原因写在 `configs/models.toml` 的注释里；服务本身不限定思考模式，两种都由配置切换。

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

## 图谱预处理

```bash
uv run python -I scripts/build_kg.py
```

把 OpenKG DiseaseKG 的原始记录清洗成节点表、边表和词典，写入 `data/processed/kg/`（不入库）：

| 文件 | 内容 |
|---|---|
| `nodes.jsonl` | 实体：ID、类型、展示名、别名、标记；疾病带文本属性（简介、病因、预防等）和分类路径 |
| `edges.jsonl` | 边：头、关系、尾，以及它来自原始数据里的哪些名称 |
| `lexicon.jsonl` | 词典：一种写法 -> 对应的实体。写法包括规范名、别名和病人的口语说法 |
| `meta.json` | 各关系的用途（核心图 / 疾病属性）、输入文件的 sha256、全部统计数字 |

- 实体ID是"类型 + 规范化名"。同一个名称可以既是疾病又是症状，所以类型在ID里。
- 核心图（给 GNN）用五类关系：症状、从复合症状里拆出的症状片段、常用药品、好评药品、并发症。所属科室、诊断检查、治疗方法作为疾病的属性，供工具查询。食物和在售药品不进图。
- 官方 `relations.json` 里的 312,159 条关系逐条对账，每条都能查到去向：保留、剔除（附原因）或未采用。
- 需要人来判断的两件事（哪些症状是爬虫噪声、口语说法对应哪个症状）记在人工确认的清单 `resources/kg/curation.toml` 里。模型只出候选（`scripts/kg_llm_candidates.py`），构建只读这份清单。
- 清洗规则、每条规则的规模和对账表见 `reports/data_analysis/kg_cleaning.md`，由同一条命令生成。

构建是确定性的：同样的原始数据和清单，输出逐字节相同。

## 图谱检索与语义层

Agent 的图谱工具把一个说法对到图谱节点上，依次试四层，前一层有结果就不再往下：

| 层 | 做法 | 例子 |
|---|---|---|
| 规范名、别名、口语说法 | 查清洗出的词典 | `拉肚子` 对上「腹泻」；`阿昔洛韦缓释片` 对上「阿昔洛韦」 |
| 写法差异 | 只差「症 / 征」这类固定的字，或末尾多一个「病」「症」 | `骨筋膜室综合症` 对上「骨筋膜室综合征」 |
| 包含 | 说法里带着图谱名称 | `右股骨颈骨折` 对上「股骨颈骨折」 |
| 语义相近 | 嵌入模型给出的相近度不低于 0.80 | `腰间盘突出症` 对上「腰椎间盘突出」 |

医学名称里差一个字往往就是不同的病，所以"字面相近"只认上表那几种固定的写法差异，其余交给语义层。按症状找疾病不靠名称：`kg_screen` 把每个说法先对到症状，再按命中的症状给疾病打分，越少见的症状权重越高。

语义层用的是 `bge-base-zh-v1.5` 的 ONNX 版本（智源，MIT 许可，约 1 亿参数），从国内镜像 hf-mirror.com 下载，CPU 可跑：

```bash
uv run python -I scripts/kg_embeddings.py download   # 下载模型，逐文件校验
uv run python -I scripts/kg_embeddings.py build      # 给每个节点名算一个向量
```

模型放在 `models/bge-base-zh-v1.5-onnx/`，向量写在 `data/processed/kg/vectors.npz`，都不入库。没有向量文件时前三层照常工作，语义层不启用。

嵌入模型分不清「急性阑尾炎」和「慢性阑尾炎」、「心室颤动」和「心房颤动」，相近度和真正的同义词一样高。所以语义层加了两条规则，并且只把结果当候选：

- 限定词不同的名称不配；含意思相对的词的名称不配（心室 / 心房、增多 / 减少、甲状腺 / 甲状旁腺等）。
- 语义匹配的结果写明"名称不同，请自行判断"。查疾病时遇到语义匹配，工具只列出候选，由 Agent 用名称再查一次。

三份实测报告在 `reports/data_analysis/`：`kg_retrieval.md`（筛查打分的比较、评测集里的名称能对上多少）、`kg_embeddings.md`（语义层的检验、阈值的来历、过目的结论）、`kg_cleaning.md`（清洗规则）。

## GNN 子图编码

系统③在系统②的基础上多一个工具 `gnn_rank`。它背后的 GNN 把核心图里的每个节点编码成一个向量。核心图是清洗后的图谱里标为 core 的五类关系（症状、拆出的症状片段、常用药品、好评药品、并发症），17,773 个节点、约 12 万条边。

- **怎么编码**：节点名称的 bge 向量（语义层已经算好的那一份）经一层线性映射，加上类型向量，再过若干层图卷积。图卷积可以是 GCN、GraphSAGE（平均、求和、最大）或 GAT，层数和注意力头数可配置。一个节点经过 L 层后的向量，就是它 L 跳邻域汇聚的结果，也就是它那个疾病–症状–药物局部子图的编码；邻域再大，向量的长度也不变，所以不用先排序截断。
- **怎么训练**：不需要人工标注。对每种疾病，把它自己的几个症状当作一次问诊，用对比学习让真实疾病在全部疾病里排到最前。有症状的疾病按 8:1:1 分训练、验证、测试，名称只差一个字的分在同一份。
- **图谱固定，向量只算一次**：训练完把所有节点的向量存盘（约 9 MB）。`gnn_rank` 运行时只做查表和乘法，不占显卡，也不需要 torch。
- **`gnn_rank` 的排序**：图谱明确记载了这些症状的疾病，按 `kg_screen` 的顺序取 `limit` 个；另外给 2 个 GNN 推断出来的、图谱没有明确记载的候选（`matched` 为空），不占 `limit`。

```bash
uv sync --project envs/gpu                                               # 只在显卡上训练时需要
uv run --project envs/gpu python -I scripts/train_gnn.py --name gat-l2   # 只用训练集里的疾病训练，报告测试集上的成绩
uv run --project envs/gpu python -I scripts/train_gnn.py --name gat-l2-all --data all   # 在全部疾病上训练，部署用
uv run --project envs/gpu python -I scripts/gnn_ablation.py              # 跑消融组合，和现行打分比，写报告
uv run python -I scripts/gnn_ablation.py --report-only                  # 不训练，只用已有的结果重新写报告
```

- 默认配置和消融组合都在 `configs/gnn.toml`，每个配置训练一个版本，要改组合只改这一个文件。中断后重跑同一条命令会接着做。
- 项目根目录的环境里 torch 是 CPU 版，能在 CPU 上训练并且逐位复现，但很慢（一个配置要几十分钟）。显卡环境 `envs/gpu/` 有自己独立的锁文件，装的是 CUDA 12.9 版（约 3.5 GB，从上海交大的 PyTorch 镜像装；需要较新的 NVIDIA 驱动，实测 575.64.03），日常的 `uv sync` 不会下载它。显卡上浮点累加的顺序不固定，同样的种子两次训练只有很小的差别。
- 训练出来的模型在 `models/gnn/<名字>/`（不入库）：配置、权重、节点向量、检索成绩。系统③用哪个，写在 `configs/systems.toml` 的 `gnn_model`；运行设定里记着模型文件的哈希，换了模型续跑会报错。
- GNN 有没有用、怎么判断、消融的结果，见 `reports/experiments/gnn_retrieval.md`。

## 评测

### 构建评测集

```bash
uv run python -I scripts/build_eval_sets.py
```

写入 `data/processed/eval/`，固定种子，重复构建的结果一致：

| 评测集 | 内容 | 测什么 |
|---|---|---|
| `medqa_mcq` | MedQA 大陆 4 选项版测试集 3,426 题 | 选择题准确率；每题带有"图谱可覆盖子集"的标记 |
| `fact_check` | 考题陈述 1,000 条，正确、错误各 500 条 | 认可错误率（幻觉指标）、误报率 |

`fact_check` 只取命题人明确认定了对错的选项：错误陈述来自"选错误的"题目里被选中的选项，正确陈述来自"选正确的"题目的正确选项和"选错误的"题目的其余选项。

### 检查模型后端

```bash
uv run python -I scripts/check_backend.py --model gateway-deepseek
```

检查四项：连通性与模型列表、对话、原生工具调用、强制提交。后两项不通过的后端不能用来跑评测。

### 运行评测

```bash
# 抽 50 题冒烟
uv run python -I scripts/run_eval.py --model gateway-deepseek --system baseline --dataset medqa_mcq --limit 50

# 全量
uv run python -I scripts/run_eval.py --model gateway-deepseek --system baseline --dataset medqa_mcq

# 中断后接着跑
uv run python -I scripts/run_eval.py --model gateway-deepseek --system baseline --dataset medqa_mcq --resume <运行ID>

# 比较同一数据集上的两次运行
uv run python -I scripts/run_eval.py --compare <运行ID> <运行ID>
```

- 模型在 `configs/models.toml` 里配置，系统在 `configs/systems.toml` 里配置。`baseline` 是纯 LLM；`kg` 是 Agent + 图谱检索，用 `kg_search`、`kg_disease`、`kg_screen` 三个工具；`kg_gnn` 再加 `gnn_rank`（GNN 子图编码，要先训练出模型）；`kg_gnn_reflect` 用到的反思模块还没有实现。
- 每次运行写入两处：`runs/<运行ID>/`（设定、每道题的完整轨迹、指标，不入库）和 `reports/experiments/<运行ID>/`（指标与汇总表，入库）。
- 模型的响应缓存在 `runs/_cache/`。同样的请求第二次起不再发送，所以重跑和续跑不会重复消耗额度。
- 汇总各次运行的指标：`uv run python -I scripts/collect_results.py`，写入 `reports/experiments/summary.md`。
- 系统 `kg`、`kg_gnn` 运行时先装载图谱（两秒左右），`kg_gnn` 再装载 GNN 模型。每道题累计发给模型的工具返回有上限，默认 1.2 万字符（`--tool-char-limit`），用完之后的返回只记进轨迹、不再发给模型。
- 工具的说明或参数格式、累计上限、GNN 模型的哈希都记在运行设定里，续跑时变了会报错。

看一次运行里 Agent 是怎么用工具的（调用率、步数、工具报错），并打印几条轨迹：

```bash
uv run python -I scripts/run_diagnostics.py <运行ID> [--samples 6] [--only 答错]
```

### 结果图表

```bash
uv run python -I scripts/plot_results.py                     # 纯 LLM（baseline）的结果：横轴是各模型
uv run python -I scripts/plot_results.py --system kg         # 别的系统，跑完后同样一条命令
uv run python -I scripts/plot_results.py --compare-systems   # 横轴换成各系统（①②③…），每个跑过两个以上系统的模型各出一套
uv run python -I scripts/plot_gnn.py                         # GNN 的消融：问答层面、强制调用、检索层面
uv run python -I scripts/plot_gnn.py --only qa retrieval     # 只画其中几组（qa、forced、retrieval）
```

与 `collect_results.py` 读同一批运行记录（各模型取最新的一次），图写入 `reports/experiments/figures/`，可以直接放进幻灯片。模型图标来自 `reports/assets/model_icons/`。

| 文件 | 内容 |
|---|---|
| `exp_accuracy_<数据集>.png` | 准确率：每个模型一根渐变柱，柱顶是数值和图标，纵轴从 0 起 |
| `exp_accuracy_<数据集>_zoom.png` | 同上，纵轴从略低于最小置信区间处画起（图上标了起点），差别看得更清楚 |
| `exp_fact_check_errors.png` | 认可错误率和误报率各一张渐变柱状图，都越低越好；下方是配对自助法给出的差值说明 |
| `exp_cost_<数据集>.png` | token 用量（M）和耗时（min），数值后面直接带单位 |
| `exp_table.png` | 关键数字总表，各列里最好的数加粗 |

按系统对比（`--compare-systems`）时横轴是系统，只画跑遍了所有评测集的系统；`<模型>` 是 `configs/models.toml` 里的名字。系统的序号和底座圆点取自 `configs/systems.toml`：

| 文件 | 内容 |
|---|---|
| `exp_systems_<模型>_accuracy_<数据集>.png`、`_zoom.png` | 各系统的准确率，柱顶是模型图标和一排底座圆点 |
| `exp_systems_<模型>_fact_check_errors.png` | 各系统的认可错误率和误报率 |
| `exp_systems_<模型>_cost_<数据集>.png` | 各系统的 token 用量和耗时 |
| `exp_systems_<模型>_difference.png` | 相邻两个系统之差（后者减前者），正的向上、负的向下，带配对自助法的 95% 置信区间，单位是百分点 |
| `exp_systems_<模型>_tool_use_<数据集>.png` | 各系统里用到每个工具的题占多少 |

`plot_gnn.py` 读各消融脚本已经写好的结果，不重新评测。其中"层数 × 聚合方式"的 20 个配置在三张图里排法相同：一行是一种指标，一列是一种层数，面板里五根柱子按编码器（聚合方式）的固定先后：

| 文件 | 内容 |
|---|---|
| `exp_gnn_qa_ablation.png` | 20 个配置接入系统③后的选择题准确率、认可错误率、误报率；下方说明 `gnn_rank` 被调用了几次 |
| `exp_gnn_forced.png` | 要求先调用 `gnn_rank` 之后，调用了工具的题占多少、准确率与对照之差（带置信区间） |
| `exp_gnn_rankers.png` | 选出来的配置上，四种排序（现行打分、GNN 单独、融合、保守的融合）在八种查询上的成绩 |
| `exp_gnn_ablation.png` | 26 个配置的 GNN 单独排序在八种查询上的平均成绩，虚线是现行打分 |
| `exp_gnn_hidden.png` | 图谱藏起 10% 症状边后用被藏起来的症状提问的成绩，另加真实题目 |

所有图共用一套样式，定义在 `src/mediagent_gnn/plotting.py`，以后新增的图也用它：`use_report_style()` 设配色和字体，`standard_axes()` 画坐标轴，`gradient_columns()` 画渐变柱和柱顶的数值、图标。以后比较不同的系统时，模型图标下方用一排小圆点表示这个系统具备的能力，角标素材和用法见 `reports/assets/capability_icons/`。

陈述核对图下方的差值说明、按系统对比时的差值图和工具用量图，以及 `plot_gnn.py` 的问答层面和强制调用两组，都要用到逐题答案，需要 `runs/` 下还留着这些运行的轨迹，并且评测集此后没有被重新构建过；不具备这个条件时只省略这些图或这句话，其余的照常生成。

### 逐题交叉分析

```bash
# 同一评测集上的多次运行：两两配对比较，并列出所有运行一起错的题
uv run python -I scripts/cross_analysis.py <运行ID> <运行ID> [<运行ID> ...]
```

同一系统换模型时，看哪些题所有模型都答错、哪些错误陈述所有模型都认可；同一模型换系统时，看加了图谱之后哪些题被改对、哪些被改错。

汇总表写入 `reports/experiments/cross_analysis/<数据集>.md`：各次运行的两两比较（都对、只有前者对、只有后者对、都错）、所有运行合起来的表现、重复出现的题前后选择是否一致；陈述核对集还会列出被所有运行认可的错误陈述。逐题明细（题目内容、各次运行的答案与理由）写入 `runs/_analysis/<数据集>.json`，不入库。

### 问答层面的消融

```bash
scripts/serve_local_model.sh                              # 需要本地模型服务
uv run python -I scripts/gnn_qa_ablation.py               # GNN 层数 × 聚合方式的 20 个配置分别接入 Agent，跑两个评测集
uv run python -I scripts/gnn_qa_ablation.py --report-only # 不运行评测，只用已有的结果重新写表
```

每个配置只是 GNN 的结构不同，提示词和其它工具完全相同，所以要先用 `scripts/gnn_ablation.py` 把它们训练出来。指标放在 `reports/experiments/gnn_qa_ablation/<配置名>/<数据集>/` 下，不混进 `summary.md`；轨迹和响应缓存仍然在 `runs/` 下，和其它运行共用，没调用 `gnn_rank` 的题在各配置下的对话完全相同，不会重复请求。汇总表写入 `reports/experiments/gnn_qa_ablation.md`。

系统③的提示词下，模型几乎不主动调用 `gnn_rank`，所以这 20 个配置的结果基本相同。`scripts/gnn_forced_ablation.py` 是一个补充实验：在提示词末尾加一段话，要求诊断题先调用 `gnn_rank`，在抽出的 200 道诊断题上把各配置跑一遍，和默认提示词的系统③、以及要求先调用 `kg_screen` 的系统②对比：

```bash
uv run python -I scripts/gnn_forced_ablation.py               # 20 个配置加两个对照
uv run python -I scripts/gnn_forced_ablation.py --report-only
```

汇总表写入 `reports/experiments/gnn_forced.md`。

## 测试

```bash
uv run pytest                      # 单元测试，不联网
uv run ruff check src scripts tests
```

## 约定

- 原始数据是不可信的外部文件：脚本不放进数据目录，一律用 `python -I`（隔离模式）运行，数据路径通过参数传入。
- 提交信息用 `类型: 描述`，类型包括 `feat`、`fix`、`docs`、`data`、`chore`。
