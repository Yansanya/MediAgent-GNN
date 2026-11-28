"""训练 GNN：症状找疾病的对比学习。只有训练时用到，评测时不导入。

每一轮把训练用的疾病打乱分成几批，每批走一步。每一步给批里的每种疾病抽一组症状（1、2、3 个
或全部，等概率）当作查询，查询向量是症状向量的逆频率加权平均。对比损失让真实疾病（名称只差
一个字的也算）的分数高于其余所有疾病；train.positives = "covered" 时都有这些症状的疾病也都算对。
验证集上的 MRR 多轮不升就停，取最好的那一轮。

在 CPU 上固定种子可以逐位复现；显卡上浮点累加的次序不固定，同样的种子两次训练会有很小的差别。
"""

from __future__ import annotations

import copy
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from mediagent_gnn.gnn.bench import gnn_only, twin_groups
from mediagent_gnn.gnn.config import GnnConfig, TrainConfig
from mediagent_gnn.gnn.data import TYPE_CODES, CoreGraph
from mediagent_gnn.gnn.model import Encoder


@dataclass
class TrainResult:
    embeddings: np.ndarray  # (节点数, 输出维) 每个节点的向量
    best_epoch: int
    epochs_run: int
    state: dict  # 最好那一轮的模型权重
    history: list[dict] = field(default_factory=list)  # 每一轮的损失和验证集成绩
    valid: dict = field(default_factory=dict)  # 最好那一轮在验证集上的成绩
    test: dict = field(default_factory=dict)  # 最好那一轮在测试集上的成绩
    seconds: float = 0.0


def symptom_diseases(core: CoreGraph) -> dict[int, np.ndarray]:
    """症状下标 -> 图谱里列出了这个症状的疾病下标（排好序的）。"""
    found: dict[int, list[int]] = {}
    for disease, rows in enumerate(core.symptoms_of):
        for symptom in rows:
            found.setdefault(symptom, []).append(disease)
    return {symptom: np.array(rows, dtype=np.int64) for symptom, rows in found.items()}


def sample_training_queries(
    rng: np.random.Generator, core: CoreGraph, rows: Sequence[int]
) -> list[np.ndarray]:
    """每种疾病抽一组症状：1、2、3 个或全部，等概率。返回症状下标的数组。"""
    sizes = rng.integers(0, 4, size=len(rows))
    queries = []
    for disease, size in zip(rows, sizes):
        pool = core.symptoms_of[disease]
        wanted = (1, 2, 3, len(pool))[size]
        if wanted >= len(pool):
            queries.append(np.array(pool, dtype=np.int64))
        else:
            queries.append(np.sort(rng.choice(pool, wanted, replace=False)).astype(np.int64))
    return queries


def positive_mask(
    core: CoreGraph,
    rows: Sequence[int],
    queries: Sequence[np.ndarray],
    *,
    diseases_of: dict[int, np.ndarray],
    twins: dict[int, np.ndarray],
    covered: bool = False,
) -> np.ndarray:
    """每条查询里哪些疾病算对：真实疾病，加上和它名称只差一个字的。covered 为 True 时，
    都有这些症状的其它疾病也算对（这样模型学不到并列的疾病之间谁先谁后）。列的次序是 core.disease_rows。"""
    column = np.full(core.n, -1, dtype=np.int64)
    column[core.disease_rows] = np.arange(len(core.disease_rows))
    mask = np.zeros((len(queries), len(core.disease_rows)), dtype=bool)
    for row, (disease, symptoms) in enumerate(zip(rows, queries)):
        if covered:
            diseases = diseases_of[symptoms[0]]
            for symptom in symptoms[1:]:
                diseases = np.intersect1d(diseases, diseases_of[symptom], assume_unique=True)
            mask[row, column[diseases]] = True
        mask[row, column[twins[disease]]] = True
    return mask


def _padded(queries: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """长短不一的查询补成矩阵：症状下标，以及每个位置上有没有症状（补出来的位置没有）。"""
    longest = max(len(query) for query in queries)
    padded = np.array(
        [np.pad(query, (0, longest - len(query)), constant_values=query[0]) for query in queries]
    )
    present = np.array(
        [[1.0] * len(query) + [0.0] * (longest - len(query)) for query in queries],
        dtype=np.float32,
    )
    return padded, present


def contrastive_loss(
    output: torch.Tensor,
    padded: np.ndarray,
    present: np.ndarray,
    idf: torch.Tensor,
    disease_index: torch.Tensor,
    mask: np.ndarray,
    *,
    temperature: float,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """对比损失和疾病向量。output 是全部节点的向量。"""
    weights = torch.clamp_min(idf[torch.from_numpy(padded).to(device)], 1e-6)
    weights = weights * torch.from_numpy(present).to(device)
    gathered = output[torch.from_numpy(padded).to(device)]  # (查询数, 最长, 维)
    share = (weights / weights.sum(1, keepdim=True))[..., None]
    query_vectors = F.normalize((gathered * share).sum(1), dim=1)
    diseases = output[disease_index]
    logits = query_vectors @ diseases.T / temperature
    positives = torch.from_numpy(mask).to(device)
    numerator = torch.logsumexp(logits.masked_fill(~positives, float("-inf")), dim=1)
    return (torch.logsumexp(logits, dim=1) - numerator).mean(), diseases


def train(
    core: CoreGraph,
    cfg: GnnConfig,
    train_cfg: TrainConfig,
    *,
    rows: np.ndarray,
    valid_queries: dict[int, list],
    test_queries: dict[int, list] | None = None,
    device: str = "cpu",
    log: Callable[[dict], None] | None = None,
) -> TrainResult:
    """在 rows 这些疾病上训练。valid_queries、test_queries 是 {症状数: 查询}，查询为
    (疾病ID, 症状ID元组)。固定 seed 时在 CPU 上结果相同。"""
    device = torch.device(device)
    if device.type == "cuda":
        # 确定性模式下 cuBLAS 要求先设好这个环境变量
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(train_cfg.seed)
    # 显卡上有些算子没有确定性的实现：只警告，不中断
    torch.use_deterministic_algorithms(True, warn_only=device.type != "cpu")
    if device.type == "cpu":
        torch.set_num_threads(train_cfg.threads)
    rng = np.random.default_rng(train_cfg.seed)
    twins = twin_groups(core)
    diseases_of = symptom_diseases(core)

    features = torch.from_numpy(core.features).to(device)
    types = torch.from_numpy(core.types).to(device)
    both_ways = np.concatenate([core.edges, core.edges[:, ::-1]])
    disease_index = torch.from_numpy(core.disease_rows).to(device)
    idf = torch.from_numpy(core.idf).to(device)
    targets = None
    if cfg.aux_department:
        targets = np.zeros((len(core.disease_rows), len(core.department_names)), dtype=np.float32)
        for row, disease in enumerate(core.disease_rows):
            targets[row, list(core.departments[disease])] = 1.0
        targets = torch.from_numpy(targets).to(device)

    model = Encoder(
        cfg,
        n_nodes=core.n,
        in_dim=core.features.shape[1],
        n_types=len(TYPE_CODES),
        edge_index=torch.from_numpy(both_ways.T.copy()),
        n_departments=len(core.department_names),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )
    rows = np.asarray(rows, dtype=np.int64)

    def measure(embeddings: np.ndarray, queries: dict[int, list]) -> dict[int, dict]:
        return {size: gnn_only(core, embeddings, items, twins=twins) for size, items in queries.items()}

    best_mrr, best_state, best_epoch = -1.0, None, 0
    history: list[dict] = []
    started = time.perf_counter()
    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        losses = []
        # 每一轮把训练用的疾病打乱分成几批，每批走一步
        for batch in np.array_split(rng.permutation(len(rows)), train_cfg.steps_per_epoch):
            batch_rows = rows[batch]
            queries = sample_training_queries(rng, core, batch_rows)
            mask = positive_mask(
                core,
                batch_rows,
                queries,
                diseases_of=diseases_of,
                twins=twins,
                covered=train_cfg.positives == "covered",
            )
            padded, present = _padded(queries)
            output = model(features, types)
            loss, diseases = contrastive_loss(
                output,
                padded,
                present,
                idf,
                disease_index,
                mask,
                temperature=cfg.temperature,
                device=device,
            )
            if targets is not None:
                loss = loss + cfg.aux_department * F.binary_cross_entropy_with_logits(
                    model.departments(diseases), targets
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))

        entry = {"epoch": epoch, "loss": float(np.mean(losses))}
        # 验证集上的成绩不必每轮都算：按 eval_every 算，最后一轮一定算
        if epoch % train_cfg.eval_every and epoch != train_cfg.epochs:
            history.append(entry)
            continue
        model.eval()
        with torch.no_grad():
            embeddings = model(features, types).cpu().numpy()
            valid = measure(embeddings, valid_queries)
        entry["valid_mrr"] = float(np.mean([metrics["mrr"] for metrics in valid.values()]))
        entry["seconds"] = time.perf_counter() - started
        history.append(entry)
        if log:
            log(entry)
        if entry["valid_mrr"] > best_mrr:
            best_mrr, best_epoch = entry["valid_mrr"], epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= train_cfg.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        embeddings = model(features, types).cpu().numpy()
    return TrainResult(
        embeddings=np.asarray(embeddings, dtype=np.float32),
        best_epoch=best_epoch,
        epochs_run=len(history),
        state={key: value.cpu() for key, value in best_state.items()},
        history=history,
        valid=measure(embeddings, valid_queries),
        test=measure(embeddings, test_queries) if test_queries else {},
        seconds=time.perf_counter() - started,
    )
