"""GNN 编码器：层数、聚合方式、注意力头数、节点特征都可配置。只有训练时用到，评测时不导入。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from mediagent_gnn.gnn.config import GnnConfig


def make_conv(cfg: GnnConfig) -> nn.Module:
    """一层图卷积。三种聚合方式：
    gcn 按度的平方根归一化后加权平均；sage 对邻居的平均、求和或最大，再和自己的向量拼接；
    gat 用多头注意力给邻居加权平均，各头的结果拼接起来。
    """
    if cfg.conv == "gcn":
        return GCNConv(cfg.hidden, cfg.hidden)
    if cfg.conv == "sage":
        return SAGEConv(cfg.hidden, cfg.hidden, aggr=cfg.aggr)
    return GATConv(cfg.hidden, cfg.hidden // cfg.heads, heads=cfg.heads)


class Encoder(nn.Module):
    """节点特征 -> 图卷积（每层带残差连接）-> 输出向量。输出的向量已经归一化，点积就是余弦相近度。

    节点特征是三部分之和：名称向量经一层线性映射（features 为 text 或 both 时）、每个节点
    可学习的编号向量（id 或 both 时）、类型的向量。L 层卷积之后，一个节点的向量就是它 L 跳邻域
    汇聚成的结果，也就是它那个疾病–症状–药物局部子图的编码。
    """

    def __init__(
        self,
        cfg: GnnConfig,
        *,
        n_nodes: int,
        in_dim: int,
        n_types: int,
        edge_index: torch.Tensor,
        n_departments: int = 0,
    ) -> None:
        super().__init__()
        # 两个方向都在里面了；只是常量，不进 state_dict
        self.register_buffer("edge_index", edge_index, persistent=False)
        self.text = nn.Linear(in_dim, cfg.hidden) if cfg.features in ("text", "both") else None
        self.identity = nn.Embedding(n_nodes, cfg.hidden) if cfg.features in ("id", "both") else None
        self.kind = nn.Embedding(n_types, cfg.hidden)
        self.convs = nn.ModuleList(make_conv(cfg) for _ in range(cfg.layers))
        self.project = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.hidden), nn.ELU(), nn.Linear(cfg.hidden, cfg.out)
        )
        # 科室分类的辅助目标：疾病的输出向量再映射到各个科室上，一种疾病可以属于几个科室
        self.departments = nn.Linear(cfg.out, n_departments) if cfg.aux_department else None
    def forward(self, features: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        hidden = self.kind(types)
        if self.text is not None:
            hidden = hidden + self.text(features)
        if self.identity is not None:
            hidden = hidden + self.identity(torch.arange(features.shape[0], device=features.device))
        for conv in self.convs:
            hidden = hidden + F.elu(conv(hidden, self.edge_index))
        return F.normalize(self.project(hidden), dim=1)

    def department_logits(self, disease_vectors: torch.Tensor) -> torch.Tensor:
        return self.departments(disease_vectors)
