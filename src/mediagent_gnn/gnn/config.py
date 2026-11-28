"""GNN 的配置：模型结构、训练超参数、消融组合，读 configs/gnn.toml。只用标准库。"""

from __future__ import annotations

import dataclasses
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from mediagent_gnn.config import CONFIG_DIR, ConfigError

CONVS = {"gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT"}
AGGREGATIONS = {"mean": "平均", "sum": "求和", "max": "最大"}
FEATURES = {"text": "名称向量", "id": "编号向量", "both": "名称向量加编号向量"}
GNN_CONFIG_FILE = CONFIG_DIR / "gnn.toml"


@dataclass(frozen=True)
class GnnConfig:
    """编码器的结构。heads 只对 gat 有意义，aggr 只对 sage 有意义。"""

    conv: str = "gat"
    layers: int = 2
    hidden: int = 256
    heads: int = 4
    aggr: str = "mean"
    features: str = "text"
    out: int = 128
    temperature: float = 0.1
    aux_department: float = 0.0  # 科室分类辅助目标的权重，0 表示不用

    def validate(self) -> None:
        if self.conv not in CONVS:
            raise ConfigError(f"conv 只能是 {'、'.join(CONVS)}，现在是 {self.conv}")
        if self.aggr not in AGGREGATIONS:
            raise ConfigError(f"aggr 只能是 {'、'.join(AGGREGATIONS)}，现在是 {self.aggr}")
        if self.features not in FEATURES:
            raise ConfigError(f"features 只能是 {'、'.join(FEATURES)}，现在是 {self.features}")
        if self.layers < 1:
            raise ConfigError(f"layers 至少是 1，现在是 {self.layers}")
        if self.conv == "gat" and self.hidden % self.heads:
            raise ConfigError(f"gat 的 hidden（{self.hidden}）要能被 heads（{self.heads}）整除")
        if self.temperature <= 0 or self.aux_department < 0:
            raise ConfigError("temperature 要大于 0，aux_department 不能是负数")

    def label(self) -> str:
        """给人看的说明，例如「GAT，2 层，256 维，4 个头，名称向量」。"""
        parts = [CONVS[self.conv], f"{self.layers} 层", f"{self.hidden} 维"]
        if self.out != 128:
            parts.append(f"输出 {self.out} 维")
        if self.conv == "gat":
            parts.append(f"{self.heads} 个头")
        if self.conv == "sage":
            parts.append(f"聚合用{AGGREGATIONS[self.aggr]}")
        if self.features != "text":
            parts.append(FEATURES[self.features])
        if self.aux_department:
            parts.append(f"加科室分类（权重 {self.aux_department}）")
        return "，".join(parts)


@dataclass(frozen=True)
class TrainConfig:
    """训练的超参数。seed 固定时，同一台机器上连续两次训练的结果相同。"""

    epochs: int = 300
    lr: float = 0.001
    weight_decay: float = 0.0
    seed: int = 0
    patience: int = 40  # 验证集多少轮没有提升就停
    threads: int = 16
    steps_per_epoch: int = 4  # 每一轮把训练用的疾病打乱分成几批，每批走一步
    eval_every: int = 5  # 每隔多少轮在验证集上算一次成绩
    positives: str = "own"  # 哪些疾病算正确答案：own 只有真实疾病；covered 都有这些症状的疾病


@dataclass(frozen=True)
class AblationEntry:
    """消融组合里的一项：在默认配置上改了几个字段。holdout 表示也训练一个藏起部分症状边的版本；
    train 是对训练配置的改写（比如换一种训练目标）。"""

    name: str
    config: GnnConfig
    holdout: bool = False
    train: dict = field(default_factory=dict)


def parse_overrides(items: Sequence[str], config) -> object:
    """把 "layers=3" 这样的命令行参数改写到配置上，值的类型按字段本身的类型转。"""
    types = {field.name: field.type for field in dataclasses.fields(config)}
    changes = {}
    for item in items:
        key, _, value = item.partition("=")
        key = key.strip()
        if key not in types or not value:
            raise ConfigError(f"不认识的配置项或空的值：{item}（可以改的有：{'、'.join(types)}）")
        current = getattr(config, key)
        try:
            if isinstance(current, bool):
                changes[key] = {"true": True, "false": False}[value.lower()]
            else:
                changes[key] = type(current)(value)
        except (ValueError, KeyError):
            raise ConfigError(f"配置项 {key} 的值不对：{value}") from None
    return replace(config, **changes)


def _typed(kind, raw: dict, section: str):
    if unknown := set(raw) - {field.name for field in dataclasses.fields(kind)}:
        raise ConfigError(f"configs/gnn.toml 的 [{section}] 有不认识的字段：{sorted(unknown)}")
    return kind(**raw)


def load_gnn_config(
    path: Path = GNN_CONFIG_FILE, overrides: Sequence[str] = (), epochs: int | None = None
) -> tuple[GnnConfig, TrainConfig]:
    """读默认的模型配置和训练配置，再套上命令行里的改写。"""
    if not path.exists():
        raise ConfigError(f"找不到配置文件：{path}")
    raw = tomllib.loads(path.read_text("utf-8"))
    config = _typed(GnnConfig, raw.get("model", {}), "model")
    train = _typed(TrainConfig, raw.get("train", {}), "train")
    if overrides:
        config = parse_overrides(overrides, config)
    if epochs is not None:
        train = replace(train, epochs=epochs)
    config.validate()
    return config, train


def load_ablation(
    path: Path = GNN_CONFIG_FILE, only: Sequence[str] = ()
) -> list[AblationEntry]:
    """读消融组合。only 为空时返回全部，否则只返回名字在 only 里的项（顺序按配置文件）。"""
    if not path.exists():
        raise ConfigError(f"找不到配置文件：{path}")
    raw = tomllib.loads(path.read_text("utf-8"))
    base = _typed(GnnConfig, raw.get("model", {}), "model")
    entries = []
    for item in raw.get("ablation", []):
        model_fields = {f.name for f in dataclasses.fields(GnnConfig)}
        unknown = set(item) - {"name", "holdout", "train"} - model_fields
        if unknown:
            raise ConfigError(f"消融配置 {item.get('name')} 有不认识的字段：{sorted(unknown)}")
        if "name" not in item:
            raise ConfigError("消融组合里的每一项都要有 name")
        if only and item["name"] not in only:
            continue
        config = replace(base, **{k: v for k, v in item.items() if k in model_fields})
        config.validate()
        train = item.get("train", {})
        if set(train) - {f.name for f in dataclasses.fields(TrainConfig)}:
            raise ConfigError(f"消融配置 {item['name']} 的 train 里有不认识的字段：{sorted(train)}")
        entries.append(AblationEntry(item["name"], config, bool(item.get("holdout", False)), train))
    if only:
        missing = set(only) - {entry.name for entry in entries}
        if missing:
            raise ConfigError(f"配置文件里没有这些消融配置：{sorted(missing)}")
    return entries
