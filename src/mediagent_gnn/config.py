"""配置加载：configs/ 下的 TOML 文件，以及项目根目录 .env 里的密钥。"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
ENV_FILE = PROJECT_ROOT / ".env"


def load_env(path: Path = ENV_FILE) -> int:
    """把 .env 里的键值对写入环境变量（已存在的不覆盖），返回读入的条数。"""
    if not path.exists():
        return 0
    count = 0
    for line in path.read_text("utf-8").splitlines():
        line = line.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key, value)
        count += 1
    return count


class ConfigError(ValueError):
    """配置文件或密钥有问题。脚本把它变成一句提示，而不是一段堆栈。"""


@dataclass(frozen=True)
class ModelConfig:
    """一个 LLM 后端（OpenAI 兼容的 chat 接口）。api_key 不会出现在 repr 里。"""

    name: str
    base_url: str
    model: str
    max_concurrency: int = 2
    timeout: float = 120.0
    max_retries: int = 5
    temperature: float | None = 0.0
    max_tokens: int | None = None
    seed: int | None = None
    extra_body: dict = field(default_factory=dict)
    api_key: str = field(default="", repr=False)

    def public_dict(self) -> dict:
        """写进运行记录的配置，不含密钥。"""
        fields = (f for f in dataclasses.fields(self) if f.name != "api_key")
        return {f.name: getattr(self, f.name) for f in fields}


@dataclass(frozen=True)
class SystemConfig:
    """一个系统：给 Agent 哪些知识类工具，是否开启反思校验，gnn_rank 用哪个 GNN 模型。"""

    name: str
    tools: tuple[str, ...]
    reflection: bool
    gnn_model: str = ""  # models/gnn/ 下的目录名，只有用到 gnn_rank 的系统需要


def _read_toml(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f"找不到配置文件：{path}")
    return tomllib.loads(path.read_text("utf-8"))


def load_models(path: Path = CONFIG_DIR / "models.toml") -> dict[str, ModelConfig]:
    """读取各模型后端；密钥按配置里写的环境变量名从 .env 或环境变量取。"""
    load_env()
    allowed = {f.name for f in dataclasses.fields(ModelConfig)} | {"api_key_env"}
    models = {}
    for name, raw in _read_toml(path).get("models", {}).items():
        if unknown := set(raw) - allowed:
            raise ConfigError(f"模型配置 {name} 有不认识的字段：{sorted(unknown)}")
        env_name = raw.get("api_key_env")
        api_key = os.environ.get(env_name, "") if env_name else "none"
        if env_name and not api_key:
            raise ConfigError(f"模型 {name} 需要密钥：请在 .env 里设置 {env_name}")
        models[name] = ModelConfig(
            name=name, api_key=api_key, **{k: v for k, v in raw.items() if k != "api_key_env"}
        )
    return models


def load_systems(path: Path = CONFIG_DIR / "systems.toml") -> dict[str, SystemConfig]:
    """读取各系统的定义。"""
    systems = _read_toml(path).get("systems", {})
    allowed = {f.name for f in dataclasses.fields(SystemConfig)}
    for name, raw in systems.items():
        if unknown := set(raw) - allowed:
            raise ConfigError(f"系统配置 {name} 有不认识的字段：{sorted(unknown)}")
    return {
        name: SystemConfig(
            name=name,
            tools=tuple(raw.get("tools", [])),
            reflection=raw.get("reflection", False),
            gnn_model=raw.get("gnn_model", ""),
        )
        for name, raw in systems.items()
    }
