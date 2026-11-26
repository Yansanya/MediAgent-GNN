"""LLM 后端封装：OpenAI 兼容的 chat 接口，带磁盘缓存、并发上限和重试。"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletion

from mediagent_gnn.config import ModelConfig

CACHE_VERSION = 1


@dataclasses.dataclass(frozen=True)
class ToolCall:
    """模型发起的一次工具调用。"""

    id: str
    name: str
    arguments: dict  # 解析后的参数；不是合法的 JSON 对象时为空字典
    raw_arguments: str  # 接口返回的原始 JSON 字符串，回传给模型时原样使用


@dataclasses.dataclass
class Reply:
    """一次模型调用的结果。"""

    content: str
    reasoning: str  # 思考过程（接口把它单独返回时才有）
    tool_calls: list[ToolCall]
    finish_reason: str
    usage: dict[str, int]
    latency_s: float = 0.0
    cached: bool = False

    def assistant_message(self) -> dict:
        """回传给模型的 assistant 消息：不带思考内容，tool_calls 原样保留。"""
        message: dict[str, Any] = {"role": "assistant"}
        if self.content:
            message["content"] = self.content
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.raw_arguments},
                }
                for call in self.tool_calls
            ]
        return message

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "reasoning": self.reasoning,
            "tool_calls": [dataclasses.asdict(call) for call in self.tool_calls],
            "finish_reason": self.finish_reason,
            "usage": self.usage,
        }

    @classmethod
    def from_dict(cls, record: dict) -> Reply:
        calls = [ToolCall(**call) for call in record["tool_calls"]]
        return cls(
            content=record["content"],
            reasoning=record["reasoning"],
            tool_calls=calls,
            finish_reason=record["finish_reason"],
            usage=record["usage"],
            cached=True,
        )


def _reasoning_of(message) -> str:
    """思考过程所在的字段名各家不同（reasoning_content、reasoning 等）。"""
    extra = message.model_extra or {}
    for name in ("reasoning_content", "reasoning"):
        value = extra.get(name, getattr(message, name, None))
        if isinstance(value, str) and value:
            return value
        if isinstance(value, list) and value:  # 有的接口按分段返回
            return "".join(
                block.get("text", "") if isinstance(block, dict) else str(block) for block in value
            )
    return ""


def _usage_of(usage) -> dict[str, int]:
    def count(obj, name: str) -> int:
        return getattr(obj, name, None) or 0

    return {
        "prompt_tokens": count(usage, "prompt_tokens"),
        "completion_tokens": count(usage, "completion_tokens"),
        "reasoning_tokens": count(
            getattr(usage, "completion_tokens_details", None), "reasoning_tokens"
        ),
        "cached_prompt_tokens": count(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens"
        ),
    }


def reply_from_completion(response: ChatCompletion, latency_s: float = 0.0) -> Reply:
    """把接口返回的对象转成 Reply。"""
    choice = response.choices[0]
    message = choice.message
    tool_calls = []
    for index, call in enumerate(message.tool_calls or []):
        raw = call.function.arguments or "{}"
        try:
            arguments = json.loads(raw)
        except json.JSONDecodeError:
            arguments = {}
        tool_calls.append(
            ToolCall(
                id=call.id or f"call_{index}",
                name=call.function.name,
                arguments=arguments if isinstance(arguments, dict) else {},
                raw_arguments=raw,
            )
        )
    return Reply(
        content=message.content or "",
        reasoning=_reasoning_of(message),
        tool_calls=tool_calls,
        finish_reason=choice.finish_reason or "",
        usage=_usage_of(response.usage),
        latency_s=round(latency_s, 4),
    )


def cache_key(base_url: str, messages: list[dict], params: dict) -> str:
    """一次请求的缓存键：地址、消息和全部请求参数都相同的请求视为同一个。"""
    payload = json.dumps(
        {"base_url": base_url, "messages": messages, "params": params},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMClient:
    def __init__(self, config: ModelConfig, cache_dir: Path | None = None):
        self.config = config
        self._cache_dir = cache_dir / "llm" if cache_dir is not None else None
        self._gate = threading.BoundedSemaphore(max(1, config.max_concurrency))
        self._client = OpenAI(
            api_key=config.api_key or "none",
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=config.max_retries,
        )

    def list_models(self) -> list[str]:
        return sorted(model.id for model in self._client.models.list().data)

    def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        tool_choice: Any = None,
    ) -> Reply:
        """调用一次模型。同样的请求第二次起直接读缓存。"""
        params: dict[str, Any] = {"model": self.config.model}
        if tools:
            params["tools"] = tools
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
        if self.config.temperature is not None:
            params["temperature"] = self.config.temperature
        if self.config.max_tokens is not None:
            params["max_tokens"] = self.config.max_tokens
        if self.config.seed is not None:
            params["seed"] = self.config.seed
        if self.config.extra_body:
            params["extra_body"] = self.config.extra_body

        key = cache_key(self.config.base_url, messages, params)
        if (reply := self._read_cache(key)) is not None:
            return reply
        with self._gate:
            # 排队期间可能有别的线程用同样的请求写好了缓存
            if (reply := self._read_cache(key)) is not None:
                return reply
            started = time.monotonic()
            reply = reply_from_completion(
                self._request(messages, params), time.monotonic() - started
            )
        self._write_cache(key, reply)
        return reply

    def _request(self, messages: list[dict], params: dict) -> ChatCompletion:
        return self._client.chat.completions.create(messages=messages, **params)

    def _cache_path(self, key: str) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / key[:2] / f"{key}.json"

    def _read_cache(self, key: str) -> Reply | None:
        path = self._cache_path(key)
        if path is None or not path.exists():
            return None
        record = json.loads(path.read_text("utf-8"))
        return Reply.from_dict(record["reply"]) if record.get("version") == CACHE_VERSION else None

    def _write_cache(self, key: str, reply: Reply) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"version": CACHE_VERSION, "reply": reply.to_dict()}, ensure_ascii=False
        )
        # 先写临时文件再改名，避免并发读到写了一半的内容
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            handle.write(payload)
            temporary = Path(handle.name)
        temporary.replace(path)
