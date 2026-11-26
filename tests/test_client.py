"""LLM 后端封装：用替身代替真实请求，检查解析、缓存和并发上限。不联网。"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from openai.types.chat import ChatCompletion

from mediagent_gnn.config import ModelConfig
from mediagent_gnn.llm.client import LLMClient, cache_key


def completion(content="你好", reasoning="想一想", calls=None) -> ChatCompletion:
    """按接口的返回格式造一个响应对象。"""
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    if calls:
        message["tool_calls"] = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
            for call_id, name, args in calls
        ]
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 7,
            "total_tokens": 19,
            "completion_tokens_details": {"reasoning_tokens": 4},
            "prompt_tokens_details": {"cached_tokens": 2},
        },
    }
    return ChatCompletion.model_validate(payload)


class Transport:
    """替身：记下请求参数，按顺序返回预设的响应。"""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, messages, params):
        self.requests.append((messages, params))
        return self.responses.pop(0)


def make_client(tmp_path, **options):
    config = ModelConfig(
        name="test",
        base_url="https://example.invalid/v1",
        model="test-model",
        api_key="secret-key",
        **options,
    )
    return LLMClient(config, cache_dir=tmp_path / "cache")


HELLO = [{"role": "user", "content": "你好"}]


def test_parses_content_reasoning_and_usage(tmp_path):
    client = make_client(tmp_path)
    transport = Transport(completion())
    client._request = transport
    reply = client.chat(HELLO)
    assert reply.content == "你好"
    assert reply.reasoning == "想一想"
    assert reply.tool_calls == []
    assert reply.finish_reason == "stop"
    assert reply.usage == {
        "prompt_tokens": 12,
        "completion_tokens": 7,
        "reasoning_tokens": 4,
        "cached_prompt_tokens": 2,
    }
    assert reply.cached is False


def test_reads_the_reasoning_field_named_by_other_providers(tmp_path):
    client = make_client(tmp_path)
    response = completion(reasoning=None).model_dump()
    response["choices"][0]["message"]["reasoning_content"] = "另一种字段名"
    client._request = Transport(ChatCompletion.model_validate(response))
    assert client.chat(HELLO).reasoning == "另一种字段名"


def test_parses_tool_calls(tmp_path):
    client = make_client(tmp_path)
    calls = [("call_9", "kg_lookup", {"entity": "哮喘"}), ("call_10", "echo", None)]
    client._request = Transport(completion(content="", reasoning=None, calls=calls))
    reply = client.chat(HELLO, tools=[{"type": "function", "function": {}}], tool_choice="auto")
    assert [(call.id, call.name, call.arguments) for call in reply.tool_calls] == [
        ("call_9", "kg_lookup", {"entity": "哮喘"}),
        ("call_10", "echo", {}),
    ]
    message = reply.assistant_message()
    assert message["role"] == "assistant"
    assert "content" not in message
    assert message["tool_calls"][0] == {
        "id": "call_9",
        "type": "function",
        "function": {"name": "kg_lookup", "arguments": '{"entity": "哮喘"}'},
    }


def test_identical_requests_are_served_from_cache(tmp_path):
    client = make_client(tmp_path)
    transport = Transport(completion(), completion("第二次"))
    client._request = transport
    first = client.chat(HELLO)
    second = client.chat(HELLO)
    assert len(transport.requests) == 1
    assert first.cached is False
    assert second.cached is True
    assert second.content == "你好"


def test_a_different_request_is_sent_again(tmp_path):
    client = make_client(tmp_path)
    transport = Transport(completion("一"), completion("二"))
    client._request = transport
    assert client.chat(HELLO).content == "一"
    assert client.chat([{"role": "user", "content": "再见"}]).content == "二"
    assert len(transport.requests) == 2


def test_cache_is_shared_by_clients_of_the_same_directory(tmp_path):
    first = make_client(tmp_path)
    transport = Transport(completion())
    first._request = transport
    first.chat(HELLO)
    second = make_client(tmp_path)
    second._request = Transport(completion("不应该被用到"))
    assert second.chat(HELLO).cached is True


def test_sends_only_the_configured_parameters(tmp_path):
    client = make_client(
        tmp_path, temperature=0.0, max_tokens=100, seed=7, extra_body={"thinking": False}
    )
    transport = Transport(completion())
    client._request = transport
    tools = [{"type": "function", "function": {"name": "submit_answer"}}]
    client.chat(HELLO, tools=tools, tool_choice="auto")
    assert transport.requests[0][1] == {
        "model": "test-model",
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 100,
        "seed": 7,
        "extra_body": {"thinking": False},
    }
    bare = make_client(tmp_path / "bare", temperature=None, max_tokens=None, seed=None)
    transport = Transport(completion())
    bare._request = transport
    bare.chat(HELLO)
    assert transport.requests[0][1] == {"model": "test-model"}


def test_cache_key_covers_everything_that_can_change_the_reply():
    base = cache_key("https://a", HELLO, {"model": "m"})
    assert cache_key("https://b", HELLO, {"model": "m"}) != base
    assert cache_key("https://a", [{"role": "user", "content": "再见"}], {"model": "m"}) != base
    assert cache_key("https://a", HELLO, {"model": "m", "temperature": 0}) != base


def test_concurrency_is_limited(tmp_path):
    client = make_client(tmp_path, max_concurrency=2)
    state = {"active": 0, "peak": 0}
    lock = threading.Lock()

    def transport(messages, params):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.05)
        with lock:
            state["active"] -= 1
        return completion(content="好")

    client._request = transport
    with ThreadPoolExecutor(max_workers=6) as pool:
        requests = [[{"role": "user", "content": f"问题 {i}"}] for i in range(6)]
        list(pool.map(client.chat, requests))
    assert state["peak"] == 2


def test_api_key_is_not_shown_in_repr_or_public_dict():
    config = ModelConfig(name="test", base_url="https://x", model="m", api_key="secret-key")
    assert "secret-key" not in repr(config)
    assert "secret-key" not in json.dumps(config.public_dict())
