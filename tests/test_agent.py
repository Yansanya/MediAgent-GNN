"""Agent 循环：用假客户端检查各个分支。"""

from __future__ import annotations

import json

from fakes import (
    FakeClient,
    call_reply,
    echo_tool,
    make_agent,
    mcq_task,
    text_reply,
)

from mediagent_gnn.agent.core import FORCED_SUBMIT, NUDGE, AgentConfig
from mediagent_gnn.agent.tools import Tool

SYSTEM = "系统提示词"
SUBMIT = ("submit_answer", {"answer": "B", "reasoning": "因为乙"})
ECHO = ("echo", {"text": "hi"})


def test_submits_answer_on_first_call():
    client = FakeClient(call_reply(SUBMIT))
    trajectory = make_agent(client).run(mcq_task(), SYSTEM)
    assert trajectory["answer"] == {"answer": "B", "reasoning": "因为乙"}
    assert trajectory["unsubmitted"] is False
    assert trajectory["error"] is None
    assert trajectory["rejections"] == []
    assert len(client.requests) == 1
    assert client.requests[0]["tool_choice"] == "auto"
    tools = client.requests[0]["tools"]
    assert [tool["function"]["name"] for tool in tools] == ["submit_answer"]


def test_user_message_lists_question_and_options():
    client = FakeClient(call_reply(SUBMIT))
    make_agent(client).run(mcq_task(), SYSTEM)
    messages = client.requests[0]["messages"]
    assert messages[0] == {"role": "system", "content": SYSTEM}
    assert messages[1]["role"] == "user"
    for line in ("测试题干", "A. 甲", "B. 乙", "C. 丙", "D. 丁"):
        assert line in messages[1]["content"]


def test_answer_letter_is_normalized():
    client = FakeClient(call_reply(("submit_answer", {"answer": " b"})))
    trajectory = make_agent(client).run(mcq_task(), SYSTEM)
    assert trajectory["answer"] == {"answer": "B", "reasoning": ""}


def test_knowledge_tool_result_goes_back_to_the_model():
    client = FakeClient(call_reply(ECHO), call_reply(SUBMIT))
    trajectory = make_agent(client, tools=[echo_tool()]).run(mcq_task(), SYSTEM)
    assert trajectory["answer"]["answer"] == "B"
    assert trajectory["tool_calls"] == {"echo": 1}
    assert trajectory["llm_calls"] == 2
    names = [tool["function"]["name"] for tool in client.requests[0]["tools"]]
    assert names == ["submit_answer", "echo"]
    messages = client.requests[1]["messages"]
    assistant = messages[2]
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"][0]["function"]["name"] == "echo"
    assert messages[3] == {"role": "tool", "tool_call_id": "call_1", "content": '{"text": "hi"}'}


def test_nudges_when_the_model_calls_no_tool():
    client = FakeClient(text_reply("让我想想"), call_reply(SUBMIT))
    trajectory = make_agent(client).run(mcq_task(), SYSTEM)
    assert trajectory["answer"]["answer"] == "B"
    messages = client.requests[1]["messages"]
    assert messages[2] == {"role": "assistant", "content": "让我想想"}
    assert messages[3] == {"role": "user", "content": NUDGE}
    assert client.requests[1]["tool_choice"] == "auto"


def test_forces_submit_when_nudges_run_out():
    client = FakeClient(text_reply("一"), text_reply("二"), call_reply(SUBMIT))
    trajectory = make_agent(client).run(mcq_task(), SYSTEM)
    assert trajectory["answer"]["answer"] == "B"
    assert client.requests[1]["tool_choice"] == "auto"
    assert client.requests[2]["tool_choice"] == FORCED_SUBMIT
    assert [step["forced"] for step in trajectory["steps"]] == [False, False, True]


def test_forces_submit_on_the_last_step():
    client = FakeClient(call_reply(ECHO), call_reply(SUBMIT))
    trajectory = make_agent(client, tools=[echo_tool()], max_steps=2).run(mcq_task(), SYSTEM)
    assert client.requests[1]["tool_choice"] == FORCED_SUBMIT
    assert trajectory["answer"]["answer"] == "B"


def test_rejects_invalid_answer_and_asks_again():
    client = FakeClient(call_reply(("submit_answer", {"answer": "E"})), call_reply(SUBMIT))
    trajectory = make_agent(client).run(mcq_task(), SYSTEM)
    assert trajectory["answer"]["answer"] == "B"
    assert trajectory["answer_error"] is None
    assert len(trajectory["rejections"]) == 1
    rejection = client.requests[1]["messages"][3]
    assert rejection["role"] == "tool"
    assert "不合法" in rejection["content"]
    assert client.requests[1]["tool_choice"] == FORCED_SUBMIT


def test_reports_why_the_answer_was_never_accepted():
    client = FakeClient(
        call_reply(("submit_answer", {"answer": "E"})), call_reply(("submit_answer", {}))
    )
    trajectory = make_agent(client).run(mcq_task(), SYSTEM)
    assert trajectory["unsubmitted"] is True
    assert "answer" in trajectory["answer_error"]
    assert len(trajectory["rejections"]) == 2


def test_marks_unsubmitted_when_the_model_never_calls_a_tool():
    client = FakeClient(text_reply("一"), text_reply("二"), text_reply("三"))
    trajectory = make_agent(client).run(mcq_task(), SYSTEM)
    assert trajectory["unsubmitted"] is True
    assert trajectory["answer"] is None
    assert trajectory["answer_error"] is None
    assert [request["tool_choice"] for request in client.requests] == [
        "auto",
        "auto",
        FORCED_SUBMIT,
    ]


def test_records_an_error_instead_of_raising():
    class Broken(FakeClient):
        def chat(self, messages, *, tools=None, tool_choice=None):
            raise RuntimeError("网络断了")

    trajectory = make_agent(Broken()).run(mcq_task(), SYSTEM)
    assert trajectory["error"] == "RuntimeError: 网络断了"
    assert trajectory["unsubmitted"] is True


def test_tool_failure_is_reported_to_the_model():
    def explode(arguments):
        raise ZeroDivisionError("division by zero")

    tool = Tool(name="boom", description="会出错", parameters={"type": "object"}, handler=explode)
    client = FakeClient(call_reply(("boom", {})), call_reply(SUBMIT))
    trajectory = make_agent(client, tools=[tool]).run(mcq_task(), SYSTEM)
    assert trajectory["answer"]["answer"] == "B"
    observation = client.requests[1]["messages"][3]["content"]
    assert "ZeroDivisionError" in observation


def test_calling_an_unknown_tool_is_reported_to_the_model():
    client = FakeClient(call_reply(ECHO), call_reply(SUBMIT))
    trajectory = make_agent(client).run(mcq_task(), SYSTEM)
    assert trajectory["answer"]["answer"] == "B"
    observation = client.requests[1]["messages"][3]["content"]
    assert "没有名为 echo 的工具" in observation


def test_usage_is_summed_over_steps():
    client = FakeClient(call_reply(ECHO), call_reply(SUBMIT))
    trajectory = make_agent(client, tools=[echo_tool()]).run(mcq_task(), SYSTEM)
    assert trajectory["usage"]["prompt_tokens"] == 20
    assert trajectory["usage"]["completion_tokens"] == 10


def test_reflection_can_revise_the_answer():
    client = FakeClient(call_reply(("submit_answer", {"answer": "A"})))
    seen = []

    def reflection(task, draft):
        seen.append(draft)
        return {"note": "改了", "answer": {"answer": "b"}}

    trajectory = make_agent(client, reflection=reflection).run(mcq_task(), SYSTEM)
    assert seen == [{"answer": "A", "reasoning": ""}]
    assert trajectory["answer"] == {"answer": "B", "reasoning": ""}
    assert trajectory["reflection"]["draft"] == {"answer": "A", "reasoning": ""}
    assert trajectory["reflection"]["final"] == {"answer": "B", "reasoning": ""}
    assert trajectory["reflection"]["note"] == "改了"


def test_reflection_with_an_invalid_revision_keeps_the_draft():
    client = FakeClient(call_reply(("submit_answer", {"answer": "A"})))
    reflection = lambda task, draft: {"answer": {"answer": "E"}}
    trajectory = make_agent(client, reflection=reflection).run(mcq_task(), SYSTEM)
    assert trajectory["answer"]["answer"] == "A"
    assert trajectory["reflection"]["final"]["answer"] == "A"


def long_tool() -> Tool:
    return Tool(
        "long",
        "原样返回 text",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        handler=lambda arguments: {"text": arguments["text"]},
    )


def tool_messages(request: dict) -> list[dict]:
    return [message for message in request["messages"] if message["role"] == "tool"]


def test_tool_results_stop_being_sent_once_the_budget_is_used_up():
    long_text = "字" * 500
    client = FakeClient(
        call_reply(("long", {"text": long_text})),
        call_reply(("long", {"text": "短"})),
        call_reply(SUBMIT),
    )
    trajectory = make_agent(client, tools=[long_tool()], tool_char_limit=300).run(
        mcq_task(), SYSTEM
    )

    # 第一次返回超过上限：没有发给模型，但轨迹里是完整的
    first = trajectory["steps"][0]["tool_results"][0]
    assert first["result"] == {"text": long_text} and first["withheld"] is True
    withheld = tool_messages(client.requests[1])[0]["content"]
    assert "已经够多了" in withheld and "字字字" not in withheld
    # 第二次很短，照常发送
    sent = tool_messages(client.requests[2])[1]["content"]
    assert json.loads(sent) == {"text": "短"}
    assert trajectory["tool_chars"] == len(sent)
    assert trajectory["tool_results_withheld"] == 1
    assert trajectory["answer"]["answer"] == "B"


def test_budget_is_shared_within_a_task():
    client = FakeClient(
        call_reply(("long", {"text": "甲" * 100})),
        call_reply(("long", {"text": "乙" * 200})),
        call_reply(SUBMIT),
    )
    trajectory = make_agent(client, tools=[long_tool()], tool_char_limit=300).run(
        mcq_task(), SYSTEM
    )
    # 第一次用了 111 个字符，剩下的不够发第二次
    assert trajectory["tool_chars"] == len(json.dumps({"text": "甲" * 100}, ensure_ascii=False))
    assert trajectory["tool_results_withheld"] == 1


def test_no_budget_means_no_limit():
    client = FakeClient(call_reply(("long", {"text": "字" * 5000})), call_reply(SUBMIT))
    trajectory = make_agent(client, tools=[long_tool()], tool_char_limit=0).run(mcq_task(), SYSTEM)
    assert trajectory["tool_chars"] > 5000 and trajectory["tool_results_withheld"] == 0
    assert AgentConfig().tool_char_limit == 12_000


def test_calls_after_a_rejected_answer_get_a_reply():
    client = FakeClient(call_reply(("submit_answer", {"answer": "Z"}), ECHO), call_reply(SUBMIT))
    trajectory = make_agent(client, tools=[echo_tool()]).run(mcq_task(), SYSTEM)

    replies = tool_messages(client.requests[1])
    assert len(replies) == 2  # 被驳回的提交和被跳过的 echo 各有一条
    assert "不合法" in replies[0]["content"]
    assert "答案需要先修正" in replies[1]["content"] and replies[1]["tool_call_id"] == "call_2"
    assert trajectory["steps"][0]["tool_results"][1]["skipped"] is True  # echo 没有执行
    assert trajectory["tool_calls"] == {"echo": 1}
    assert client.requests[1]["tool_choice"] == FORCED_SUBMIT
