"""结构化症状抽取器只保留题干原文。"""

from mediagent_gnn.llm.client import Reply, ToolCall
from mediagent_gnn.symptom_extract import SymptomExtractor


class FakeClient:
    def __init__(self):
        self.request = None

    def chat(self, messages, *, tools=None, tool_choice=None):
        self.request = {"messages": messages, "tools": tools, "tool_choice": tool_choice}
        return Reply(
            content="",
            reasoning="",
            tool_calls=[
                ToolCall(
                    id="call_0",
                    name="submit_symptoms",
                    arguments={"symptoms": ["发热", " 发热 ", "恶心", "头痛", ""]},
                    raw_arguments='{"symptoms":["发热"," 发热 ","恶心","头痛",""]}',
                )
            ],
            finish_reason="tool_calls",
            usage={"prompt_tokens": 10, "completion_tokens": 5},
            latency_s=0.25,
            cached=True,
        )


def test_extractor_keeps_ordered_unique_verbatim_spans_and_rejects_generation():
    client = FakeClient()
    record = SymptomExtractor(client).extract("患者发热两天，并伴有恶心。")

    assert record.phrases == ("发热", "恶心")
    assert record.rejected == ("头痛",)
    assert record.usage == {"prompt_tokens": 10, "completion_tokens": 5}
    assert record.latency_s == 0.25 and record.cached is True
    assert client.request["messages"][-1]["content"] == "患者发热两天，并伴有恶心。"
    assert client.request["tool_choice"]["function"]["name"] == "submit_symptoms"
