"""评测任务的统一格式：各数据集都转成 Task 交给 Agent。"""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Task:
    """一道评测题。

    task_type 决定提示词、答案的格式和判分方式，目前有 mcq（选择题）和 fact_check（陈述核对）。
    input 是给模型看的内容，gold 是标准答案，meta 是分组统计用的标记。
    """

    id: str
    dataset: str
    task_type: str
    input: dict
    gold: dict
    meta: dict

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, record: dict) -> Task:
        return cls(**record)
