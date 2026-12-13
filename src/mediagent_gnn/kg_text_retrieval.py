"""Read-only BM25 over the KG's disease descriptions for raw symptom phrases."""

from __future__ import annotations

import math
from collections import Counter, defaultdict


def bigrams(text: str) -> list[str]:
    clean = "".join(
        char for char in text.lower()
        if "\u4e00" <= char <= "\u9fff" or char.isascii() and char.isalnum()
    )
    return [clean[index:index + 2] for index in range(len(clean) - 1)]


class DiseaseTextRetriever:
    """Use the same fixed BM25 formula and fields as the frozen MedQA comparison."""

    def __init__(self, graph) -> None:
        self.names = {}
        self.lengths = {}
        self.postings = defaultdict(list)
        for entity, node in graph.nodes.items():
            if node["type"] != "Disease":
                continue
            self.names[entity] = node["name"]
            description = str((node.get("attrs") or {}).get("desc") or "")
            counts = Counter(bigrams(description))
            self.lengths[entity] = sum(counts.values())
            for term, freq in counts.items():
                self.postings[term].append((entity, freq))
        self.n = len(self.names)
        self.avg_length = sum(self.lengths.values()) / self.n

    def candidates(self, phrases: list[str], *, exclude: set[str], limit: int = 2) -> list[dict]:
        scores = defaultdict(float)
        query = " ".join(phrases)
        for term, query_freq in Counter(bigrams(query)).items():
            hits = self.postings.get(term, ())
            idf = math.log(1 + (self.n - len(hits) + .5) / (len(hits) + .5))
            for disease, freq in hits:
                norm = freq + 1.2 * (.25 + .75 * self.lengths[disease] / self.avg_length)
                scores[disease] += query_freq * idf * freq * 2.2 / norm
        ordered = sorted(scores, key=lambda disease: (-scores[disease], disease))
        kept = [disease for disease in ordered if self.names[disease] not in exclude][:limit]
        return [
            {"disease": self.names[disease], "source": "疾病描述文字相似",
             "note": "文本候选；图谱没有据此确认疾病与输入症状有直接关系"}
            for disease in kept
        ]
