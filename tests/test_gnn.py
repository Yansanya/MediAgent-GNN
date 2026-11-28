"""GNN 子图编码：核心图的数据结构、参照评测、训练、运行时的排序。不依赖真实数据。"""

from __future__ import annotations

import numpy as np
import pytest
from fakes import write_fake_gnn
from test_kg_index import tiny_graph

from mediagent_gnn.gnn.bench import (
    QuerySet,
    choose_hidden_edges,
    diagnosis_queries,
    evaluate,
    gnn_only,
    gnn_scores,
    graph_without_symptom_edges,
    hidden_queries,
    one_query_per_disease,
    query_matrix,
    ranks_fused,
    ranks_gnn,
    split_diseases,
    twin_groups,
)
from mediagent_gnn.gnn.config import GnnConfig, TrainConfig, load_ablation, parse_overrides
from mediagent_gnn.gnn.data import CoreGraph
from mediagent_gnn.gnn.rank import EMBEDDINGS_FILE, GnnRanker, load_embeddings, save_embeddings
from mediagent_gnn.kg_index import KnowledgeGraph
from mediagent_gnn.task import Task

torch = pytest.importorskip("torch", reason="没有安装依赖组 gnn（torch）")

from mediagent_gnn.gnn.train import positive_mask, sample_training_queries, symptom_diseases, train

D = "Disease:"
S = "Symptom:"
DISEASES = ["百日咳", "肺炎", "急性阑尾炎", "慢性阑尾炎", "阑尾炎", "贫血"]  # 小图谱里有症状的疾病


def unit(*values) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


# ---- 核心图 ----


def test_core_graph_keeps_core_relations_only_and_maps_rows():
    vectors = {D + "百日咳": unit(1, 0), S + "咳嗽": unit(0, 1)}
    core = CoreGraph.build(tiny_graph(), vectors)
    assert core.n == 25  # 13 疾病、7 症状、5 药品；科室不进图
    assert core.types.sum() == 7 + 2 * 5 and len(core.symptom_rows) == 7
    assert core.raw_edge_counts == {"has_symptom": 9, "has_symptom_part": 1, "common_drug": 5}
    assert len(core.edges) == 15
    assert core.summary()["nodes_without_text_vector"] == 23
    assert core.features.shape == (25, 2)
    whooping = core.index[D + "百日咳"]
    assert core.symptoms_of[whooping] == (core.index[S + "发热伴寒战"], core.index[S + "咳嗽"])
    assert core.parts_of[whooping] == (core.index[S + "发烧"],)
    assert core.departments[whooping] == (0,) and core.department_names == ("儿科",)
    assert core.idf[core.index[S + "腹痛"]] == pytest.approx(np.log(2))


def test_config_overrides_and_ablation_list(tmp_path):
    assert parse_overrides(["layers=3", "conv=gcn"], GnnConfig()) == GnnConfig(conv="gcn", layers=3)
    with pytest.raises(ValueError, match="不认识的配置项"):
        parse_overrides(["nonsense=3"], GnnConfig())
    with pytest.raises(ValueError, match="heads"):
        GnnConfig(conv="gat", hidden=250, heads=4).validate()
    with pytest.raises(ValueError, match="conv"):
        GnnConfig(conv="lstm").validate()
    (tmp_path / "gnn.toml").write_text(
        '[model]\nconv = "sage"\n[[ablation]]\nname = "a"\nlayers = 1\nholdout = true\n',
        encoding="utf-8",
    )
    entry = load_ablation(tmp_path / "gnn.toml")[0]
    assert entry.name == "a" and entry.holdout and entry.config == GnnConfig(conv="sage", layers=1)


# ---- 评测 ----


def graph_with_twins() -> KnowledgeGraph:
    """「森林病」和「森林」只差末尾一个字，算同一个病。"""
    nodes = [
        {"id": f"{D}{name}", "type": "Disease", "name": name, "aliases": [], "flags": []}
        for name in ("森林病", "森林", "乙")
    ] + [
        {"id": f"{S}{name}", "type": "Symptom", "name": name, "aliases": [], "flags": []}
        for name in ("a", "b", "c")
    ]
    edges = [
        {"head": f"{D}{disease}", "relation": "has_symptom", "tail": f"{S}{symptom}"}
        for disease, symptom in (("森林病", "a"), ("森林", "a"), ("森林病", "b"), ("乙", "c"))
    ]
    return KnowledgeGraph(nodes, edges, {})


def test_split_is_deterministic_and_keeps_near_identical_names_together():
    core = CoreGraph.build(graph_with_twins(), {})
    split = split_diseases(core, seed=0, shares=(0.34, 0.33, 0.33))
    again = split_diseases(core, seed=0, shares=(0.34, 0.33, 0.33))
    assert all(
        np.array_equal(first, second)
        for first, second in zip((split.train, split.valid, split.test), (again.train, again.valid, again.test))
    )
    buckets = [set(split.train.tolist()), set(split.valid.tolist()), set(split.test.tolist())]
    assert sorted(split.train.tolist() + split.valid.tolist() + split.test.tolist()) == [0, 1, 2]
    twins = {core.index[D + "森林病"], core.index[D + "森林"]}
    assert any(twins <= bucket for bucket in buckets)  # 只差一个字的分在同一份
    assert twin_groups(core)[core.index[D + "森林"]].tolist() == [1, 2]


def test_query_vectors_are_idf_weighted_means_of_symptom_vectors():
    core = CoreGraph.build(tiny_graph(), {})
    embeddings = np.zeros((core.n, 2), dtype=np.float32)
    embeddings[core.index[S + "腹痛"]] = [1.0, 0.0]  # 3 种疾病有它
    embeddings[core.index[S + "咳嗽"]] = [0.0, 1.0]  # 2 种疾病有它
    query = (D + "阑尾炎", (S + "腹痛", S + "咳嗽"))
    vector = query_matrix(core, embeddings, [query])[0]
    expected = np.array([np.log(2), np.log(3)])
    expected = expected / np.linalg.norm(expected)
    assert np.allclose(vector, expected)


def test_gnn_ranks_count_ties_by_column_and_respect_the_candidate_set():
    scores = np.array([[0.9, 0.5, 0.7], [0.5, 0.5, 0.3], [0.2, 0.2, 0.2]])
    columns = lambda *items: [np.array(item) for item in items]
    assert ranks_gnn(scores, columns([0], [1], [1]), None) == [1, 2, 2]  # 并列时列号小的在前
    assert ranks_gnn(scores, columns([1]), None) == [3]
    assert ranks_gnn(scores, columns([0]), columns([[1, 2]])) == [None]  # 不在候选里
    assert ranks_gnn(scores, columns([1]), columns([[1, 2]])) == [2]  # 候选里还有一个分数更高的


def test_fused_order_lets_the_screen_score_decide_and_gnn_break_ties():
    scores = np.array([[0.9, 0.1, 0.0]])
    screen = np.array([[1.0, 1.0, 2.0]])
    assert ranks_fused(scores, screen, [np.array([0])]) == [2]  # 现行打分高的在前面
    assert ranks_fused(scores, screen, [np.array([1])]) == [3]  # 并列的里面 GNN 分数低的在后
    assert ranks_fused(scores, np.zeros((1, 3)), [np.array([2])]) == [3]  # 都没对上时只看 GNN


def test_hidden_edges_leave_every_disease_a_symptom_and_queries_use_them():
    graph = tiny_graph()
    hidden = choose_hidden_edges(graph, frac=0.3, seed=0)
    assert hidden == choose_hidden_edges(graph, frac=0.3, seed=0) and 0 < len(hidden) <= 3
    visible = graph_without_symptom_edges(graph, hidden)
    assert all(visible.symptom_count[disease] >= 1 for disease, _ in hidden)
    assert sum(visible.symptom_count.values()) == sum(graph.symptom_count.values()) - len(hidden)
    left = len(visible.diseases_of[S + "咳嗽"])
    assert visible.idf[S + "咳嗽"] == pytest.approx(
        np.log(sum(1 for count in visible.symptom_count.values() if count) / left)
    )
    sets = {queries.name: queries.queries for queries in hidden_queries(visible, hidden)}
    assert list(sets) == ["hidden-1", "hidden-2", "hidden-3"] and len(sets["hidden-1"]) == len(hidden)
    for name in ("hidden-2", "hidden-3"):
        wanted = int(name[-1])
        for disease, symptoms in sets[name]:
            assert len(symptoms) == wanted
            assert any((disease, symptom) in hidden for symptom in symptoms)  # 里面有被藏起来的症状
            assert set(symptoms) - {s for d, s in hidden if d == disease} <= set(
                visible.out[disease]["has_symptom"]
            )  # 其余是还看得见的症状


def test_diagnosis_queries_keep_questions_whose_answer_is_in_the_graph():
    graph = tiny_graph()
    tasks = [
        Task("a", "medqa_mcq", "mcq", {"question": "患儿咳嗽，发热伴寒战"}, {"answer_key": "A", "answer_text": "百日咳"}, {"question_type": "诊断"}),
        Task("b", "medqa_mcq", "mcq", {"question": "咳嗽"}, {"answer_key": "B", "answer_text": "医院感染报告时限"}, {"question_type": "诊断"}),
        Task("c", "medqa_mcq", "mcq", {"question": "咳嗽"}, {"answer_key": "C", "answer_text": "肺炎"}, {"question_type": "治疗"}),
        Task("d", "medqa_mcq", "mcq", {"question": "没有症状名词"}, {"answer_key": "D", "answer_text": "肺炎"}, {"question_type": "诊断"}),
    ]
    queries, skipped = diagnosis_queries(graph, tasks)
    assert len(queries.queries) == 1
    disease, symptoms = queries.queries[0]
    assert disease == D + "百日咳" and set(symptoms) == {S + "咳嗽", S + "发热伴寒战"}
    assert queries.extra_accept == {D + "百日咳": {D + "百日咳"}}
    assert skipped == {"诊断题": 3, "答案不在图谱里": 1, "题干里没有认出症状": 1}


def test_evaluate_reports_four_rankings_on_the_same_queries():
    graph = tiny_graph()
    core = CoreGraph.build(graph, {})
    embeddings = np.zeros((core.n, 2), dtype=np.float32)
    for entity in (D + "急性阑尾炎", S + "腹痛"):
        embeddings[core.index[entity]] = [1.0, 0.0]
    for entity in (D + "百日咳", S + "咳嗽"):
        embeddings[core.index[entity]] = [0.0, 1.0]
    queries = QuerySet("q", [(D + "急性阑尾炎", (S + "腹痛",)), (D + "百日咳", (S + "咳嗽",))])
    report = evaluate(graph, core, embeddings, queries, twins=twin_groups(core), n_resamples=200)
    methods = ("baseline", "gnn", "gnn_candidates", "fused", "fused_safe")
    assert report["n"] == 2 and set(report) >= {*methods, "diff"}
    for method in methods:
        assert report[method] == {"n": 2, "hit1": 1.0, "hit5": 1.0, "mrr": 1.0}
    assert report["diff"]["fused-hit1"]["n"] == 2 and set(report["diff"]) == {
        f"{method}-{metric}" for method in ("gnn", "fused", "fused_safe") for metric in ("hit1", "hit5")
    }


# ---- 训练 ----


def test_positive_mask_takes_the_true_disease_unless_covered_is_asked():
    core = CoreGraph.build(tiny_graph(), {})
    whooping = core.index[D + "百日咳"]

    def names(**options):
        mask = positive_mask(
            core,
            [whooping],
            [np.array([core.index[S + "咳嗽"]])],
            diseases_of=symptom_diseases(core),
            twins=twin_groups(core),
            **options,
        )
        return [core.ids[core.disease_rows[i]] for i in np.flatnonzero(mask[0])]

    assert names() == [D + "百日咳"]  # 默认只认真实疾病
    assert names(covered=True) == [D + "百日咳", D + "肺炎"]  # 都有这个症状的疾病也算对
    queries = sample_training_queries(np.random.default_rng(0), core, [whooping] * 40)
    assert all(set(query) <= set(core.symptoms_of[whooping]) for query in queries)
    assert {len(query) for query in queries} == {1, 2}  # 百日咳只有两个症状：抽 1 个或全部


def test_training_runs_and_is_reproducible():
    core = CoreGraph.build(tiny_graph(), {D + "百日咳": unit(1, 0, 0)})
    rows = np.array(sorted(core.index[D + name] for name in DISEASES))
    valid = one_query_per_disease(tiny_graph(), [D + name for name in DISEASES])
    config = GnnConfig(conv="gat", layers=1, hidden=8, heads=2, out=4)

    def run_once():
        return train(core, config, TrainConfig(epochs=2, threads=1), rows=rows, valid_queries=valid)

    first, second = run_once(), run_once()
    without_time = [
        {key: value for key, value in entry.items() if key != "seconds"} for entry in first.history
    ]
    assert first.embeddings.shape == (core.n, 4)
    assert np.allclose(np.linalg.norm(first.embeddings, axis=1), 1.0)
    assert first.valid == second.valid
    assert without_time == [
        {key: value for key, value in entry.items() if key != "seconds"} for entry in second.history
    ]
    assert gnn_only(core, first.embeddings, valid[1], twins=twin_groups(core))["n"] == 6
    assert gnn_scores(core, first.embeddings, valid[1]).shape == (6, 13)


@pytest.mark.parametrize("conv", ["gcn", "sage", "gat"])
def test_every_aggregation_builds_an_encoder_of_the_configured_depth(conv):
    from mediagent_gnn.gnn.model import Encoder

    core = CoreGraph.build(tiny_graph(), {})
    model = Encoder(
        GnnConfig(conv=conv, layers=3, hidden=8, heads=2, out=4),
        n_nodes=core.n,
        in_dim=core.features.shape[1],
        n_types=3,
        edge_index=torch.from_numpy(core.edges.T.copy()),
    )
    assert len(model.convs) == 3
    output = model(torch.from_numpy(core.features), torch.from_numpy(core.types))
    assert output.shape == (core.n, 4)
    output.sum().backward()  # 能反向传播


# ---- 运行时 ----


@pytest.fixture
def ranker(tmp_path) -> GnnRanker:
    write_fake_gnn(tmp_path)
    return GnnRanker(tmp_path)


def test_ranker_keeps_the_screen_order_and_appends_inferred_candidates(ranker):
    result = ranker.rank(tiny_graph(), ["肚子疼"], limit=4)
    assert result["symptoms"] == [{"query": "肚子疼", "matched": ["腹痛"], "matched_by": "口语说法"}]
    # 对上的三种疾病分数、症状数都相同，按名称排；推断的两种不占 limit，按 GNN 的相近度排
    assert [(item["disease"], item["matched"]) for item in result["candidates"]] == [
        ("急性阑尾炎", ["腹痛"]),
        ("慢性阑尾炎", ["腹痛"]),
        ("阑尾炎", ["腹痛"]),
        ("肺炎", []),
        ("贫血", []),
    ]
    scores = [item["gnn_score"] for item in result["candidates"]]
    assert scores == [1.0, 0.6, 0.0, 0.8, 0.6]
    assert result["n_matched"] == 3 and "不是诊断" in result["note"]
    short = ranker.rank(tiny_graph(), ["肚子疼"], limit=2)["candidates"]
    assert [item["disease"] for item in short] == ["急性阑尾炎", "慢性阑尾炎", "肺炎", "贫血"]
    nothing = ranker.rank(tiny_graph(), ["医院感染报告时限"])
    assert nothing["candidates"] == [] and nothing["unmatched"] == ["医院感染报告时限"]
    assert "图谱里没有找到" in nothing["note"]


def test_embeddings_round_trip_and_old_files_are_refused(tmp_path):
    path = tmp_path / EMBEDDINGS_FILE
    save_embeddings(path, [D + "甲", S + "乙"], np.eye(2, dtype=np.float32), {"format": 1})
    ids, vectors, meta = load_embeddings(path)
    assert ids == [D + "甲", S + "乙"] and np.array_equal(vectors, np.eye(2)) and meta == {"format": 1}
    save_embeddings(path, ids, np.eye(2, dtype=np.float32), {"format": 0})
    with pytest.raises(ValueError, match="旧格式"):
        load_embeddings(path)
