import networkx as nx
import numpy as np
import pytest

from karateclub.graph_embedding import FeatherGraph


@pytest.mark.parametrize("weighted", [False, True])
def test_feather_graph_normalizes_self_loops(weighted):
    graph = nx.Graph()
    graph.add_edges_from([(0, 0), (1, 1), (2, 2), (0, 1)])
    if weighted:
        for edge, weight in zip([(0, 0), (1, 1), (2, 2), (0, 1)], [2, 4, 1, 3]):
            graph.edges[edge]["weight"] = weight
        transition = np.array([[2 / 5, 3 / 5, 0], [3 / 7, 4 / 7, 0], [0, 0, 1]])
    else:
        transition = np.array([[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1]])

    model = FeatherGraph(order=3, eval_points=4)
    model.fit([graph])
    normalized = model._get_normalized_adjacency(graph).toarray()
    np.testing.assert_allclose(normalized, transition)
    np.testing.assert_allclose(normalized.sum(axis=1), 1)

    degree = dict(graph.degree(weight="weight" if weighted else None))
    features = np.column_stack(
        ([np.log1p(degree[i]) for i in range(3)], [nx.clustering(graph, i) for i in range(3)])
    )
    theta = np.linspace(0.01, model.theta_max, model.eval_points)
    angles = (features[:, :, None] * theta).reshape(3, -1)
    characteristic = np.concatenate([np.cos(angles), np.sin(angles)], axis=1)
    expected = np.concatenate(
        [np.linalg.matrix_power(transition, k) @ characteristic for k in range(1, model.order + 1)],
        axis=1,
    ).mean(axis=0)
    np.testing.assert_allclose(model.get_embedding()[0], expected)
    np.testing.assert_allclose(model.infer([graph])[0], expected)


def test_feather_graph_preserves_zero_weight_row():
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 0, 0.0), (1, 1, 1.0)])
    model = FeatherGraph(order=2, eval_points=3)
    model.fit([graph])
    np.testing.assert_allclose(
        model._get_normalized_adjacency(graph).toarray(), [[0, 0], [0, 1]]
    )
    assert np.isfinite(model.get_embedding()).all()


def test_feather_graph_normalizes_inserted_self_loop():
    graph = nx.empty_graph(1)
    model = FeatherGraph(order=3, eval_points=4)
    with pytest.warns(UserWarning, match="self-loop"):
        model.fit([graph])
    assert graph.number_of_edges() == 0
    expected = np.concatenate([
        np.cos(np.log(3) * np.linspace(0.01, model.theta_max, model.eval_points)),
        np.ones(model.eval_points),
        np.sin(np.log(3) * np.linspace(0.01, model.theta_max, model.eval_points)),
        np.zeros(model.eval_points),
    ])
    np.testing.assert_allclose(model.get_embedding()[0], np.tile(expected, model.order))
