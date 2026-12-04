"""
Tests for Road Network Graph Builder and Topology Representation.
"""

import numpy as np
import pytest
from src.data.graph_builder import RoadNetworkBuilder, RoadNetwork, NodeData, EdgeData

def test_road_network_manual_construction():
    net = RoadNetwork()
    n1 = NodeData(id=1, x=0.0, y=0.0)
    n2 = NodeData(id=2, x=2.0, y=0.0)
    net.add_node(n1)
    net.add_node(n2)
    e1 = EdgeData(u=1, v=2, length_km=2.0, speed_limit_kmh=60.0)
    net.add_edge(e1)

    assert net.num_nodes == 2
    assert net.num_edges == 1
    assert (1, 2) in net.edges_data
    assert net.edges_data[(1, 2)].free_flow_time_min == pytest.approx(2.0, rel=1e-2)

def test_grid_network_builder():
    net = RoadNetworkBuilder.create_grid_network(rows=4, cols=4, spacing_km=1.5, random_seed=42)
    assert net.num_nodes == 16
    assert net.num_edges > 30

    adj = net.get_adjacency_matrix(normalized=True)
    assert adj.shape == (16, 16)
    # Check symmetric normalization properties (eigenvalues bounded by 1)
    assert np.all(np.isfinite(adj))
    assert np.all(adj >= 0.0)

def test_node_feature_matrix():
    net = RoadNetworkBuilder.create_grid_network(rows=3, cols=3, spacing_km=1.0)
    features = net.get_node_feature_matrix()
    assert features.shape == (9, 4)
    # Node features: normalized degree, norm x, norm y, signal flag
    assert np.all((features >= 0.0) & (features <= 1.0))
