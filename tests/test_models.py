"""
Tests for GNN, LNN, and Hybrid Spatio-Temporal Models.
"""

import numpy as np
import pytest

from src.data.graph_builder import RoadNetworkBuilder
from src.data.traffic_simulator import TrafficSimulator
from src.data.dataset import SpatioTemporalTrafficDataset
from src.models.gnn import SpatialGNNEncoder
from src.models.lnn import ClosedFormContinuousLNN
from src.models.st_gnn_lnn import SpatioTemporalGNNLNN

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

def test_dataset_sequence_generation():
    net = RoadNetworkBuilder.create_grid_network(rows=3, cols=3, spacing_km=2.0)
    sim = TrafficSimulator(net, random_seed=42)
    history = sim.run_simulation(total_steps=18, step_size_min=1.0)

    dataset = SpatioTemporalTrafficDataset(net, history, seq_length=10, forecast_horizon=3)
    X, dt, Y = dataset.create_sequences()

    # Num samples = 18 - (10 + 3) + 1 = 6 samples
    assert X.shape[0] == 6
    assert X.shape[1] == 10  # seq_length
    assert X.shape[2] == 9   # 9 nodes
    assert X.shape[3] == 4   # 4 features
    assert dt.shape == (6, 10)
    assert Y.shape == (6, 3, 9)

@pytest.mark.skipif(not TORCH_AVAILABLE, reason="Requires PyTorch")
def test_torch_gnn_spatial_forward():
    import torch
    encoder = SpatialGNNEncoder(in_features=4, hidden_features=16, out_features=16, num_layers=2)
    x = torch.randn(2, 9, 4) # Batch=2, Nodes=9, Feats=4
    adj = torch.eye(9)
    out = encoder(x, adj)
    assert out.shape == (2, 9, 16)

@pytest.mark.skipif(not TORCH_AVAILABLE, reason="Requires PyTorch")
def test_torch_lnn_continuous_forward():
    import torch
    lnn = ClosedFormContinuousLNN(input_dim=16, hidden_dim=16, num_layers=2)
    x_seq = torch.randn(2, 8, 9, 16) # Batch=2, Seq=8, Nodes=9, Dim=16
    dt_seq = torch.ones(2, 8) * 1.5
    all_h, final_h = lnn(x_seq, dt_seq)
    assert all_h.shape == (2, 8, 9, 16)
    assert final_h.shape == (2, 9, 16)

@pytest.mark.skipif(not TORCH_AVAILABLE, reason="Requires PyTorch")
def test_torch_st_gnn_lnn_hybrid():
    import torch
    model = SpatioTemporalGNNLNN(node_in_dim=4, gnn_hidden_dim=16, lnn_hidden_dim=16, forecast_horizon=3)
    x_seq = torch.randn(1, 6, 9, 4)
    adj = torch.eye(9)
    node_preds, node_h = model(x_seq, adj)
    assert node_preds.shape == (1, 3, 9) # [Batch, Horizon, Nodes]
    assert node_h.shape == (1, 9, 16)
