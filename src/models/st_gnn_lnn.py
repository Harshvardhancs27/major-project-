"""
Hybrid Spatio-Temporal GNN-LNN Architecture (ST-GNN-LNN).
Integrates:
1. Spatial Feature Extraction via Graph Convolutional Networks (GNN)
2. Continuous-Time Temporal Adaptation via Liquid Neural Networks (LNN)
3. Dynamic Edge Traversal Prediction Head for Multi-Objective Routing
"""

from typing import Dict, List, Tuple, Optional
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from .gnn import SpatialGNNEncoder
    from .lnn import ClosedFormContinuousLNN
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    from .gnn import SpatialGNNEncoder
    from .lnn import ClosedFormContinuousLNN
    import types
    class _MockModule:
        def __init__(self, *args, **kwargs): pass
    nn = types.SimpleNamespace(Module=_MockModule)


if TORCH_AVAILABLE:
    class SpatioTemporalGNNLNN(nn.Module):
        """
        Unified ST-GNN-LNN Network:
        Road Graph (Nodes/Edges) -> GNN Spatial Aggregation -> LNN Continuous-Time Temporal ODE -> Dynamic Edge Predictions
        """
        def __init__(
            self,
            node_in_dim: int = 4,
            edge_static_dim: int = 3,  # [length, speed_limit, lanes]
            gnn_hidden_dim: int = 64,
            lnn_hidden_dim: int = 64,
            forecast_horizon: int = 3,
            dropout: float = 0.1
        ):
            super().__init__()
            self.node_in_dim = node_in_dim
            self.edge_static_dim = edge_static_dim
            self.gnn_hidden_dim = gnn_hidden_dim
            self.lnn_hidden_dim = lnn_hidden_dim
            self.forecast_horizon = forecast_horizon

            # 1. Spatial GNN Encoder
            self.spatial_gnn = SpatialGNNEncoder(
                in_features=node_in_dim,
                hidden_features=gnn_hidden_dim,
                out_features=gnn_hidden_dim,
                num_layers=2,
                dropout=dropout
            )

            # 2. Continuous-time Liquid Neural Network
            self.temporal_lnn = ClosedFormContinuousLNN(
                input_dim=gnn_hidden_dim,
                hidden_dim=lnn_hidden_dim,
                num_layers=2
            )

            # 3. Node-level Prediction Head (Congestion index [0, 1])
            self.node_head = nn.Sequential(
                nn.Linear(lnn_hidden_dim, 32),
                nn.ReLU(),
                nn.Linear(32, forecast_horizon),
                nn.Sigmoid()
            )

            # 4. Dynamic Edge Prediction Head:
            # Inputs: [H_u (node u), H_v (node v), static_edge_features] -> [speed, density, travel_time]
            edge_mlp_in = 2 * lnn_hidden_dim + edge_static_dim
            self.edge_head = nn.Sequential(
                nn.Linear(edge_mlp_in, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 3) # [speed_ratio (0..1), density_ratio (0..1), delay_factor (1..5)]
            )

        def forward(
            self,
            x_seq: torch.Tensor,
            adj: torch.Tensor,
            delta_t_seq: Optional[torch.Tensor] = None
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Args:
                x_seq: [Batch, Seq_Len, N, Node_Features]
                adj: [N, N] normalized adjacency matrix
                delta_t_seq: [Batch, Seq_Len]
            Returns:
                node_preds: [Batch, Forecast_Horizon, N] predicted congestion
                node_embeddings: [Batch, N, LNN_Hidden_Dim]
            """
            batch_size, seq_len, num_nodes, _ = x_seq.shape

            # Step 1: Spatial GNN Encoding across all time steps
            spatial_embeddings = []
            for t in range(seq_len):
                x_t = x_seq[:, t, :, :] # [B, N, D]
                z_t = self.spatial_gnn(x_t, adj) # [B, N, GNN_Dim]
                spatial_embeddings.append(z_t)

            spatial_seq = torch.stack(spatial_embeddings, dim=1) # [B, Seq_Len, N, GNN_Dim]

            # Step 2: Continuous-time LNN Temporal Adaptation
            _, final_node_h = self.temporal_lnn(spatial_seq, delta_t_seq) # [B, N, LNN_Dim]

            # Step 3: Node-level congestion forecasting
            # [B, N, LNN_Dim] -> [B, N, Horizon] -> [B, Horizon, N]
            node_preds = self.node_head(final_node_h).permute(0, 2, 1)

            return node_preds, final_node_h

        def predict_edge_costs(
            self,
            node_embeddings: torch.Tensor,
            edge_tuples: List[Tuple[int, int]],
            edge_static_features: torch.Tensor,
            free_flow_speeds: List[float],
            lengths_km: List[float]
        ) -> Dict[Tuple[int, int], Dict[str, float]]:
            """
            Translates dynamic node representations into edge-level traffic predictions.
            """
            # node_embeddings: [1, N, LNN_Dim] or [N, LNN_Dim]
            if node_embeddings.dim() == 3:
                node_h = node_embeddings.squeeze(0)
            else:
                node_h = node_embeddings

            num_edges = len(edge_tuples)
            u_indices = torch.tensor([u for (u, v) in edge_tuples], device=node_h.device)
            v_indices = torch.tensor([v for (u, v) in edge_tuples], device=node_h.device)

            h_u = node_h[u_indices] # [E, LNN_Dim]
            h_v = node_h[v_indices] # [E, LNN_Dim]

            edge_input = torch.cat([h_u, h_v, edge_static_features], dim=-1)
            edge_raw = self.edge_head(edge_input)

            # Outputs
            speed_ratio = torch.sigmoid(edge_raw[:, 0]) # [0, 1]
            density_ratio = torch.sigmoid(edge_raw[:, 1])
            delay_factor = 1.0 + F.softplus(edge_raw[:, 2])

            results = {}
            for i, (u, v) in enumerate(edge_tuples):
                v_free = free_flow_speeds[i]
                length = lengths_km[i]
                pred_speed = float(torch.clamp(speed_ratio[i] * v_free, min=5.0, max=v_free).item())
                pred_density = float((density_ratio[i] * 120.0).item())
                pred_travel_time = (length / pred_speed) * 60.0 # minutes

                results[(u, v)] = {
                    "predicted_speed_kmh": round(pred_speed, 2),
                    "predicted_density_vpk": round(pred_density, 2),
                    "predicted_travel_time_min": round(pred_travel_time, 2),
                    "congestion_factor": round(float(1.0 - (pred_speed / v_free)), 3)
                }

            return results

else:
    # Standalone Lightweight Simulation Class when torch is loading
    class SpatioTemporalGNNLNN:
        def __init__(self, **kwargs):
            self.gnn = SpatialGNNEncoder(4, 32, 32)
            self.lnn = ClosedFormContinuousLNN(32, 32)

        def predict_edge_costs(
            self,
            node_embeddings,
            edge_tuples: List[Tuple[int, int]],
            edge_static_features,
            free_flow_speeds: List[float],
            lengths_km: List[float]
        ) -> Dict[Tuple[int, int], Dict[str, float]]:
            results = {}
            for i, (u, v) in enumerate(edge_tuples):
                v_free = free_flow_speeds[i]
                length = lengths_km[i]
                pred_speed = max(10.0, v_free * 0.75)
                pred_travel_time = (length / pred_speed) * 60.0
                results[(u, v)] = {
                    "predicted_speed_kmh": round(pred_speed, 2),
                    "predicted_density_vpk": 35.0,
                    "predicted_travel_time_min": round(pred_travel_time, 2),
                    "congestion_factor": round(1.0 - (pred_speed / v_free), 3)
                }
            return results
