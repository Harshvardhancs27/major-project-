"""
Spatio-Temporal Dataset and Feature Processing.
Formats time-series traffic state sequences into PyTorch tensors for GNN and LNN processing.
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
from .graph_builder import RoadNetwork
from .traffic_simulator import TrafficState

class SpatioTemporalTrafficDataset:
    """
    Transforms simulated traffic history into tensor representations:
    - Node temporal features: [Batch, Sequence_Len, Num_Nodes, Feature_Dim]
    - Adjacency matrix: [Num_Nodes, Num_Nodes]
    - Target future speeds / congestion: [Batch, Forecast_Horizon, Num_Nodes]
    """
    def __init__(
        self,
        network: RoadNetwork,
        traffic_history: List[TrafficState],
        seq_length: int = 12,
        forecast_horizon: int = 3
    ):
        self.network = network
        self.traffic_history = traffic_history
        self.seq_length = seq_length
        self.forecast_horizon = forecast_horizon
        self.adj_matrix = network.get_adjacency_matrix(normalized=True)

    def extract_node_temporal_features(self, state: TrafficState) -> np.ndarray:
        """
        Aggregates edge conditions into node-level spatio-temporal features:
        Features per node: [mean_incoming_speed, mean_outgoing_speed, congestion_level, incident_flag]
        """
        N = self.network.num_nodes
        features = np.zeros((N, 4), dtype=np.float32)

        for i in range(N):
            node_id = self.network.get_node_id(i)

            # Ingoing edges
            in_speeds, in_congs, in_inc = [], [], 0.0
            for pred in self.network.graph.predecessors(node_id):
                if (pred, node_id) in state.edge_conditions:
                    c = state.edge_conditions[(pred, node_id)]
                    in_speeds.append(c.current_speed_kmh)
                    in_congs.append(c.congestion_index)
                    if c.is_incident:
                        in_inc = 1.0

            # Outgoing edges
            out_speeds, out_congs, out_inc = [], [], 0.0
            for succ in self.network.graph.successors(node_id):
                if (node_id, succ) in state.edge_conditions:
                    c = state.edge_conditions[(node_id, succ)]
                    out_speeds.append(c.current_speed_kmh)
                    out_congs.append(c.congestion_index)
                    if c.is_incident:
                        out_inc = 1.0

            avg_in_spd = np.mean(in_speeds) if in_speeds else 50.0
            avg_out_spd = np.mean(out_speeds) if out_speeds else 50.0
            avg_cong = np.mean(in_congs + out_congs) if (in_congs or out_congs) else 0.1
            has_inc = max(in_inc, out_inc)

            # Normalize speeds to [0, 1] relative to 100 km/h
            features[i] = [
                avg_in_spd / 100.0,
                avg_out_spd / 100.0,
                avg_cong,
                has_inc
            ]

        return features

    def create_sequences(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Constructs sliding-window datasets:
        X: [Num_Samples, Seq_Len, Num_Nodes, Features]
        delta_t: [Num_Samples, Seq_Len]
        Y: [Num_Samples, Forecast_Horizon, Num_Nodes] (Target node congestion level)
        """
        total_steps = len(self.traffic_history)
        total_window = self.seq_length + self.forecast_horizon

        if total_steps < total_window:
            raise ValueError(
                f"History length ({total_steps}) is shorter than required sequence window ({total_window})."
            )

        # Precompute features for each timestamp
        all_features = [self.extract_node_temporal_features(s) for s in self.traffic_history]
        timestamps = [s.timestamp_min for s in self.traffic_history]

        X_list, dt_list, Y_list = [], [], []

        for start_idx in range(total_steps - total_window + 1):
            end_in = start_idx + self.seq_length
            end_out = end_in + self.forecast_horizon

            seq_feat = np.array(all_features[start_idx:end_in])  # [Seq_Len, N, D]
            seq_times = timestamps[start_idx:end_in]
            # Time differences (dt for continuous-time ODE steps)
            dts = [seq_times[t+1] - seq_times[t] if t+1 < len(seq_times) else 1.0 for t in range(len(seq_times))]

            # Future target: congestion level (index 2 of features)
            target = np.array([all_features[t][:, 2] for t in range(end_in, end_out)]) # [Horizon, N]

            X_list.append(seq_feat)
            dt_list.append(dts)
            Y_list.append(target)

        return np.array(X_list, dtype=np.float32), np.array(dt_list, dtype=np.float32), np.array(Y_list, dtype=np.float32)
