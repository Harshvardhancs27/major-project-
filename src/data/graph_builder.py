"""
Road network graph builder and topological feature extractor.
Represents intersections as nodes and road segments as directed edges.
"""

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
import networkx as nx
import numpy as np

@dataclass
class NodeData:
    id: int
    x: float
    y: float
    node_type: str = "intersection"  # intersection, highway_exit, round_about
    has_signal: bool = True
    elevation: float = 0.0

@dataclass
class EdgeData:
    u: int
    v: int
    length_km: float
    speed_limit_kmh: float
    lanes: int = 2
    capacity_vph: float = 2400.0
    free_flow_time_min: float = 0.0
    road_type: str = "arterial"  # highway, arterial, collector, local

    def __post_init__(self):
        if self.free_flow_time_min <= 0:
            self.free_flow_time_min = (self.length_km / max(self.speed_limit_kmh, 1e-5)) * 60.0

class RoadNetwork:
    """
    In-memory representation of the road network graph.
    Provides matrix conversion for GNN layers and graph traversal for routing.
    """
    def __init__(self):
        self.graph = nx.DiGraph()
        self.nodes_data: Dict[int, NodeData] = {}
        self.edges_data: Dict[Tuple[int, int], EdgeData] = {}
        self._node_id_to_idx: Dict[int, int] = {}
        self._idx_to_node_id: Dict[int, int] = {}

    @property
    def num_nodes(self) -> int:
        return len(self.nodes_data)

    @property
    def num_edges(self) -> int:
        return len(self.edges_data)

    def add_node(self, node: NodeData):
        self.nodes_data[node.id] = node
        self.graph.add_node(
            node.id,
            x=node.x,
            y=node.y,
            node_type=node.node_type,
            has_signal=node.has_signal,
            elevation=node.elevation
        )
        self._rebuild_indices()

    def add_edge(self, edge: EdgeData):
        self.edges_data[(edge.u, edge.v)] = edge
        self.graph.add_edge(
            edge.u,
            edge.v,
            length_km=edge.length_km,
            speed_limit_kmh=edge.speed_limit_kmh,
            lanes=edge.lanes,
            capacity_vph=edge.capacity_vph,
            free_flow_time_min=edge.free_flow_time_min,
            road_type=edge.road_type,
            weight=edge.free_flow_time_min  # Default weight
        )

    def _rebuild_indices(self):
        sorted_ids = sorted(self.nodes_data.keys())
        self._node_id_to_idx = {nid: idx for idx, nid in enumerate(sorted_ids)}
        self._idx_to_node_id = {idx: nid for idx, nid in enumerate(sorted_ids)}

    def get_node_index(self, node_id: int) -> int:
        return self._node_id_to_idx[node_id]

    def get_node_id(self, idx: int) -> int:
        return self._idx_to_node_id[idx]

    def get_adjacency_matrix(self, normalized: bool = True) -> np.ndarray:
        """
        Computes the graph adjacency matrix A.
        If normalized, returns symmetric normalized Laplacian: D^(-1/2) * (A + I) * D^(-1/2)
        """
        N = self.num_nodes
        A = np.zeros((N, N), dtype=np.float32)

        for (u, v) in self.edges_data.keys():
            i = self.get_node_index(u)
            j = self.get_node_index(v)
            A[i, j] = 1.0

        if not normalized:
            return A

        # Add self-loops: A_tilde = A + I
        A_tilde = A + np.eye(N, dtype=np.float32)
        # Degree vector
        degree = np.sum(A_tilde, axis=1)
        # D^(-1/2)
        d_inv_sqrt = np.power(degree, -0.5, where=degree > 0)
        d_inv_sqrt[degree == 0] = 0.0
        D_inv_sqrt = np.diag(d_inv_sqrt)

        # Symmetric normalization for GCN
        norm_adj = D_inv_sqrt @ A_tilde @ D_inv_sqrt
        return norm_adj.astype(np.float32)

    def get_node_feature_matrix(self) -> np.ndarray:
        """
        Extracts static node feature matrix [N, D_node]:
        Features: [normalized_degree, norm_x, norm_y, has_signal]
        """
        N = self.num_nodes
        features = np.zeros((N, 4), dtype=np.float32)

        all_x = [n.x for n in self.nodes_data.values()]
        all_y = [n.y for n in self.nodes_data.values()]
        min_x, max_x = min(all_x), max(all_x) if max(all_x) > min(all_x) else min(all_x) + 1.0
        min_y, max_y = min(all_y), max(all_y) if max(all_y) > min(all_y) else min(all_y) + 1.0

        for nid, node in self.nodes_data.items():
            idx = self.get_node_index(nid)
            deg = self.graph.degree(nid)
            norm_deg = min(1.0, deg / max(1.0, float(2 * (N - 1))))
            norm_x = (node.x - min_x) / (max_x - min_x)
            norm_y = (node.y - min_y) / (max_y - min_y)
            signal_flag = 1.0 if node.has_signal else 0.0

            features[idx] = [norm_deg, norm_x, norm_y, signal_flag]

        return features

    def to_dict(self) -> Dict[str, Any]:
        """Serializes network to dictionary for JSON/API visualization."""
        nodes = []
        for nid, n in self.nodes_data.items():
            nodes.append({
                "id": n.id,
                "x": n.x,
                "y": n.y,
                "node_type": n.node_type,
                "has_signal": n.has_signal
            })
        edges = []
        for (u, v), e in self.edges_data.items():
            edges.append({
                "u": e.u,
                "v": e.v,
                "length_km": round(e.length_km, 2),
                "speed_limit_kmh": e.speed_limit_kmh,
                "lanes": e.lanes,
                "capacity_vph": e.capacity_vph,
                "free_flow_time_min": round(e.free_flow_time_min, 2),
                "road_type": e.road_type
            })
        return {"nodes": nodes, "edges": edges}


class RoadNetworkBuilder:
    """Factory to generate structured road network graphs."""

    @staticmethod
    def create_grid_network(
        rows: int = 5,
        cols: int = 5,
        spacing_km: float = 2.0,
        random_seed: int = 42
    ) -> RoadNetwork:
        """
        Creates an interconnected grid road network resembling an urban downtown
        with major arterial corridors and collector roads.
        """
        random.seed(random_seed)
        np.random.seed(random_seed)
        network = RoadNetwork()

        # Create Nodes (Intersections)
        node_id = 0
        grid = {}
        for r in range(rows):
            for c in range(cols):
                # Add slight realistic coordinate jitter
                jitter_x = (random.random() - 0.5) * 0.2 * spacing_km
                jitter_y = (random.random() - 0.5) * 0.2 * spacing_km
                x = c * spacing_km + jitter_x
                y = r * spacing_km + jitter_y

                # Major intersections have signals
                has_signal = (r % 2 == 0 or c % 2 == 0)
                node = NodeData(
                    id=node_id,
                    x=round(x, 3),
                    y=round(y, 3),
                    node_type="signalized" if has_signal else "priority",
                    has_signal=has_signal
                )
                network.add_node(node)
                grid[(r, c)] = node_id
                node_id += 1

        # Create Directed Edges (Road Segments)
        for r in range(rows):
            for c in range(cols):
                u = grid[(r, c)]
                u_node = network.nodes_data[u]

                # Neighbors: Right, Left, Up, Down
                neighbors = []
                if c + 1 < cols:
                    neighbors.append((grid[(r, c + 1)], True))   # Horizontal
                if c - 1 >= 0:
                    neighbors.append((grid[(r, c - 1)], True))
                if r + 1 < rows:
                    neighbors.append((grid[(r + 1, c)], False))  # Vertical
                if r - 1 >= 0:
                    neighbors.append((grid[(r - 1, c)], False))

                # Also add a few diagonal ring-road / bypass links
                if r + 1 < rows and c + 1 < cols and (r + c) % 3 == 0:
                    neighbors.append((grid[(r + 1, c + 1)], False))

                for v, is_horizontal in neighbors:
                    v_node = network.nodes_data[v]
                    dist_km = math.hypot(v_node.x - u_node.x, v_node.y - u_node.y)

                    # Determine road hierarchy
                    is_arterial = (r == rows // 2 or c == cols // 2)
                    if is_arterial:
                        speed_limit = 65.0
                        lanes = 3
                        capacity = 3600.0
                        road_type = "arterial"
                    else:
                        speed_limit = 45.0
                        lanes = 2
                        capacity = 2200.0
                        road_type = "collector"

                    edge = EdgeData(
                        u=u,
                        v=v,
                        length_km=dist_km,
                        speed_limit_kmh=speed_limit,
                        lanes=lanes,
                        capacity_vph=capacity,
                        road_type=road_type
                    )
                    network.add_edge(edge)

        return network
