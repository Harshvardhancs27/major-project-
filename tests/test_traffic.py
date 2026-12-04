"""
Tests for Spatio-Temporal Traffic Simulation Engine.
"""

import pytest
from src.data.graph_builder import RoadNetworkBuilder
from src.data.traffic_simulator import TrafficSimulator

def test_traffic_simulation_step():
    net = RoadNetworkBuilder.create_grid_network(rows=3, cols=3, spacing_km=2.0)
    sim = TrafficSimulator(net, random_seed=42)

    initial_time = sim.current_time_min
    state1 = sim.step(delta_t_min=2.0)

    assert sim.current_time_min == initial_time + 2.0
    assert len(state1.edge_conditions) == net.num_edges

    for edge_key, cond in state1.edge_conditions.items():
        assert cond.current_speed_kmh > 0.0
        assert cond.density_vpk >= 0.0
        assert 0.0 <= cond.congestion_index <= 1.0

def test_incident_injection_and_spillback():
    net = RoadNetworkBuilder.create_grid_network(rows=4, cols=4, spacing_km=2.0)
    sim = TrafficSimulator(net, random_seed=42)

    edge_key = list(net.edges_data.keys())[0]
    u, v = edge_key

    # Base speed before incident
    base_cond = sim.step(1.0).edge_conditions[(u, v)]

    # Inject severe accident
    sim.inject_incident(u, v, severity=0.85, duration_min=30.0)
    assert (u, v) in sim.active_incidents

    # Step simulation forward
    post_cond = sim.step(1.0).edge_conditions[(u, v)]

    # Speed should drop significantly and congestion index should spike
    assert post_cond.current_speed_kmh < base_cond.current_speed_kmh
    assert post_cond.congestion_index > base_cond.congestion_index
    assert post_cond.is_incident is True
