"""
Tests for Dynamic Multi-Objective Cost Engine and Dynamic Router.
"""

import pytest
from src.data.graph_builder import RoadNetworkBuilder
from src.data.traffic_simulator import TrafficSimulator
from src.routing.cost_function import MultiObjectiveCostEngine, CostFunctionWeights
from src.routing.dynamic_router import DynamicRouter

def test_multi_objective_cost_calculation():
    engine = MultiObjectiveCostEngine()
    cost = engine.calculate_edge_cost(
        u=0, v=1,
        distance_km=3.0,
        current_speed_kmh=60.0,
        density_vpk=20.0,
        congestion_index=0.1
    )

    assert cost.travel_time_min == pytest.approx(3.0, rel=1e-2)
    assert cost.fuel_consumption_liters > 0.0
    assert cost.co2_emissions_kg > 0.0
    assert cost.composite_cost > 0.0

def test_fuel_consumption_penalizes_congestion():
    engine = MultiObjectiveCostEngine()
    fuel_free, _ = engine.estimate_fuel_consumption(distance_km=5.0, speed_kmh=60.0, congestion_index=0.0)
    fuel_jam, _ = engine.estimate_fuel_consumption(distance_km=5.0, speed_kmh=12.0, congestion_index=0.85)

    # Severe congestion must consume substantially more fuel
    assert fuel_jam > fuel_free * 1.5

def test_dynamic_router_find_route():
    net = RoadNetworkBuilder.create_grid_network(rows=4, cols=4, spacing_km=2.0)
    sim = TrafficSimulator(net, random_seed=42)
    router = DynamicRouter(net)

    costs = router._extract_current_edge_costs(sim)
    for algo in ("aco", "pso", "ga", "tabu"):
        route = router.find_route(0, 15, costs, algorithm=algo)
        assert route is not None, f"Expected route for {algo}"
        assert route.path[0] == 0
        assert route.path[-1] == 15
        assert route.total_time_min > 0.0
        assert route.total_fuel_liters > 0.0

    with pytest.raises(ValueError):
        router.find_route(0, 15, costs, algorithm="dijkstra")

    with pytest.raises(ValueError):
        router.find_route(0, 15, costs, algorithm="astar")

def test_algorithm_comparison_benchmark():
    from src.simulation.simulator import SimulationBenchmarkEngine
    net = RoadNetworkBuilder.create_grid_network(rows=4, cols=4, spacing_km=2.0)
    engine = SimulationBenchmarkEngine(net)
    results = engine.compare_routing_algorithms(origin=0, destination=15)
    assert len(results) == 4
    returned_algos = {r["algorithm"] for r in results}
    assert returned_algos == {"aco", "pso", "ga", "tabu"}

def test_adaptive_rerouting_simulation():
    net = RoadNetworkBuilder.create_grid_network(rows=4, cols=4, spacing_km=2.0)
    sim = TrafficSimulator(net, random_seed=42)
    router = DynamicRouter(net, recalc_threshold=0.25)

    # Run trip from node 0 to node 15
    res_static = router.simulate_adaptive_trip(0, 15, sim, adaptive=False)
    assert res_static.executed_path[0] == 0
    assert res_static.executed_path[-1] == 15
    assert len(res_static.reroute_events) == 0
