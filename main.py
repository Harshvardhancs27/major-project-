"""
Main Entrypoint for Dynamic Vehicle Route Optimization (GNN & LNN)
GLA University - Final Year Major Project (Group 317)
Topic: Dynamic Vehicle Route Optimization using Graph Neural Networks (GNN) and Liquid Neural Networks (LNN)
"""

import argparse
import sys
import uvicorn

from src.data.graph_builder import RoadNetworkBuilder
from src.data.traffic_simulator import TrafficSimulator
from src.routing.cost_function import MultiObjectiveCostEngine, CostFunctionWeights
from src.routing.dynamic_router import DynamicRouter
from src.simulation.simulator import SimulationBenchmarkEngine
from src.api.server import app

def run_demo():
    print("=" * 80)
    print("  DYNAMIC VEHICLE ROUTE OPTIMIZATION USING GNN AND LNN")
    print("  GLA University | B.Tech (CSE) 2025-26 | Group No. 317")
    print("  Supervisor: Mr. Gurpreet Singh")
    print("=" * 80)

    # 1. Road Network Construction
    print("\n[Phase 1] Building Road Network Graph...")
    network = RoadNetworkBuilder.create_grid_network(rows=5, cols=5, spacing_km=2.0)
    print(f" -> Constructed Graph: {network.num_nodes} Intersections (Nodes), {network.num_edges} Directed Links (Edges)")
    adj = network.get_adjacency_matrix(normalized=True)
    print(f" -> Normalized Graph Laplacian Adjacency Shape: {adj.shape}")

    # 2. Spatio-Temporal Traffic Simulation
    print("\n[Phase 2] Simulating Continuous-Time Traffic Dynamics...")
    sim = TrafficSimulator(network, random_seed=42)
    sim.run_simulation(total_steps=10, step_size_min=1.0)
    print(f" -> Generated continuous traffic flow states across {network.num_edges} edges.")

    # 3. Dynamic Multi-Objective Cost Engine
    print("\n[Phase 3] Initializing Multi-Objective Cost Engine...")
    weights = CostFunctionWeights(w_time=0.40, w_distance=0.15, w_density=0.25, w_fuel=0.20)
    cost_engine = MultiObjectiveCostEngine(weights)
    router = DynamicRouter(network, cost_engine)
    print(" -> Objectives: Travel Time (40%), Distance (15%), Congestion Density (25%), Fuel Efficiency (20%)")

    # 4. Comparative Trip Simulation with Unexpected Incident
    origin, destination = 0, 24
    print(f"\n[Phase 4] Swarm Intelligence Route Planning: Origin Node {origin} -> Destination Node {destination}")
    
    # Check initial path using Ant Colony Optimization
    initial_costs = router._extract_current_edge_costs(sim)
    planned_route = router.find_route(origin, destination, initial_costs, algorithm="aco")
    print(f" -> Initial Planned Route via Ant Colony Optimization (ACO Swarm): {planned_route.path}")
    
    # Identify a downstream edge midway through the trip
    mid_idx = max(1, len(planned_route.path) // 2)
    accident_edge = (planned_route.path[mid_idx], planned_route.path[mid_idx + 1])
    print(f" -> Scenario: Severe Accident will strike at Step 2 on link {accident_edge[0]} -> {accident_edge[1]}")

    # 5. Comparative Trip Simulation
    print("\n[Phase 5] Executing Comparative Trip Simulation (Static vs Swarm-Adaptive ACO)...")
    # Static Baseline
    sim_static = TrafficSimulator(network, random_seed=42)
    static_res = router.simulate_adaptive_trip(
        origin, destination, sim_static,
        adaptive=False,
        incident_trigger_step=2,
        incident_edge=None,
        incident_severity=0.92,
        algorithm="aco"
    )

    # ST-GNN-LNN Dynamic Routing powered by Ant Colony Optimization (ACO)
    sim_dyn = TrafficSimulator(network, random_seed=42)
    dyn_res = router.simulate_adaptive_trip(
        origin, destination, sim_dyn,
        adaptive=True,
        incident_trigger_step=2,
        incident_edge=None,
        incident_severity=0.92,
        algorithm="aco"
    )

    print("\n" + "-" * 78)
    print(f"{'Performance Metric':<28} | {'Static Baseline':<18} | {'ST-GNN-LNN (Adaptive ACO Swarm)':<26}")
    print("-" * 78)
    print(f"{'Executed Path':<28} | {str(static_res.executed_path):<18} | {str(dyn_res.executed_path):<26}")
    print(f"{'Total Travel Time (min)':<28} | {static_res.total_travel_time_min:<18.2f} | {dyn_res.total_travel_time_min:<26.2f}")
    print(f"{'Total Distance (km)':<28} | {static_res.total_distance_km:<18.2f} | {dyn_res.total_distance_km:<26.2f}")
    print(f"{'Fuel Consumed (Liters)':<28} | {static_res.total_fuel_liters:<18.4f} | {dyn_res.total_fuel_liters:<26.4f}")
    print(f"{'CO2 Emissions (kg)':<28} | {static_res.total_co2_kg:<18.4f} | {dyn_res.total_co2_kg:<26.4f}")
    print(f"{'Reroute Triggers':<28} | {'0 (Rigid)':<18} | {len(dyn_res.reroute_events):<26}")
    print("-" * 78)

    time_saved = static_res.total_travel_time_min - dyn_res.total_travel_time_min
    time_saved_pct = (time_saved / max(0.1, static_res.total_travel_time_min)) * 100.0
    fuel_saved = static_res.total_fuel_liters - dyn_res.total_fuel_liters

    print(f"\n[Summary] ST-GNN-LNN Adaptive Routing Results:")
    print(f" -> Time Saved: {time_saved:.2f} mins ({time_saved_pct:.1f}% reduction)")
    print(f" -> Fuel Saved: {fuel_saved:.4f} Liters")
    if dyn_res.reroute_events:
        for r in dyn_res.reroute_events:
            print(f" -> Continuous-Time Reroute Event at Node {r.at_node}: {r.trigger_reason}")
    print("\n[Done] Foundation & core 25% phase successfully verified!")

def run_benchmark():
    network = RoadNetworkBuilder.create_grid_network(rows=5, cols=5, spacing_km=2.0)
    engine = SimulationBenchmarkEngine(network)
    report = engine.run_comparative_experiment(num_trips=5)
    print("\n=== SYSTEM BENCHMARK REPORT ===")
    print(f"Total Trips Evaluated: {report.total_trips_evaluated}")
    print(f"Average Travel Time Saved: {report.time_saved_percent}%")
    print(f"Average Fuel Saved: {report.fuel_saved_percent}%")
    print(f"Average CO2 Reduced: {report.co2_reduced_percent}%")
    print(f"Total Adaptive Reroutes: {report.total_reroutes_triggered}")
    print(f"Average Routing Latency: {report.avg_rerouting_latency_ms} ms")

def run_compare():
    network = RoadNetworkBuilder.create_grid_network(rows=7, cols=7, spacing_km=1.8)
    engine = SimulationBenchmarkEngine(network)
    dest = max(network.nodes_data.keys())
    results = engine.compare_routing_algorithms(origin=0, destination=dest)
    print(f"\n=== INNOVATION 1: ROUTING ALGORITHM COMPARISON (Node 0 -> Node {dest}) ===")
    print("-" * 92)
    print(f"{'Algorithm':<34} | {'Cost':<8} | {'Time(m)':<8} | {'Fuel(L)':<8} | {'Latency(ms)':<11} | {'Path'}")
    print("-" * 92)
    for r in results:
        print(
            f"{r['name']:<34} | {r['composite_cost']:<8.4f} | {r['travel_time_min']:<8.2f} | "
            f"{r['fuel_liters']:<8.4f} | {r['latency_ms']:<11.2f} | {r['path']}"
        )
    print("-" * 92)

def start_server(host="127.0.0.1", port=8000):
    print(f"\nStarting API & Interactive Dashboard server at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dynamic Vehicle Route Optimization (GNN + LNN)")
    parser.add_argument("--mode", choices=["demo", "benchmark", "compare", "serve"], default="demo", help="Execution mode")
    parser.add_argument("--port", type=int, default=8000, help="Port for web server")
    args = parser.parse_args()

    if args.mode == "demo":
        run_demo()
    elif args.mode == "benchmark":
        run_benchmark()
    elif args.mode == "compare":
        run_compare()
    elif args.mode == "serve":
        start_server(port=args.port)
