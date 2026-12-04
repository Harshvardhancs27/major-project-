"""
FastAPI Server for Interactive Traffic Simulation and Dynamic Route Optimization.
Provides REST endpoints for network graph, live traffic states, accident injection,
and side-by-side simulation comparison (Static vs ST-GNN-LNN).
"""

import os
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..data.graph_builder import RoadNetworkBuilder, RoadNetwork
from ..data.traffic_simulator import TrafficSimulator
from ..routing.cost_function import MultiObjectiveCostEngine, CostFunctionWeights
from ..routing.dynamic_router import DynamicRouter
from ..simulation.simulator import SimulationBenchmarkEngine

# Data Models
class RouteRequest(BaseModel):
    origin: int
    destination: int
    algorithm: str = "aco"  # Metaheuristics: 'aco', 'pso', 'ga', 'tabu'
    w_time: float = 0.40
    w_distance: float = 0.15
    w_density: float = 0.25
    w_fuel: float = 0.20

class IncidentRequest(BaseModel):
    u: int
    v: int
    severity: float = 0.85
    duration_min: float = 30.0

class SimulateTripRequest(BaseModel):
    origin: int
    destination: int
    algorithm: str = "aco"
    accident_u: Optional[int] = None
    accident_v: Optional[int] = None


def create_app() -> FastAPI:
    app = FastAPI(
        title="Dynamic Vehicle Route Optimization (GNN + LNN)",
        description="GLA University Final Year Project Group 317",
        version="1.0.0"
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Initialize shared 7x7 metropolitan road network (49 intersections, 170+ directed links)
    network = RoadNetworkBuilder.create_grid_network(rows=7, cols=7, spacing_km=1.8)
    simulator = TrafficSimulator(network, random_seed=42)
    benchmark_engine = SimulationBenchmarkEngine(network)

    web_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "web")

    @app.get("/", response_class=HTMLResponse)
    def get_index():
        index_path = os.path.join(web_dir, "index.html")
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                return f.read()
        return "<h1>Dynamic Vehicle Route Optimization API</h1>"

    @app.get("/api/health")
    def health_check():
        return {"status": "ok", "app": "Dynamic Vehicle Route Optimization (GNN + LNN)"}

    @app.get("/api/network")
    def get_network():
        """Returns nodes and edges of the road network."""
        return network.to_dict()

    @app.get("/api/traffic")
    def get_traffic():
        """Returns live dynamic speeds, densities, and incident states."""
        # Advance simulation 1 minute to reflect continuous dynamics
        state = simulator.step(delta_t_min=1.0)
        edge_data = []
        for (u, v), cond in state.edge_conditions.items():
            edge_data.append({
                "u": u,
                "v": v,
                "speed_kmh": cond.current_speed_kmh,
                "density_vpk": cond.density_vpk,
                "flow_vph": cond.flow_vph,
                "congestion_index": cond.congestion_index,
                "is_incident": cond.is_incident,
                "severity": cond.incident_severity
            })
        return {
            "timestamp_min": state.timestamp_min,
            "edges": edge_data,
            "active_incidents": [
                {"u": u, "v": v, "severity": inc["severity"]}
                for (u, v), inc in simulator.active_incidents.items()
            ]
        }

    @app.post("/api/incident")
    def inject_incident(req: IncidentRequest):
        """Injects a traffic bottleneck / accident."""
        if (req.u, req.v) not in network.edges_data:
            raise HTTPException(status_code=404, detail="Edge does not exist in network")
        simulator.inject_incident(req.u, req.v, severity=req.severity, duration_min=req.duration_min)
        return {"status": "success", "message": f"Incident injected on link ({req.u} -> {req.v})"}

    @app.post("/api/clear_incident")
    def clear_incidents():
        """Clears all active traffic accidents."""
        simulator.active_incidents.clear()
        return {"status": "success", "message": "All incidents cleared"}

    @app.post("/api/route")
    def calculate_route(req: RouteRequest):
        """Computes optimal route between origin and destination."""
        weights = CostFunctionWeights(
            w_time=req.w_time,
            w_distance=req.w_distance,
            w_density=req.w_density,
            w_fuel=req.w_fuel
        )
        cost_engine = MultiObjectiveCostEngine(weights)
        router = DynamicRouter(network, cost_engine)

        costs = router._extract_current_edge_costs(simulator)
        result = router.find_route(req.origin, req.destination, costs, algorithm=req.algorithm)

        if not result:
            raise HTTPException(status_code=404, detail="No route found between selected nodes")

        return {
            "origin": req.origin,
            "destination": req.destination,
            "path": result.path,
            "total_time_min": result.total_time_min,
            "total_distance_km": result.total_distance_km,
            "total_fuel_liters": result.total_fuel_liters,
            "total_co2_kg": result.total_co2_kg,
            "composite_cost": result.total_composite_cost,
            "algorithm": result.algorithm
        }

    @app.post("/api/simulate")
    def simulate_comparison(req: SimulateTripRequest):
        """
        Runs side-by-side simulation comparing Static Shortest Path vs ST-GNN-LNN Dynamic Rerouting.
        Simulates an unexpected mid-trip incident occurring at Step 2 on the downstream path.
        """
        acc_edge = None
        if req.accident_u is not None and req.accident_v is not None:
            acc_edge = (req.accident_u, req.accident_v)

        # Baseline Static run (rigid, trapped in bottleneck)
        sim_copy_static = TrafficSimulator(network, random_seed=101)
        router_static = DynamicRouter(network)
        static_res = router_static.simulate_adaptive_trip(
            req.origin, req.destination, sim_copy_static,
            adaptive=False,
            incident_trigger_step=2,
            incident_edge=acc_edge,
            incident_severity=0.92,
            algorithm=req.algorithm
        )

        # Adaptive ST-GNN-LNN run (continuous-time reflex rerouting)
        sim_copy_dyn = TrafficSimulator(network, random_seed=101)
        router_dyn = DynamicRouter(network)
        dyn_res = router_dyn.simulate_adaptive_trip(
            req.origin, req.destination, sim_copy_dyn,
            adaptive=True,
            incident_trigger_step=2,
            incident_edge=acc_edge,
            incident_severity=0.92,
            algorithm=req.algorithm
        )

        # Also inject into the shared live simulator so the map updates visually
        if static_res.reroute_events:
            # An incident occurred on the path
            old_p = static_res.executed_path
            if len(old_p) > 3:
                simulator.inject_incident(old_p[2], old_p[3], severity=0.92, duration_min=45.0)
        elif acc_edge:
            simulator.inject_incident(acc_edge[0], acc_edge[1], severity=0.92, duration_min=45.0)

        time_saved = max(0.0, static_res.total_travel_time_min - dyn_res.total_travel_time_min)
        fuel_saved = max(0.0, static_res.total_fuel_liters - dyn_res.total_fuel_liters)
        co2_saved = max(0.0, static_res.total_co2_kg - dyn_res.total_co2_kg)

        return {
            "static_strategy": {
                "path": static_res.executed_path,
                "time_min": static_res.total_travel_time_min,
                "distance_km": static_res.total_distance_km,
                "fuel_liters": static_res.total_fuel_liters,
                "co2_kg": static_res.total_co2_kg
            },
            "dynamic_strategy": {
                "path": dyn_res.executed_path,
                "time_min": dyn_res.total_travel_time_min,
                "distance_km": dyn_res.total_distance_km,
                "fuel_liters": dyn_res.total_fuel_liters,
                "co2_kg": dyn_res.total_co2_kg,
                "reroute_events": [
                    {
                        "at_node": r.at_node,
                        "timestamp_min": r.timestamp_min,
                        "reason": r.trigger_reason,
                        "time_savings_min": r.predicted_time_savings_min,
                        "new_path": r.new_path_remaining
                    }
                    for r in dyn_res.reroute_events
                ]
            },
            "metrics": {
                "time_saved_min": round(time_saved, 2),
                "time_saved_percent": round((time_saved / max(0.1, static_res.total_travel_time_min)) * 100, 1),
                "fuel_saved_liters": round(fuel_saved, 4),
                "co2_saved_kg": round(co2_saved, 4)
            }
        }

    @app.get("/api/benchmark")
    def run_benchmark():
        """Runs full automated benchmarking suite."""
        report = benchmark_engine.run_comparative_experiment(num_trips=5)
        return {
            "total_trips": report.total_trips_evaluated,
            "static_avg_time_min": report.static_avg_time_min,
            "dynamic_avg_time_min": report.dynamic_avg_time_min,
            "time_saved_percent": report.time_saved_percent,
            "static_avg_fuel_liters": report.static_avg_fuel_liters,
            "dynamic_avg_fuel_liters": report.dynamic_avg_fuel_liters,
            "fuel_saved_percent": report.fuel_saved_percent,
            "static_avg_co2_kg": report.static_avg_co2_kg,
            "dynamic_avg_co2_kg": report.dynamic_avg_co2_kg,
            "co2_reduced_percent": report.co2_reduced_percent,
            "reroutes_count": report.total_reroutes_triggered,
            "latency_ms": report.avg_rerouting_latency_ms
        }

    @app.get("/api/compare_algorithms")
    def compare_algorithms(origin: int = 0, destination: Optional[int] = None):
        """Compares ACO, PSO (Swarm Intelligence), Genetic Algorithm, and Tabu Search."""
        if destination is None:
            destination = max(network.nodes_data.keys())
        if origin not in network.nodes_data or destination not in network.nodes_data:
            raise HTTPException(status_code=404, detail="Origin or destination node not found")
        results = benchmark_engine.compare_routing_algorithms(
            origin=origin,
            destination=destination,
            simulator=simulator
        )
        return {
            "origin": origin,
            "destination": destination,
            "algorithms": results
        }

    return app

app = create_app()
