"""
Configuration settings and hyperparameters for
Dynamic Vehicle Route Optimization using Graph Neural Networks (GNN) and Liquid Neural Networks (LNN).
GLA University - Final Year Project (Group 317)
"""

from dataclasses import dataclass
from typing import Dict, Tuple

@dataclass
class RoadNetworkConfig:
    num_nodes: int = 25               # 5x5 grid or metropolitan road graph
    grid_rows: int = 5
    grid_cols: int = 5
    average_edge_length_km: float = 2.5
    min_speed_limit_kmh: float = 30.0
    max_speed_limit_kmh: float = 80.0
    default_lanes: int = 2
    lane_capacity_vph: int = 1200      # Vehicles per hour per lane

@dataclass
class ModelConfig:
    node_input_dim: int = 4          # [degree, x_coord, y_coord, avg_speed]
    edge_input_dim: int = 5          # [length, speed_limit, lanes, current_speed, density]
    gnn_hidden_dim: int = 64
    gnn_num_layers: int = 2
    lnn_hidden_dim: int = 64
    lnn_ode_unfolds: int = 4         # Continuous-time numerical discretization steps
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    sequence_length: int = 12        # 12 past time steps (e.g. 5-min intervals = 1 hour)
    forecast_horizon: int = 3        # Predict 3 future time steps (15 mins)

@dataclass
class CostFunctionWeights:
    # Multi-parameter objective weights:
    # Cost = w_time * T + w_dist * D + w_density * DensityPenalty + w_fuel * FuelConsumption
    w_time: float = 0.40             # Priority on minimizing travel duration
    w_distance: float = 0.15         # Penalty for circuitous detours
    w_density: float = 0.25          # Penalty for entering congested zones
    w_fuel: float = 0.20             # Priority on eco-friendly fuel efficiency

@dataclass
class SwarmIntelligenceConfig:
    # Ant Colony Optimization (ACO) Hyperparameters
    num_ants: int = 25
    aco_iterations: int = 30
    alpha: float = 1.0                # Pheromone importance factor
    beta: float = 2.5                 # Heuristic cost visibility factor
    evaporation_rate: float = 0.15    # Pheromone decay rate per round
    q_constant: float = 100.0         # Pheromone deposit intensity
    elitist_weight: float = 2.0       # Weight multiplier for best ant trail

    # Particle Swarm Optimization (PSO) Hyperparameters
    num_particles: int = 20
    pso_iterations: int = 25
    c1_cognitive: float = 1.5         # Particle personal best attraction
    c2_social: float = 1.5            # Swarm global best attraction
    inertia_weight: float = 0.7

    # Genetic Algorithm (GA) Hyperparameters
    ga_population_size: int = 30
    ga_generations: int = 30
    ga_crossover_rate: float = 0.80
    ga_mutation_rate: float = 0.25
    ga_elitism_count: int = 2

    # Tabu Search (TS) Hyperparameters
    tabu_iterations: int = 30
    tabu_tenure: int = 7
    tabu_neighborhood_size: int = 12

@dataclass
class RoutingConfig:
    algorithm: str = "aco"            # Metaheuristics: 'aco', 'pso', 'ga', 'tabu'
    recalculation_threshold: float = 0.35  # Recalculate route if traffic cost on current path worsens by >35%
    speed_drop_threshold_kmh: float = 15.0 # Sudden speed drop trigger

@dataclass
class SimulationConfig:
    time_steps: int = 120            # Simulation intervals (e.g., 2 hours at 1-min steps)
    time_step_duration_min: float = 1.0
    base_fuel_rate_l_per_km: float = 0.08  # ~8L / 100km at optimal speed
    congestion_fuel_multiplier: float = 2.2 # Congestion stop-and-go fuel penalty
    accident_probability_per_step: float = 0.05
    accident_severity_drop: float = 0.85   # 85% capacity reduction during accident
