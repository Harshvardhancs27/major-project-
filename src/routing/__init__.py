"""
Dynamic Routing and Cost Optimization Package.
Includes Multi-Objective Cost Engine, Swarm Intelligence (ACO & PSO),
and Evolutionary/Trajectory Metaheuristics (Genetic Algorithm & Tabu Search).
"""

from .cost_function import MultiObjectiveCostEngine, EdgeCostBreakdown
from .dynamic_router import DynamicRouter, RouteResult, VehicleAgent
from .swarm_optimizer import AntColonyOptimizer, ParticleSwarmOptimizer, SwarmRouteSolution
from .metaheuristics import GeneticAlgorithmOptimizer, TabuSearchOptimizer

__all__ = [
    "MultiObjectiveCostEngine",
    "EdgeCostBreakdown",
    "DynamicRouter",
    "RouteResult",
    "VehicleAgent",
    "AntColonyOptimizer",
    "ParticleSwarmOptimizer",
    "GeneticAlgorithmOptimizer",
    "TabuSearchOptimizer",
    "SwarmRouteSolution",
]
