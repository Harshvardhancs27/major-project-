"""
Swarm Intelligence Routing Algorithms for Dynamic Road Networks.
Implements:
1. Adaptive Multi-Objective Ant Colony Optimization (ACO)
2. Discrete Particle Swarm Optimization (DPSO)
Uses collective intelligence metaheuristics designed for NP-hard dynamic routing.
"""

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Set
import numpy as np

from ..data.graph_builder import RoadNetwork
from .cost_function import MultiObjectiveCostEngine, EdgeCostBreakdown

@dataclass
class SwarmRouteSolution:
    path: List[int]
    total_composite_cost: float
    iterations_run: int
    algorithm_name: str
    convergence_curve: List[float]

class AntColonyOptimizer:
    """
    Continuous-Adaptive Ant Colony Optimization (ACO) for Dynamic Vehicle Routing.
    Utilizes:
    - Pheromone Trails (tau_ij): Represents collective learned desirability of road links.
    - Dynamic Heuristic Visibility (eta_ij): Inversely proportional to real-time composite
      traffic cost (Time, Fuel, Congestion, Accidents) predicted by GNN-LNN.
    - MAX-MIN Pheromone bounds to avoid stagnation.
    - Elitist Ant reinforcement for rapid convergence.
    """
    def __init__(
        self,
        network: RoadNetwork,
        num_ants: int = 25,
        max_iterations: int = 30,
        alpha: float = 1.0,               # Pheromone importance factor
        beta: float = 2.5,                # Heuristic traffic cost factor
        evaporation_rate: float = 0.15,   # Pheromone decay rate
        q_constant: float = 100.0,        # Pheromone deposit intensity
        elitist_weight: float = 2.0,      # Multiplier for global best ant
        tau_min: float = 0.05,
        tau_max: float = 10.0,
        random_seed: Optional[int] = 42
    ):
        self.network = network
        self.num_ants = num_ants
        self.max_iterations = max_iterations
        self.alpha = alpha
        self.beta = beta
        self.evaporation_rate = evaporation_rate
        self.q_constant = q_constant
        self.elitist_weight = elitist_weight
        self.tau_min = tau_min
        self.tau_max = tau_max

        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

        # Initialize pheromone trails across all directed graph edges
        self.pheromones: Dict[Tuple[int, int], float] = {
            edge: 1.0 for edge in self.network.edges_data.keys()
        }

    def reset_pheromones(self, initial_tau: float = 1.0):
        for edge in self.pheromones:
            self.pheromones[edge] = initial_tau

    def find_optimal_path(
        self,
        origin: int,
        destination: int,
        edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
    ) -> Optional[SwarmRouteSolution]:
        """
        Executes Ant Colony Optimization to find optimal route from origin to destination.
        """
        if origin not in self.network.nodes_data or destination not in self.network.nodes_data:
            return None

        if origin == destination:
            return SwarmRouteSolution(
                path=[origin],
                total_composite_cost=0.0,
                iterations_run=0,
                algorithm_name="Ant Colony Optimization (ACO)",
                convergence_curve=[0.0]
            )

        # Compute heuristic visibility eta_ij = 1 / (cost_ij + epsilon)
        visibility: Dict[Tuple[int, int], float] = {}
        for edge in self.network.edges_data.keys():
            if edge in edge_costs:
                c = edge_costs[edge].composite_cost
            else:
                c = self.network.edges_data[edge].free_flow_time_min
            # Lower cost gives higher visibility
            visibility[edge] = 1.0 / max(0.01, c)

        global_best_path: Optional[List[int]] = None
        global_best_cost = float('inf')
        convergence_history: List[float] = []

        # Ant Colony iterative cycles
        for it in range(self.max_iterations):
            iteration_paths: List[List[int]] = []
            iteration_costs: List[float] = []

            for ant_idx in range(self.num_ants):
                path = self._construct_ant_path(origin, destination, visibility)
                if path is not None:
                    # Calculate total path cost
                    cost = self._evaluate_path_cost(path, edge_costs)
                    iteration_paths.append(path)
                    iteration_costs.append(cost)

                    if cost < global_best_cost:
                        global_best_cost = cost
                        global_best_path = list(path)

            convergence_history.append(global_best_cost if global_best_path else 999.0)

            # Evaporate pheromones
            for edge in self.pheromones:
                self.pheromones[edge] = max(
                    self.tau_min,
                    self.pheromones[edge] * (1.0 - self.evaporation_rate)
                )

            # Deposit pheromones by successful ants
            for path, cost in zip(iteration_paths, iteration_costs):
                deposit = self.q_constant / max(0.1, cost)
                for i in range(len(path) - 1):
                    e = (path[i], path[i + 1])
                    if e in self.pheromones:
                        self.pheromones[e] = min(
                            self.tau_max,
                            self.pheromones[e] + deposit
                        )

            # Elitist Ant reinforcement on global best path
            if global_best_path is not None:
                elitist_deposit = self.elitist_weight * (self.q_constant / max(0.1, global_best_cost))
                for i in range(len(global_best_path) - 1):
                    e = (global_best_path[i], global_best_path[i + 1])
                    if e in self.pheromones:
                        self.pheromones[e] = min(
                            self.tau_max,
                            self.pheromones[e] + elitist_deposit
                        )

        if global_best_path is None:
            return None

        return SwarmRouteSolution(
            path=global_best_path,
            total_composite_cost=round(global_best_cost, 4),
            iterations_run=self.max_iterations,
            algorithm_name="Ant Colony Optimization (ACO)",
            convergence_curve=convergence_history
        )

    def _construct_ant_path(
        self,
        origin: int,
        destination: int,
        visibility: Dict[Tuple[int, int], float]
    ) -> Optional[List[int]]:
        """Constructs a single ant route probabilistically from origin to destination."""
        current_node = origin
        path = [current_node]
        visited: Set[int] = {current_node}
        max_hops = self.network.num_nodes * 2

        hops = 0
        while current_node != destination and hops < max_hops:
            hops += 1
            successors = list(self.network.graph.successors(current_node))
            allowed = [v for v in successors if v not in visited]

            # If dead end or cycle trap, allow backtracking if unvisited not available
            if not allowed:
                # If destination is directly reachable
                if destination in successors:
                    path.append(destination)
                    return path
                return None  # Abandon failed trail

            # Compute transition probabilities
            probs = []
            for v in allowed:
                e = (current_node, v)
                tau = self.pheromones.get(e, 1.0)
                eta = visibility.get(e, 1.0)

                # Prioritize direction toward destination
                n_v = self.network.nodes_data[v]
                n_d = self.network.nodes_data[destination]
                dist_to_dest = math.hypot(n_d.x - n_v.x, n_d.y - n_v.y)
                direction_heuristic = 1.0 / max(1.0, dist_to_dest ** 0.5)

                score = (tau ** self.alpha) * ((eta * direction_heuristic) ** self.beta)
                probs.append(max(1e-6, score))

            total_prob = sum(probs)
            normalized_probs = [p / total_prob for p in probs]

            # Roulette Wheel Selection
            next_node = random.choices(allowed, weights=normalized_probs, k=1)[0]
            path.append(next_node)
            visited.add(next_node)
            current_node = next_node

        return path if current_node == destination else None

    def _evaluate_path_cost(
        self,
        path: List[int],
        edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
    ) -> float:
        total = 0.0
        for i in range(len(path) - 1):
            e = (path[i], path[i + 1])
            if e in edge_costs:
                total += edge_costs[e].composite_cost
            elif e in self.network.edges_data:
                total += self.network.edges_data[e].free_flow_time_min
            else:
                total += 100.0
        return total


class ParticleSwarmOptimizer:
    """
    Discrete Particle Swarm Optimization (DPSO) for Road Graph Routing.
    Particles represent path priority vectors that guide graph transitions,
    collaborating to minimize multi-objective travel cost.
    """
    def __init__(
        self,
        network: RoadNetwork,
        num_particles: int = 20,
        max_iterations: int = 25,
        c1_cognitive: float = 1.5,
        c2_social: float = 1.5,
        inertia_weight: float = 0.7,
        random_seed: Optional[int] = 42
    ):
        self.network = network
        self.num_particles = num_particles
        self.max_iterations = max_iterations
        self.c1 = c1_cognitive
        self.c2 = c2_social
        self.w = inertia_weight

        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

    def find_optimal_path(
        self,
        origin: int,
        destination: int,
        edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
    ) -> Optional[SwarmRouteSolution]:
        if origin not in self.network.nodes_data or destination not in self.network.nodes_data:
            return None

        if origin == destination:
            return SwarmRouteSolution([origin], 0.0, 0, "Discrete PSO", [0.0])

        num_nodes = self.network.num_nodes
        # Particles store priority weights for every node
        particles_pos = [np.random.uniform(0.1, 1.0, num_nodes) for _ in range(self.num_particles)]
        particles_vel = [np.random.uniform(-0.2, 0.2, num_nodes) for _ in range(self.num_particles)]

        pbest_pos = [p.copy() for p in particles_pos]
        pbest_cost = [float('inf')] * self.num_particles
        pbest_paths = [[] for _ in range(self.num_particles)]

        gbest_cost = float('inf')
        gbest_path: Optional[List[int]] = None
        convergence_curve: List[float] = []

        for it in range(self.max_iterations):
            for i in range(self.num_particles):
                # Decode particle priority vector into a feasible path
                path = self._decode_particle_to_path(particles_pos[i], origin, destination, edge_costs)
                if path:
                    cost = self._evaluate_path_cost(path, edge_costs)
                    if cost < pbest_cost[i]:
                        pbest_cost[i] = cost
                        pbest_pos[i] = particles_pos[i].copy()
                        pbest_paths[i] = path

                    if cost < gbest_cost:
                        gbest_cost = cost
                        gbest_path = list(path)

            convergence_curve.append(gbest_cost if gbest_path else 999.0)

            # Update particle velocities and positions towards personal & global bests
            if gbest_path is not None:
                gbest_pos = pbest_pos[np.argmin(pbest_cost)]
                for i in range(self.num_particles):
                    r1, r2 = np.random.rand(num_nodes), np.random.rand(num_nodes)
                    cognitive = self.c1 * r1 * (pbest_pos[i] - particles_pos[i])
                    social = self.c2 * r2 * (gbest_pos - particles_pos[i])
                    particles_vel[i] = self.w * particles_vel[i] + cognitive + social
                    particles_pos[i] = np.clip(particles_pos[i] + particles_vel[i], 0.05, 1.0)

        if gbest_path is None:
            return None

        return SwarmRouteSolution(
            path=gbest_path,
            total_composite_cost=round(gbest_cost, 4),
            iterations_run=self.max_iterations,
            algorithm_name="Discrete Particle Swarm Optimization (DPSO)",
            convergence_curve=convergence_curve
        )

    def _decode_particle_to_path(
        self,
        node_priorities: np.ndarray,
        origin: int,
        destination: int,
        edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
    ) -> Optional[List[int]]:
        """Constructs a greedy prioritized path guided by particle's node preferences."""
        curr = origin
        path = [curr]
        visited = {curr}
        max_steps = self.network.num_nodes * 2

        steps = 0
        while curr != destination and steps < max_steps:
            steps += 1
            successors = list(self.network.graph.successors(curr))
            allowed = [v for v in successors if v not in visited]

            if not allowed:
                if destination in successors:
                    path.append(destination)
                    return path
                return None

            # Score each candidate node: high priority + low link cost + closeness to goal
            best_cand = None
            best_score = -float('inf')

            for cand in allowed:
                e = (curr, cand)
                cost = edge_costs[e].composite_cost if e in edge_costs else 1.0
                cand_idx = self.network.get_node_index(cand)
                prio = node_priorities[cand_idx]

                n_cand = self.network.nodes_data[cand]
                n_dest = self.network.nodes_data[destination]
                dist_to_dest = math.hypot(n_dest.x - n_cand.x, n_dest.y - n_cand.y)

                score = (prio * 2.0) - (cost * 0.5) - (dist_to_dest * 0.3)
                if score > best_score:
                    best_score = score
                    best_cand = cand

            if best_cand is None:
                return None

            path.append(best_cand)
            visited.add(best_cand)
            curr = best_cand

        return path if curr == destination else None

    def _evaluate_path_cost(
        self,
        path: List[int],
        edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
    ) -> float:
        total = 0.0
        for i in range(len(path) - 1):
            e = (path[i], path[i + 1])
            if e in edge_costs:
                total += edge_costs[e].composite_cost
            elif e in self.network.edges_data:
                total += self.network.edges_data[e].free_flow_time_min
            else:
                total += 100.0
        return total
