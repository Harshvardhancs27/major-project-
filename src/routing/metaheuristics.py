"""
Evolutionary & Trajectory Metaheuristic Routing Algorithms for Dynamic Road Networks.
Implements:
1. Genetic Algorithm (GA) with path-aware crossover, subpath mutation, and elitism.
2. Tabu Search (TS) with neighborhood detour exploration, tabu tenure memory, and aspiration criterion.
"""

import math
import random
from collections import deque
from typing import Dict, List, Tuple, Optional, Set

from ..data.graph_builder import RoadNetwork
from .cost_function import EdgeCostBreakdown
from .swarm_optimizer import SwarmRouteSolution


def evaluate_path_cost(
    network: RoadNetwork,
    path: List[int],
    edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
) -> float:
    """Computes total composite traffic cost along a node sequence."""
    total = 0.0
    for i in range(len(path) - 1):
        e = (path[i], path[i + 1])
        if e in edge_costs:
            total += edge_costs[e].composite_cost
        elif e in network.edges_data:
            total += network.edges_data[e].free_flow_time_min
        else:
            total += 100.0
    return total


def generate_guided_path(
    network: RoadNetwork,
    origin: int,
    destination: int,
    edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown],
    blocked_nodes: Optional[Set[int]] = None,
    blocked_edges: Optional[Set[Tuple[int, int]]] = None,
    randomness: float = 0.4
) -> Optional[List[int]]:
    """
    Generates a feasible simple path from origin to destination using
    probabilistic traffic-cost + directional guidance, with BFS fallback for connectivity.
    """
    if origin == destination:
        return [origin]

    blocked_nodes = blocked_nodes or set()
    blocked_edges = blocked_edges or set()

    curr = origin
    path = [curr]
    visited = {curr} | blocked_nodes
    max_hops = network.num_nodes * 2

    for _ in range(max_hops):
        if curr == destination:
            return path
        successors = [
            v for v in network.graph.successors(curr)
            if v not in visited and (curr, v) not in blocked_edges
        ]
        if not successors:
            break
        if destination in successors and random.random() > randomness * 0.25:
            path.append(destination)
            return path

        n_dest = network.nodes_data[destination]
        weights = []
        for v in successors:
            e = (curr, v)
            cost = edge_costs[e].composite_cost if e in edge_costs else 1.0
            n_v = network.nodes_data[v]
            dist = math.hypot(n_dest.x - n_v.x, n_dest.y - n_v.y)
            score = 1.0 / max(0.05, cost + 0.35 * dist)
            # Blend deterministic score with uniform exploration noise
            weights.append((1.0 - randomness) * score + randomness * random.random())

        next_node = random.choices(successors, weights=weights, k=1)[0]
        path.append(next_node)
        visited.add(next_node)
        curr = next_node

    if curr == destination:
        return path

    # Unweighted BFS fallback to guarantee topological feasibility if random walk hit dead end
    queue = deque([[origin]])
    seen = {origin} | blocked_nodes
    while queue:
        p = queue.popleft()
        u = p[-1]
        for v in network.graph.successors(u):
            if (u, v) in blocked_edges:
                continue
            if v == destination:
                return p + [v]
            if v not in seen:
                seen.add(v)
                queue.append(p + [v])
    return None


def _remove_cycles(path: List[int]) -> List[int]:
    """Simplifies a path by removing any repeated-node loops."""
    cleaned: List[int] = []
    pos: Dict[int, int] = {}
    for node in path:
        if node in pos:
            idx = pos[node]
            for removed in cleaned[idx + 1:]:
                pos.pop(removed, None)
            cleaned = cleaned[:idx + 1]
        else:
            pos[node] = len(cleaned)
            cleaned.append(node)
    return cleaned


class GeneticAlgorithmOptimizer:
    """
    Evolutionary Genetic Algorithm (GA) for Multi-Objective Dynamic Vehicle Routing.
    Uses valid path chromosomes, tournament selection, common-node path crossover,
    subpath regeneration mutation, and elitist preservation.
    """
    def __init__(
        self,
        network: RoadNetwork,
        population_size: int = 30,
        max_generations: int = 30,
        crossover_rate: float = 0.80,
        mutation_rate: float = 0.25,
        elitism_count: int = 2,
        random_seed: Optional[int] = 42
    ):
        self.network = network
        self.population_size = population_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism_count = elitism_count

        if random_seed is not None:
            random.seed(random_seed)

    def find_optimal_path(
        self,
        origin: int,
        destination: int,
        edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
    ) -> Optional[SwarmRouteSolution]:
        if origin not in self.network.nodes_data or destination not in self.network.nodes_data:
            return None

        if origin == destination:
            return SwarmRouteSolution([origin], 0.0, 0, "Genetic Algorithm (GA)", [0.0])

        # Step 1: Initialize diverse population of feasible paths
        population: List[List[int]] = []
        for i in range(self.population_size * 2):
            if len(population) >= self.population_size:
                break
            rand_level = 0.15 + 0.65 * (i / max(1, self.population_size * 2))
            p = generate_guided_path(self.network, origin, destination, edge_costs, randomness=rand_level)
            if p:
                population.append(p)

        if not population:
            return None

        best_path: Optional[List[int]] = None
        best_cost = float('inf')
        convergence_curve: List[float] = []

        # Step 2: Evolve over generations
        for _ in range(self.max_generations):
            scored = sorted(
                [(evaluate_path_cost(self.network, p, edge_costs), p) for p in population],
                key=lambda item: item[0]
            )
            if scored[0][0] < best_cost:
                best_cost = scored[0][0]
                best_path = list(scored[0][1])

            convergence_curve.append(round(best_cost, 4))

            # Elitism
            next_pop = [list(p) for _, p in scored[:self.elitism_count]]

            # Breed remaining population
            while len(next_pop) < self.population_size:
                p1 = self._tournament_select(scored)
                p2 = self._tournament_select(scored)

                if random.random() < self.crossover_rate:
                    child = self._crossover(p1, p2)
                else:
                    child = list(p1)

                if random.random() < self.mutation_rate:
                    child = self._mutate(child, destination, edge_costs)

                next_pop.append(child)

            population = next_pop

        if best_path is None:
            return None

        return SwarmRouteSolution(
            path=best_path,
            total_composite_cost=round(best_cost, 4),
            iterations_run=self.max_generations,
            algorithm_name="Genetic Algorithm (GA)",
            convergence_curve=convergence_curve
        )

    def _tournament_select(self, scored_pop: List[Tuple[float, List[int]]], k: int = 3) -> List[int]:
        candidates = random.sample(scored_pop, min(k, len(scored_pop)))
        candidates.sort(key=lambda item: item[0])
        return list(candidates[0][1])

    def _crossover(self, parent1: List[int], parent2: List[int]) -> List[int]:
        """Single-point crossover at a shared intermediate intersection."""
        if len(parent1) < 3 or len(parent2) < 3:
            return list(parent1)
        inner1 = set(parent1[1:-1])
        common = [n for n in parent2[1:-1] if n in inner1]
        if not common:
            return list(parent1)
        pivot = random.choice(common)
        idx1 = parent1.index(pivot)
        idx2 = parent2.index(pivot)
        return _remove_cycles(parent1[:idx1] + parent2[idx2:])

    def _mutate(
        self,
        path: List[int],
        destination: int,
        edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
    ) -> List[int]:
        """Re-routes a random suffix of the chromosome to explore alternative corridors."""
        if len(path) < 3:
            return path
        cut_idx = random.randint(0, len(path) - 2)
        prefix = path[:cut_idx + 1]
        blocked = set(prefix[:-1])
        suffix = generate_guided_path(
            self.network, prefix[-1], destination, edge_costs,
            blocked_nodes=blocked, randomness=0.55
        )
        if suffix and len(suffix) >= 2:
            return _remove_cycles(prefix[:-1] + suffix)
        return path


class TabuSearchOptimizer:
    """
    Tabu Search (TS) Metaheuristic for Dynamic Vehicle Route Optimization.
    Explores local detour neighborhoods while maintaining a short-term Tabu memory
    of recently replaced links and applying an Aspiration Criterion.
    """
    def __init__(
        self,
        network: RoadNetwork,
        max_iterations: int = 30,
        tabu_tenure: int = 7,
        neighborhood_size: int = 12,
        random_seed: Optional[int] = 42
    ):
        self.network = network
        self.max_iterations = max_iterations
        self.tabu_tenure = tabu_tenure
        self.neighborhood_size = neighborhood_size

        if random_seed is not None:
            random.seed(random_seed)

    def find_optimal_path(
        self,
        origin: int,
        destination: int,
        edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
    ) -> Optional[SwarmRouteSolution]:
        if origin not in self.network.nodes_data or destination not in self.network.nodes_data:
            return None

        if origin == destination:
            return SwarmRouteSolution([origin], 0.0, 0, "Tabu Search (TS)", [0.0])

        current_path = generate_guided_path(self.network, origin, destination, edge_costs, randomness=0.3)
        if not current_path:
            return None

        current_cost = evaluate_path_cost(self.network, current_path, edge_costs)
        best_path = list(current_path)
        best_cost = current_cost
        convergence_curve: List[float] = []

        # Map of edge (u, v) -> iteration until which replacing/re-using is tabu
        tabu_list: Dict[Tuple[int, int], int] = {}

        for it in range(self.max_iterations):
            candidates: List[Tuple[float, List[int], Optional[Tuple[int, int]]]] = []

            for _ in range(self.neighborhood_size):
                neighbor, changed_edge = self._generate_detour_neighbor(current_path, edge_costs)
                if neighbor and neighbor != current_path:
                    n_cost = evaluate_path_cost(self.network, neighbor, edge_costs)
                    candidates.append((n_cost, neighbor, changed_edge))

            if not candidates:
                convergence_curve.append(round(best_cost, 4))
                continue

            candidates.sort(key=lambda item: item[0])

            chosen_path = None
            chosen_cost = float('inf')
            chosen_edge = None

            for n_cost, neighbor, changed_edge in candidates:
                is_tabu = changed_edge is not None and tabu_list.get(changed_edge, -1) > it
                # Aspiration criterion: accept tabu move if it achieves a new global best
                if not is_tabu or n_cost < best_cost:
                    chosen_cost = n_cost
                    chosen_path = neighbor
                    chosen_edge = changed_edge
                    break

            if chosen_path is None:
                # Fall back to best candidate if all moves are tabu
                chosen_cost, chosen_path, chosen_edge = candidates[0]

            current_path = chosen_path
            current_cost = chosen_cost

            if chosen_edge is not None:
                tabu_list[chosen_edge] = it + self.tabu_tenure

            if current_cost < best_cost:
                best_cost = current_cost
                best_path = list(current_path)

            convergence_curve.append(round(best_cost, 4))

        return SwarmRouteSolution(
            path=best_path,
            total_composite_cost=round(best_cost, 4),
            iterations_run=self.max_iterations,
            algorithm_name="Tabu Search (TS)",
            convergence_curve=convergence_curve
        )

    def _generate_detour_neighbor(
        self,
        path: List[int],
        edge_costs: Dict[Tuple[int, int], EdgeCostBreakdown]
    ) -> Tuple[Optional[List[int]], Optional[Tuple[int, int]]]:
        """Replaces an internal sub-segment of the current path with an alternative detour."""
        if len(path) < 3:
            return None, None

        i = random.randint(0, len(path) - 3)
        j = random.randint(i + 2, len(path) - 1)
        u_start = path[i]
        v_end = path[j]
        replaced_edge = (path[i], path[i + 1])

        blocked_nodes = set(path[:i]) | set(path[j + 1:])
        detour = generate_guided_path(
            self.network, u_start, v_end, edge_costs,
            blocked_nodes=blocked_nodes,
            blocked_edges={replaced_edge},
            randomness=0.5
        )
        if not detour:
            return None, None

        new_path = _remove_cycles(path[:i] + detour + path[j + 1:])
        return new_path, replaced_edge
