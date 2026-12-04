"""
Spatio-Temporal Traffic Simulation Engine.
Models continuous-time vehicular traffic dynamics, congestion waves,
bottlenecks, and stochastic incident injection (e.g. accidents, weather events).
"""

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import numpy as np
from .graph_builder import RoadNetwork, EdgeData

@dataclass
class DynamicEdgeCondition:
    u: int
    v: int
    current_speed_kmh: float
    density_vpk: float            # Vehicles per kilometer
    flow_vph: float               # Vehicles per hour
    congestion_index: float       # 0.0 (empty) to 1.0 (gridlock)
    is_incident: bool = False
    incident_severity: float = 0.0 # 0.0 to 1.0

@dataclass
class TrafficState:
    timestamp_min: float
    edge_conditions: Dict[Tuple[int, int], DynamicEdgeCondition]

class TrafficSimulator:
    """
    Simulates evolving traffic patterns across the road network graph.
    Uses macroscopic traffic stream principles (Greenshields model + BPR delay function)
    and models spatial congestion spillback to upstream edges.
    """
    def __init__(
        self,
        network: RoadNetwork,
        jam_density_vpk_lane: float = 120.0,
        random_seed: int = 42
    ):
        self.network = network
        self.jam_density_vpk_lane = jam_density_vpk_lane
        self.current_time_min = 0.0
        self.active_incidents: Dict[Tuple[int, int], Dict] = {}
        self.history: List[TrafficState] = []
        random.seed(random_seed)
        np.random.seed(random_seed)

        # Initialize base conditions
        self.current_conditions: Dict[Tuple[int, int], DynamicEdgeCondition] = {}
        for (u, v), edge in self.network.edges_data.items():
            base_speed = edge.speed_limit_kmh * np.random.uniform(0.85, 0.98)
            base_density = np.random.uniform(10.0, 25.0) * edge.lanes
            self.current_conditions[(u, v)] = DynamicEdgeCondition(
                u=u,
                v=v,
                current_speed_kmh=base_speed,
                density_vpk=base_density,
                flow_vph=base_speed * base_density,
                congestion_index=0.1
            )

    def inject_incident(
        self,
        u: int,
        v: int,
        severity: float = 0.80,
        duration_min: float = 30.0
    ):
        """
        Simulates an unexpected accident or lane blockage on edge (u, v).
        Severity (0.0 to 1.0) represents capacity drop and speed reduction.
        """
        if (u, v) in self.network.edges_data:
            self.active_incidents[(u, v)] = {
                "severity": min(max(severity, 0.1), 0.95),
                "remaining_min": duration_min,
                "initial_duration": duration_min
            }

    def clear_incident(self, u: int, v: int):
        if (u, v) in self.active_incidents:
            del self.active_incidents[(u, v)]

    def step(self, delta_t_min: float = 1.0) -> TrafficState:
        """
        Advances the continuous-time traffic simulation by delta_t_min.
        Updates speeds, densities, congestion, and models spatial spillover.
        """
        self.current_time_min += delta_t_min

        # 1. Update active incidents countdown
        expired = []
        for edge_key, inc in self.active_incidents.items():
            inc["remaining_min"] -= delta_t_min
            if inc["remaining_min"] <= 0:
                expired.append(edge_key)
        for key in expired:
            del self.active_incidents[key]

        # 2. Time-of-day traffic demand factor (morning and evening rush hour simulation)
        # Assuming simulation represents a time window; sinusoid curve over time
        hour_of_day = (8.0 + (self.current_time_min / 60.0)) % 24.0
        # Peak around 8:30 AM (hour 8.5) and 17:30 PM (hour 17.5)
        morning_peak = math.exp(-((hour_of_day - 8.5) ** 2) / 1.5)
        evening_peak = math.exp(-((hour_of_day - 17.5) ** 2) / 2.0)
        demand_factor = 0.35 + 0.65 * (morning_peak + 0.85 * evening_peak)

        # Temporary buffer for next condition
        next_conditions: Dict[Tuple[int, int], DynamicEdgeCondition] = {}

        for (u, v), edge in self.network.edges_data.items():
            prev = self.current_conditions[(u, v)]
            jam_density = self.jam_density_vpk_lane * edge.lanes
            v_free = edge.speed_limit_kmh

            # Check if incident is active on this link
            is_incident = (u, v) in self.active_incidents
            incident_severity = self.active_incidents[(u, v)]["severity"] if is_incident else 0.0

            # Target baseline density driven by time-of-day demand + random fluctuation
            noise = np.random.normal(0.0, 3.0)
            target_density = (0.2 + 0.6 * demand_factor) * jam_density * 0.5 + noise
            target_density = max(5.0 * edge.lanes, min(target_density, jam_density * 0.9))

            # Spillback: if downstream edges from v are congested, density accumulates on (u, v)
            downstream_congestion = []
            for downstream_v in self.network.graph.successors(v):
                if (v, downstream_v) in self.current_conditions:
                    downstream_congestion.append(
                        self.current_conditions[(v, downstream_v)].congestion_index
                    )
            avg_downstream_cong = float(np.mean(downstream_congestion)) if downstream_congestion else 0.0
            if avg_downstream_cong > 0.6:
                target_density += avg_downstream_cong * 25.0

            # If this link has an incident, density surges behind the choke point
            if is_incident:
                target_density = max(target_density, jam_density * (0.65 + 0.3 * incident_severity))

            # Continuous-time dynamic density adaptation (exponential smoothing toward target)
            alpha = min(1.0, delta_t_min / 3.0)
            new_density = (1 - alpha) * prev.density_vpk + alpha * target_density
            new_density = max(2.0, min(new_density, jam_density * 0.98))

            # Greenshields Model: Speed v = v_free * (1 - (k / k_jam))
            effective_v_free = v_free * (1.0 - incident_severity * 0.85)
            density_ratio = min(1.0, new_density / jam_density)
            calculated_speed = effective_v_free * max(0.08, 1.0 - (density_ratio ** 1.3))

            # Add continuous temporal momentum
            new_speed = 0.8 * prev.current_speed_kmh + 0.2 * calculated_speed
            new_speed = max(5.0, min(new_speed, edge.speed_limit_kmh))

            # Congestion index in [0, 1]
            cong_index = max(0.0, min(1.0, 1.0 - (new_speed / edge.speed_limit_kmh)))

            flow = new_speed * new_density

            next_conditions[(u, v)] = DynamicEdgeCondition(
                u=u,
                v=v,
                current_speed_kmh=round(float(new_speed), 2),
                density_vpk=round(float(new_density), 2),
                flow_vph=round(float(flow), 2),
                congestion_index=round(float(cong_index), 3),
                is_incident=is_incident,
                incident_severity=round(float(incident_severity), 2)
            )

        self.current_conditions = next_conditions
        state = TrafficState(
            timestamp_min=round(self.current_time_min, 2),
            edge_conditions=self.current_conditions.copy()
        )
        self.history.append(state)
        return state

    def run_simulation(self, total_steps: int = 60, step_size_min: float = 1.0) -> List[TrafficState]:
        """Runs the simulation for multiple continuous steps."""
        states = []
        for _ in range(total_steps):
            states.append(self.step(delta_t_min=step_size_min))
        return states
