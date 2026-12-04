"""
Multi-Objective Edge Cost Engine.
Evaluates road link traversal penalties across:
1. Travel Time (minutes)
2. Physical Distance (km)
3. Traffic Density & Congestion Penalty
4. Vehicle Fuel Consumption (liters) & Carbon Emissions (kg CO2)
"""

import math
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
try:
    from config import CostFunctionWeights
except (ImportError, ModuleNotFoundError):
    @dataclass
    class CostFunctionWeights:
        w_time: float = 0.40
        w_distance: float = 0.15
        w_density: float = 0.25
        w_fuel: float = 0.20

@dataclass
class EdgeCostBreakdown:
    u: int
    v: int
    travel_time_min: float
    distance_km: float
    density_vpk: float
    congestion_penalty: float
    fuel_consumption_liters: float
    co2_emissions_kg: float
    composite_cost: float

class MultiObjectiveCostEngine:
    """
    Computes dynamic edge weights for Swarm Intelligence & Metaheuristic routing optimizers.
    Integrates traffic flow dynamics and vehicular physics models.
    """
    def __init__(self, weights: Optional[CostFunctionWeights] = None):
        self.weights = weights or CostFunctionWeights()

    def estimate_fuel_consumption(
        self,
        distance_km: float,
        speed_kmh: float,
        congestion_index: float
    ) -> Tuple[float, float]:
        """
        Estimates fuel consumption in liters and CO2 emissions in kg.
        Based on polynomial vehicle fuel consumption curves (VT-Micro approximation):
        Optimal fuel economy is between 50-70 km/h; stop-and-go idling causes high fuel burn.
        """
        # Clamp speed for safety
        speed = max(5.0, min(speed_kmh, 120.0))

        # Base fuel rate in Liters / 100km
        # Polynomial: minimum around 60 km/h
        # Rate: ~7.0 L/100km at 60 km/h, up to 16 L/100km at 10 km/h, 9.5 L/100km at 110 km/h
        speed_ratio = speed / 60.0
        base_l_per_100km = 6.5 + 4.5 * ((1.0 / speed_ratio) ** 1.4) + 1.2 * (speed_ratio ** 1.6)

        # Stop-and-go congestion idling penalty
        congestion_factor = 1.0 + (congestion_index ** 1.8) * 1.5

        liters_per_km = (base_l_per_100km / 100.0) * congestion_factor
        total_liters = distance_km * liters_per_km

        # 2.31 kg CO2 per liter of gasoline
        co2_kg = total_liters * 2.31

        return round(total_liters, 4), round(co2_kg, 4)

    def calculate_edge_cost(
        self,
        u: int,
        v: int,
        distance_km: float,
        current_speed_kmh: float,
        density_vpk: float,
        congestion_index: float = 0.0,
        is_incident: bool = False,
        incident_severity: float = 0.0
    ) -> EdgeCostBreakdown:
        """
        Computes composite scalar edge weight for routing:
        Cost = w_time * T_norm + w_dist * D_norm + w_density * Cong_norm + w_fuel * Fuel_norm
        """
        # If incident is active on link, severe capacity drop causes speed collapse and huge delay
        if is_incident:
            speed = max(4.0, current_speed_kmh * (1.0 - incident_severity * 0.85))
            effective_cong = max(congestion_index, 0.85 + 0.14 * incident_severity)
        else:
            speed = max(current_speed_kmh, 5.0)
            effective_cong = congestion_index

        travel_time_min = (distance_km / speed) * 60.0

        # Fuel consumption
        fuel_liters, co2_kg = self.estimate_fuel_consumption(
            distance_km, speed, effective_cong
        )

        # Congestion penalty non-linear exponential scaling
        congestion_penalty = (effective_cong ** 2) * 12.0 + (density_vpk / 40.0)
        if is_incident:
            congestion_penalty += 25.0 * incident_severity

        norm_time = travel_time_min / 5.0
        norm_dist = distance_km / 3.0
        norm_fuel = fuel_liters / 0.25
        norm_cong = congestion_penalty / 2.0

        composite_cost = (
            self.weights.w_time * norm_time +
            self.weights.w_distance * norm_dist +
            self.weights.w_density * norm_cong +
            self.weights.w_fuel * norm_fuel
        )

        return EdgeCostBreakdown(
            u=u,
            v=v,
            travel_time_min=round(travel_time_min, 2),
            distance_km=round(distance_km, 2),
            density_vpk=round(density_vpk, 2),
            congestion_penalty=round(congestion_penalty, 3),
            fuel_consumption_liters=fuel_liters,
            co2_emissions_kg=co2_kg,
            composite_cost=round(float(composite_cost), 4)
        )
