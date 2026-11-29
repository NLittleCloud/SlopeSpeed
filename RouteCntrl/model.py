"""Offline whole-trip simulation, reusing laboratory 1's fuel model."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from runtime.vehicle import VehicleConfig, calculate_fuel_consumption
from runtime.speed_control import PredictiveHillController
from runtime.route_matcher import calculate_travelled_distance

DATA = Path(__file__).resolve().parent / "data"
SPEED_SOURCE = DATA.parents[1] / "Data/runtime/vehicle/demo_speed.csv"


@dataclass
class Trip:
    route_id: int
    distance_km: float
    hours: float
    fuel_l: float
    base_toll_rub: float
    toll_km: float
    profile: pd.DataFrame

    @property
    def average_speed_kmh(self):
        return self.distance_km / self.hours


@dataclass
class Comparison:
    trip: Trip
    fuel_rub: float
    toll_rub: float
    cash_rub: float
    total_rub: float
    feasible: bool


def load_catalog():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    routes = {entry["id"]: pd.read_parquet(DATA / entry["file"]) for entry in manifest["routes"]}
    return manifest, routes


def lab1_speed_profile(distance):
    """Use lab 1's input speed data, not a search over invented cruise modes.

    Match by normalised travelled distance: the same driving pattern spans
    each route once. It is a simulated scenario, not telemetry of these roads.
    """
    source = pd.read_csv(SPEED_SOURCE)
    time = source.time_s.to_numpy(float)
    speed = source.speed_kmh.to_numpy(float)
    if not np.isfinite(time).all() or not np.isfinite(speed).all() or np.any(speed < 0):
        raise ValueError("Некорректный исходный профиль скорости лабораторной 1")
    chainage = calculate_travelled_distance(time, speed)
    keep = np.r_[True, np.diff(chainage) > 0]
    if chainage[-1] <= 0:
        raise ValueError("Исходный профиль скорости имеет нулевой пробег")
    return np.interp(distance / distance[-1], chainage[keep] / chainage[-1], speed[keep])


def feasible_velocity(targets, limits, distance):
    velocity = np.minimum(targets, limits).astype(float) / 3.6
    velocity[0] = velocity[-1] = 0.
    ds = np.diff(distance)
    for i, length in enumerate(ds):
        velocity[i + 1] = min(velocity[i + 1], math.sqrt(velocity[i] ** 2 + 2 * .5 * length))
    for i in range(len(ds) - 1, -1, -1):
        velocity[i] = min(velocity[i], math.sqrt(velocity[i + 1] ** 2 + 2 * .8 * ds[i]))
    return velocity


def hill_speed_targets(distance, z, limits, baseline_kmh, vehicle):
    """Apply lab 1's controller to the known offline elevation profile.

    One decision per hill, 500 m before it. The controller chooses the entry
    speed; this adapter turns it into a whole-trip speed target. Actual fuel
    is integrated afterwards, including acceleration, without subtracting
    the controller's estimated savings from the result.
    """
    targets = np.minimum(baseline_kmh, limits).astype(float)
    original = targets.copy()
    ds = np.diff(distance)
    grades = np.diff(z) / ds * 100.
    controller = PredictiveHillController(vehicle=vehicle)
    hills = controller._find_uphill_segments(distance[:-1], grades)
    corrected = np.zeros(len(distance), dtype=bool)
    occupied_until = 0
    for hill in hills:
        start = int(np.searchsorted(distance, hill.start_distance_m))
        end = min(len(distance)-1, int(np.searchsorted(distance, hill.end_distance_m, side="right")))
        prep = max(occupied_until, int(np.searchsorted(distance, max(0., distance[start]-500.))))
        if prep >= start or grades[prep] >= controller.current_hill_threshold_pct:
            continue
        baseline = float(targets[prep])
        # Conservative legal cap over preparation AND the entire uphill.
        cap = float(np.min(limits[prep:end+1]))
        if baseline < controller.minimum_control_speed_kmh or cap <= baseline:
            continue
        controller.max_recommended_speed_kmh = cap
        recommendation = controller.recommend(
            actual_speed_kmh=baseline, current_slope_pct=float(grades[prep]),
            distances_m=distance[prep:end]-distance[prep],
            predicted_slopes_pct=grades[prep:end])
        if recommendation.mode != "PRE_ACCELERATION":
            continue
        entry = recommendation.recommended_speed_kmh / 3.6
        base = baseline / 3.6
        fraction = (distance[prep:start+1]-distance[prep])/(distance[start]-distance[prep])
        targets[prep:start+1] = np.maximum(original[prep:start+1], np.sqrt(base**2 + (entry**2-base**2)*fraction)*3.6)
        # Spend the added kinetic energy against uphill work, as in lab 1.
        grade = grades[start:end]/100.
        work_per_kg = 9.81 * grade/np.sqrt(1.+grade**2) * ds[start:end]
        reserve_v2 = np.maximum(entry**2-base**2 - 2*np.r_[0., np.cumsum(work_per_kg)], 0.)
        targets[start:end+1] = np.sqrt((original[start:end+1]/3.6)**2 + reserve_v2)*3.6
        corrected[prep:end+1] = True
        occupied_until = end
    return np.minimum(targets, limits), corrected


def simulate(route_id: int, route: pd.DataFrame, vehicle: VehicleConfig) -> Trip:
    required = route[["distance_m", "z", "toll_rub_km"]].to_numpy(float)
    if len(route) < 2 or not np.isfinite(required).all() or np.any(np.diff(required[:, 0]) <= 0):
        raise ValueError("Маршрут должен иметь конечные высоты и возрастающее расстояние")
    if (vehicle.total_mass_kg <= 0 or vehicle.drivetrain_efficiency <= 0
            or vehicle.fuel_energy_j_per_liter <= 0):
        raise ValueError("Некорректные параметры автомобиля")
    distance = required[:, 0] - required[0, 0]
    ds = np.diff(distance)
    # 100 m elevation baseline: preserve measured elevations as separate data,
    # suppress the effect of 10 m source noise on energy consumption.
    grid = np.r_[np.arange(0., distance[-1], 100.), distance[-1]]
    z = np.interp(distance, grid, np.interp(grid, distance, required[:, 1]))
    grades = np.diff(z) / ds * 100.
    rates = required[1:, 2]
    if np.any(rates < 0):
        raise ValueError("Тариф не может быть отрицательным")
    limits = np.where(required[:, 2] > 0, 90., 65.)
    limits[route.connector.to_numpy(bool)] = 25.
    baseline = feasible_velocity(lab1_speed_profile(distance), limits, distance) * 3.6
    targets, hill_control = hill_speed_targets(distance, z, limits, baseline, vehicle)
    velocity = feasible_velocity(targets, limits, distance)
    duration = 2 * ds / (velocity[:-1] + velocity[1:])
    acceleration = (velocity[1:] ** 2 - velocity[:-1] ** 2) / (2 * ds)
    speed = (velocity[:-1] + velocity[1:]) / 2 * 3.6
    fuel = np.array([calculate_fuel_consumption(float(v), float(g), vehicle, float(a)).fuel_lph
                     for v, g, a in zip(speed, grades, acceleration)]) * duration / 3600.
    toll = ds / 1000 * rates
    profile = pd.DataFrame({"distance_km": distance / 1000, "elevation_m": z,
                            "speed_kmh": velocity * 3.6,
                            "baseline_speed_kmh": baseline,
                            "speed_limit_kmh": limits,
                            "hill_control": hill_control,
                            "hours": np.r_[0., np.cumsum(duration) / 3600],
                            "fuel_l": np.r_[0., np.cumsum(fuel)],
                            "base_toll_rub": np.r_[0., np.cumsum(toll)]})
    return Trip(route_id, distance[-1] / 1000, float(duration.sum() / 3600),
                float(fuel.sum()), float(toll.sum()), float(ds[rates > 0].sum()/1000), profile)


@lru_cache(maxsize=4)
def scenarios(vehicle_values: tuple) -> tuple[Trip, ...]:
    vehicle = VehicleConfig(**dict(vehicle_values))
    _, routes = load_catalog()
    return tuple(simulate(rid, route, vehicle) for rid, route in routes.items())


def compare(trips, fuel_price=75., toll_factor=1., time_price=0., max_hours=0., criterion="cost"):
    values = (fuel_price, toll_factor, time_price, max_hours)
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("Цены и ограничение времени должны быть конечными и неотрицательными")
    if criterion not in ("cost", "fuel", "time"):
        raise ValueError("Неизвестный критерий")
    results = []
    for trip in trips:
        fuel_rub, toll_rub = trip.fuel_l * fuel_price, trip.base_toll_rub * toll_factor
        result = Comparison(trip, fuel_rub, toll_rub, fuel_rub + toll_rub,
                            fuel_rub + toll_rub + trip.hours * time_price,
                            max_hours == 0 or trip.hours <= max_hours)
        results.append(result)
    def key(result):
        metric = {"cost": result.total_rub, "fuel": result.trip.fuel_l, "time": result.trip.hours}[criterion]
        return (not result.feasible, metric, result.total_rub, result.trip.hours)
    return sorted(results, key=key)
