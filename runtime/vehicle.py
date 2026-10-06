from __future__ import annotations

from dataclasses import dataclass
import math


G = 9.81


@dataclass
class VehicleConfig:
    # Масса тягача/грузового автомобиля без груза, кг
    vehicle_mass_kg: float = 12000.0

    # Масса груза, кг
    cargo_mass_kg: float = 8000.0

    # Полная масса = 20 т

    # Коэффициент сопротивления качению
    rolling_resistance_coefficient: float = 0.006

    # Коэффициент аэродинамического сопротивления
    drag_coefficient: float = 0.60

    # Лобовая площадь грузового автомобиля, м²
    frontal_area_m2: float = 9.0

    # Плотность воздуха, кг/м³
    air_density_kg_m3: float = 1.225

    # Упрощённый средний КПД ДВС + трансмиссии
    drivetrain_efficiency: float = 0.40

    # Энергия дизельного топлива, Дж/л
    fuel_energy_j_per_liter: float = 35_800_000.0

    # Условный расход двигателя на холостом ходу, л/ч
    idle_fuel_lph: float = 2.0

    @property
    def total_mass_kg(self) -> float:
        return (
            self.vehicle_mass_kg
            + self.cargo_mass_kg
        )


@dataclass
class FuelResult:
    speed_kmh: float
    grade_pct: float

    rolling_force_n: float
    aerodynamic_force_n: float
    grade_force_n: float
    acceleration_force_n: float

    traction_force_n: float
    wheel_power_kw: float

    fuel_lph: float
    fuel_l_per_100km: float


def calculate_fuel_consumption(
    speed_kmh: float,
    grade_pct: float,
    vehicle: VehicleConfig,
    acceleration_m_s2: float = 0.0,
) -> FuelResult:
    """
    Расчёт мгновенного расхода топлива по физической
    продольной модели автомобиля.

    grade_pct:
        +3.0 = подъём 3 %
        -3.0 = спуск 3 %

    acceleration_m_s2:
        ускорение автомобиля, м/с².
    """

    if speed_kmh < 0:
        raise ValueError("speed_kmh cannot be negative")

    if vehicle.total_mass_kg <= 0:
        raise ValueError("Vehicle mass must be positive")

    # км/ч -> м/с
    v = speed_kmh / 3.6

    # grade [%] = 100 * tan(alpha)
    alpha = math.atan(grade_pct / 100.0)
    mass = vehicle.total_mass_kg

    # 1. Rolling resistance
    rolling_force = (vehicle.rolling_resistance_coefficient * mass * G * math.cos(alpha))

    # 2. Aerodynamic drag
    aerodynamic_force = (
        0.5
        * vehicle.air_density_kg_m3
        * vehicle.drag_coefficient
        * vehicle.frontal_area_m2
        * v ** 2
    )

    # 3. Grade resistance
    grade_force = (mass * G * math.sin(alpha))

    # 4. Acceleration
    acceleration_force = (mass * acceleration_m_s2)

    # 5. Required traction
    traction_force = (
        rolling_force
        + aerodynamic_force
        + grade_force
        + acceleration_force
    )

    # При сильном спуске traction_force может стать
    # отрицательной: автомобиль способен катиться сам.
    #
    # В нашей упрощённой модели отрицательную тяговую
    # мощность не превращаем обратно в бензин.
    positive_traction_force = max( traction_force, 0.0)
    wheel_power_w = (positive_traction_force * v)

    # 6. Fuel power
    if v <= 0:
        fuel_lph = (vehicle.idle_fuel_lph)
        fuel_l_per_100km = 0.0

    else:
        fuel_power_w = ( wheel_power_w / vehicle.drivetrain_efficiency)
        fuel_l_per_second = (fuel_power_w / vehicle.fuel_energy_j_per_liter)
        fuel_lph = (fuel_l_per_second * 3600.0)

        # Не даём работающему ДВС расходовать меньше
        # условного холостого хода.
        fuel_lph = max(fuel_lph, vehicle.idle_fuel_lph)
        fuel_l_per_100km = (fuel_lph / speed_kmh * 100.0)

    return FuelResult(
        speed_kmh=float(speed_kmh),
        grade_pct=float(grade_pct),
        rolling_force_n=float(rolling_force),
        aerodynamic_force_n=float(aerodynamic_force),
        grade_force_n=float(grade_force),
        acceleration_force_n=float(acceleration_force),
        traction_force_n=float(traction_force),
        wheel_power_kw=float(wheel_power_w / 1000.0),
        fuel_lph=float(fuel_lph),
        fuel_l_per_100km=float(fuel_l_per_100km),
    )

def kinetic_energy_j(
    mass_kg: float,
    speed_kmh: float,
) -> float:
    """
    Кинетическая энергия автомобиля:

        E = 1/2 * m * v^2
    """

    speed_m_s = (
        float(speed_kmh) / 3.6
    )

    return (
        0.5
        * float(mass_kg)
        * speed_m_s ** 2
    )


def additional_kinetic_energy_j(
    mass_kg: float,
    speed_from_kmh: float,
    speed_to_kmh: float,
) -> float:
    """
    Дополнительная кинетическая энергия,
    накопленная при предварительном разгоне.
    """

    e_before = kinetic_energy_j(
        mass_kg,
        speed_from_kmh,
    )

    e_after = kinetic_energy_j(
        mass_kg,
        speed_to_kmh,
    )

    return max(
        0.0,
        e_after - e_before,
    )


def equivalent_height_m(
    energy_j: float,
    mass_kg: float,
    gravity: float = 9.81,
) -> float:
    """
    Показывает, какому увеличению потенциальной
    энергии m*g*h соответствует запасенная
    кинетическая энергия.

        h = E / (m*g)

    Это НЕ означает, что грузовик действительно
    проедет подъем без двигателя.

    Показатель нужен для физической интерпретации
    дополнительного запаса энергии.
    """

    if mass_kg <= 0:
        return 0.0

    return (
        float(energy_j)
        / (
            float(mass_kg)
            * gravity
        )
    )