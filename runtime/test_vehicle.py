import numpy as np

from runtime.vehicle import (
    VehicleConfig,
    calculate_fuel_consumption,
)

from runtime.speed_control import (
    PredictiveHillController,
)


def main():

    vehicle = VehicleConfig(
        vehicle_mass_kg=1600,
        cargo_mass_kg=200,
    )

    controller = PredictiveHillController(
        cruise_speed_kmh=90,
        max_speed_kmh=100,
        min_hill_speed_kmh=70,

        hill_threshold_pct=2.5,

        min_hill_length_m=100,

        acceleration_start_distance_m=400,
    )

    # -----------------------------------------------------
    # Искусственный прогноз Model2_2
    #
    # Представим:
    #
    # 0-300 м   почти ровно
    # 310-700 м подъём
    # потом снова ровно
    # -----------------------------------------------------

    distances = np.arange(
        10,
        1010,
        10,
        dtype=np.float64,
    )

    slopes = np.zeros(
        100,
        dtype=np.float64,
    )

    slopes[:20] = 0.3

    slopes[20:30] = np.linspace(
        0.5,
        2.4,
        10,
    )

    slopes[30:70] = 4.5

    slopes[70:80] = np.linspace(
        4.0,
        1.0,
        10,
    )

    slopes[80:] = 0.2

    # -----------------------------------------------------
    # Что видит контроллер?
    # -----------------------------------------------------

    recommendation = controller.recommend(
        current_speed_kmh=90,

        predicted_slopes_pct=slopes,

        distances_ahead_m=distances,

        current_grade_pct=0.0,
    )

    print("=" * 60)
    print("PREDICTIVE HILL CONTROLLER")
    print("=" * 60)

    print(
        "Mode:",
        recommendation.mode,
    )

    print(
        "Hill detected:",
        recommendation.hill_detected,
    )

    print("Distance to hill:", recommendation.hill_distance_m, "m")
    print("Hill length:", recommendation.hill_length_m, "m",)
    print(
        "Mean hill grade:",
        round(recommendation.hill_mean_grade_pct,2),
        "%",
    )

    print(
        "Max hill grade:",
        round(recommendation.hill_max_grade_pct, 2),
        "%",
    )

    print("Current speed:", 90, "km/h")
    print(
        "Target speed:",
        round(recommendation.target_speed_kmh, 1),
        "km/h",
    )

    # Энергия, которую запасаем разгоном
    current_speed = 90.0
    target_speed = (recommendation.target_speed_kmh)

    v1 = current_speed / 3.6
    v2 = target_speed / 3.6

    delta_kinetic_energy = (
        0.5
        * vehicle.total_mass_kg
        * (
            v2 ** 2
            - v1 ** 2
        )
    )

    print()

    print(
        "Stored kinetic energy:",
        round(delta_kinetic_energy / 1000, 2),
        "kJ",
    )

    # Расход на ровной дороге
    fuel_90 = calculate_fuel_consumption(
        speed_kmh=90,
        grade_pct=0,
        vehicle=vehicle,
    )

    fuel_target = calculate_fuel_consumption(
        speed_kmh=target_speed,
        grade_pct=0,
        vehicle=vehicle,
    )

    print()

    print(
        "Fuel at 90 km/h before hill:",
        round(fuel_90.fuel_l_per_100km, 2),
        "L/100km",
    )

    print(
        "Fuel during pre-acceleration speed:",
        round(fuel_target.fuel_l_per_100km, 2),
        "L/100km",
    )


if __name__ == "__main__":
    main()