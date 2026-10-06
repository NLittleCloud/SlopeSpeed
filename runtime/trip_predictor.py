from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from runtime.route_matcher import (
    load_matched_trip,
)

from runtime.slope_predictor import (
    RuntimeSlopePredictor,
)

from runtime.speed_control import (
    PredictiveHillController,
)

from runtime.vehicle import (
    VehicleConfig,
    calculate_fuel_consumption,
    additional_kinetic_energy_j,
    equivalent_height_m,
)


class TripSlopePredictor:
    """
    Связывает все runtime-компоненты поездки:

    demo_speed*.csv
        ↓
    фактическая скорость + время
        ↓
    интегрирование скорости
        ↓
    пройденное расстояние
        ↓
    demo_route*.parquet
        ↓
    текущее положение на маршруте
        ↓
    Model2_2
        ↓
    прогноз уклона на 1000 м
        ↓
    PredictiveHillController
        ↓
    рекомендуемая скорость

    Фактическая скорость при этом не изменяется.
    Результат контроллера является рекомендацией.
    """

    def __init__(
        self,
        route_path: str | Path,
        speed_path: str | Path,
        device=None,
    ):
        # ====================================================
        # Пути
        # ====================================================

        self.route_path = Path(
            route_path
        )

        self.speed_path = Path(
            speed_path
        )

        if not self.route_path.exists():
            raise FileNotFoundError(
                f"Route file not found: "
                f"{self.route_path}"
            )

        if not self.speed_path.exists():
            raise FileNotFoundError(
                f"Speed file not found: "
                f"{self.speed_path}"
            )

        # ====================================================
        # Маршрут
        # ====================================================

        self.route = (
            pd.read_parquet(
                self.route_path
            )
            .sort_values(
                "distance_m"
            )
            .reset_index(
                drop=True
            )
        )

        if self.route.empty:
            raise RuntimeError(
                "Route is empty"
            )

        # ====================================================
        # Поездка
        # ====================================================

        self.trip = (
            load_matched_trip(
                route_path=self.route_path,
                speed_path=self.speed_path,
            )
            .reset_index(
                drop=True
            )
        )

        if self.trip.empty:
            raise RuntimeError(
                "Matched trip is empty"
            )

        # ====================================================
        # Расстояния точек маршрута
        # ====================================================

        self.route_distance = (
            self.route[
                "distance_m"
            ].to_numpy(
                dtype=np.float64
            )
        )

        # На всякий случай учитываем, что distance_m
        # теоретически может начинаться не с нуля.
        self.route_distance = (
            self.route_distance
            - self.route_distance[0]
        )

        # Полная длина маршрута.
        # Это значение удобно использовать в GUI.
        self.total_route_distance_m = float(
            self.route_distance[-1]
        )

        # ====================================================
        # Model2_2
        # ====================================================

        self.model = (
            RuntimeSlopePredictor(
                device=device
            )
        )

        # ====================================================
        # Автомобиль
        # ====================================================

        self.vehicle = VehicleConfig()

        # ====================================================
        # Контроллер рекомендуемой скорости
        # ====================================================

        # Передаём тот же VehicleConfig,
        # который используется для расчёта топлива.
        self.speed_controller = (
            PredictiveHillController(
                vehicle=self.vehicle
            )
        )

    # ========================================================
    # Поиск позиции автомобиля на маршруте
    # ========================================================

    def find_route_index(
        self,
        distance_m: float,
    ) -> int:
        """
        Находит ближайшую точку маршрута
        к текущему пройденному расстоянию автомобиля.
        """

        distance_m = float(
            distance_m
        )

        index = int(
            np.searchsorted(
                self.route_distance,
                distance_m,
                side="left",
            )
        )

        # Начало маршрута
        if index <= 0:
            return 0

        # Конец маршрута
        if index >= len(
            self.route_distance
        ):
            return (
                len(self.route_distance)
                - 1
            )

        before = index - 1
        after = index

        distance_before = abs(
            distance_m
            - self.route_distance[
                before
            ]
        )

        distance_after = abs(
            self.route_distance[
                after
            ]
            - distance_m
        )

        if (
            distance_before
            <= distance_after
        ):
            return before

        return after

    # ========================================================
    # Model2_2 prediction
    # ========================================================

    def predict_at_trip_index(
        self,
        trip_index: int,
    ) -> dict:
        """
        Получает состояние автомобиля в определённый
        момент поездки и при возможности выполняет
        прогноз Model2_2.
        """

        # ----------------------------------------------------
        # Проверяем индекс
        # ----------------------------------------------------

        if (
            trip_index < 0
            or trip_index >= len(
                self.trip
            )
        ):
            raise IndexError(
                f"trip_index={trip_index} "
                f"is outside trip range "
                f"0..{len(self.trip) - 1}"
            )

        # ----------------------------------------------------
        # Текущее состояние поездки
        # ----------------------------------------------------

        state = self.trip.iloc[
            trip_index
        ]

        distance_m = float(
            state["distance_m"]
        )

        # ----------------------------------------------------
        # Позиция на маршруте
        # ----------------------------------------------------

        route_index = (
            self.find_route_index(
                distance_m
            )
        )

        # ----------------------------------------------------
        # Базовое состояние
        # ----------------------------------------------------

        result = {
            "trip_index":
                int(trip_index),

            "time_s":
                float(
                    state["time_s"]
                ),

            "speed_kmh":
                float(
                    state["speed_kmh"]
                ),

            "distance_m":
                distance_m,

            "route_index":
                int(route_index),

            "lat":
                float(
                    state["lat"]
                ),

            "lon":
                float(
                    state["lon"]
                ),

            "current_slope_pct":
                float(
                    state["slope_pct"]
                ),

            "prediction_available":
                False,

            "prediction":
                None,
        }

        # ----------------------------------------------------
        # Проверяем возможность прогноза
        # ----------------------------------------------------

        if not self.model.can_predict(
            self.route,
            route_index,
        ):
            return result

        # ----------------------------------------------------
        # Model2_2
        # ----------------------------------------------------

        prediction = (
            self.model.predict(
                self.route,
                route_index,
            )
        )

        result[
            "prediction_available"
        ] = True

        result[
            "prediction"
        ] = prediction

        return result

    # ========================================================
    # Полное состояние системы управления
    # ========================================================

    def get_control_state(
        self,
        trip_index: int,
    ) -> dict:
        """
        Возвращает полное состояние системы:

        - фактическую скорость;
        - положение на маршруте;
        - текущий уклон;
        - прогноз Model2_2;
        - найденный подъём;
        - рекомендуемую скорость;
        - параметры автомобиля;
        - текущий и рекомендуемый расход топлива.

        Фактическая скорость не изменяется.
        """

        # ----------------------------------------------------
        # Состояние + прогноз
        # ----------------------------------------------------

        state = (
            self.predict_at_trip_index(
                trip_index
            )
        )

        # ====================================================
        # VEHICLE
        # ====================================================

        # Эти поля добавляем ВСЕГДА,
        # даже когда Model2_2 пока недоступна.
        state[
            "vehicle_mass_kg"
        ] = float(
            self.vehicle.vehicle_mass_kg
        )

        state[
            "cargo_mass_kg"
        ] = float(
            self.vehicle.cargo_mass_kg
        )

        state[
            "total_mass_kg"
        ] = float(
            self.vehicle.total_mass_kg
        )

        # ====================================================
        # CURRENT FUEL
        # ====================================================

        current_fuel = (
            calculate_fuel_consumption(
                speed_kmh=
                    state["speed_kmh"],

                grade_pct=
                    state[
                        "current_slope_pct"
                    ],

                vehicle=
                    self.vehicle,

                acceleration_m_s2=0.0,
            )
        )

        state[
            "current_fuel_lph"
        ] = float(
            current_fuel.fuel_lph
        )

        state[
            "current_fuel_l_per_100km"
        ] = float(
            current_fuel.fuel_l_per_100km
        )

        state[
            "current_wheel_power_kw"
        ] = float(
            current_fuel.wheel_power_kw
        )

        # ----------------------------------------------------
        # Если Model2_2 пока недоступна
        # ----------------------------------------------------

        if not state[
            "prediction_available"
        ]:

            state[
                "recommended_speed_kmh"
            ] = state[
                "speed_kmh"
            ]

            state[
                "control_mode"
            ] = "MODEL_UNAVAILABLE"

            state[
                "hill_detected"
            ] = False

            state[
                "control"
            ] = None

            # Рекомендуемая скорость совпадает с текущей,
            # поэтому и оценка расхода совпадает.
            state[
                "recommended_fuel_lph"
            ] = state[
                "current_fuel_lph"
            ]

            state[
                "recommended_fuel_l_per_100km"
            ] = state[
                "current_fuel_l_per_100km"
            ]

            state[
                "recommended_wheel_power_kw"
            ] = state[
                "current_wheel_power_kw"
            ]

            state[
                "extra_kinetic_energy_j"
            ] = 0.0

            state[
                "extra_kinetic_energy_kj"
            ] = 0.0

            state[
                "equivalent_height_m"
            ] = 0.0

            return state

        # ====================================================
        # PREDICTION
        # ====================================================

        prediction = state[
            "prediction"
        ]

        predicted_slopes = (
            np.asarray(
                prediction.prediction,
                dtype=np.float64,
            )
        )

        prediction_distances = (
            np.asarray(
                prediction.distances_m,
                dtype=np.float64,
            )
        )

        # ====================================================
        # SPEED CONTROLLER
        # ====================================================

        control = (
            self.speed_controller.recommend(
                actual_speed_kmh=
                    state["speed_kmh"],

                current_slope_pct=
                    state[
                        "current_slope_pct"
                    ],

                distances_m=
                    prediction_distances,

                predicted_slopes_pct=
                    predicted_slopes,
            )
        )

        state[
            "recommended_speed_kmh"
        ] = float(
            control.recommended_speed_kmh
        )

        state[
            "control_mode"
        ] = control.mode

        state[
            "hill_detected"
        ] = bool(
            control.hill_detected
        )

        state[
            "control"
        ] = control

        # ====================================================
        # RECOMMENDED FUEL
        # ====================================================

        recommended_fuel = (
            calculate_fuel_consumption(
                speed_kmh=
                    state[
                        "recommended_speed_kmh"
                    ],

                grade_pct=
                    state[
                        "current_slope_pct"
                    ],

                vehicle=
                    self.vehicle,

                acceleration_m_s2=0.0,
            )
        )

        state[
            "recommended_fuel_lph"
        ] = float(
            recommended_fuel.fuel_lph
        )

        state[
            "recommended_fuel_l_per_100km"
        ] = float(
            recommended_fuel.fuel_l_per_100km
        )

        state[
            "recommended_wheel_power_kw"
        ] = float(
            recommended_fuel.wheel_power_kw
        )

        # ====================================================
        # KINETIC ENERGY
        # ====================================================

        extra_energy_j = (
            additional_kinetic_energy_j(
                mass_kg=
                    self.vehicle.total_mass_kg,

                speed_from_kmh=
                    state["speed_kmh"],

                speed_to_kmh=
                    state[
                        "recommended_speed_kmh"
                    ],
            )
        )

        state[
            "extra_kinetic_energy_j"
        ] = float(
            extra_energy_j
        )

        state[
            "extra_kinetic_energy_kj"
        ] = float(
            extra_energy_j
            / 1000.0
        )

        state[
            "equivalent_height_m"
        ] = float(
            equivalent_height_m(
                energy_j=
                    extra_energy_j,

                mass_kg=
                    self.vehicle.total_mass_kg,
            )
        )

        return state