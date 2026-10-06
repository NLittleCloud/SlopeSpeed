from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from runtime.vehicle import (
    VehicleConfig,
    calculate_fuel_consumption,
    additional_kinetic_energy_j,
)


G = 9.81


@dataclass
class HillInfo:
    start_distance_m: float
    end_distance_m: float
    length_m: float
    mean_slope_pct: float
    max_slope_pct: float


@dataclass
class CandidateResult:
    target_speed_kmh: float

    fuel_liters: float
    preparation_fuel_liters: float
    hill_fuel_liters: float

    extra_kinetic_energy_kj: float
    kinetic_energy_used_kj: float

    hill_entry_speed_kmh: float
    hill_exit_speed_kmh: float


@dataclass
class SpeedRecommendation:
    mode: str

    actual_speed_kmh: float
    recommended_speed_kmh: float
    speed_delta_kmh: float

    hill_detected: bool

    hill_start_distance_m: float | None
    hill_end_distance_m: float | None
    hill_length_m: float

    hill_mean_slope_pct: float
    hill_max_slope_pct: float

    baseline_fuel_liters: float | None
    optimized_fuel_liters: float | None

    estimated_fuel_saving_liters: float
    estimated_fuel_saving_pct: float

    candidate_results: list[CandidateResult]

    reason: str


class PredictiveHillController:
    """
    Предиктивный контроллер рекомендуемой скорости.

    Model2_2 прогнозирует будущий профиль уклона.

    Контроллер:
        1. ищет предстоящий подъём;
        2. перебирает возможные скорости входа;
        3. считает расход на предварительный разгон;
        4. вычисляет дополнительную кинетическую энергию;
        5. использует её для частичного покрытия
           сопротивления уклона;
        6. считает расход на подъёме;
        7. выбирает вариант с минимальным расходом.

    ВАЖНО:
    контроллер не изменяет CAN-скорость автомобиля.
    Он формирует только рекомендацию.
    """

    def __init__(
        self,
        vehicle: VehicleConfig | None = None,

        hill_threshold_pct: float = 2.0,
        current_hill_threshold_pct: float = 2.0,

        minimum_hill_length_m: float = 80.0,
        preparation_distance_m: float = 500.0,

        max_recommended_speed_kmh: float = 90.0,
        minimum_control_speed_kmh: float = 40.0,

        speed_step_kmh: float = 1.0,

        minimum_saving_pct: float = 0.10,
    ):
        self.vehicle = (
            vehicle
            if vehicle is not None
            else VehicleConfig()
        )

        self.hill_threshold_pct = (
            hill_threshold_pct
        )

        self.current_hill_threshold_pct = (
            current_hill_threshold_pct
        )

        self.minimum_hill_length_m = (
            minimum_hill_length_m
        )

        self.preparation_distance_m = (
            preparation_distance_m
        )

        self.max_recommended_speed_kmh = (
            max_recommended_speed_kmh
        )

        self.minimum_control_speed_kmh = (
            minimum_control_speed_kmh
        )

        self.speed_step_kmh = (
            speed_step_kmh
        )

        self.minimum_saving_pct = (
            minimum_saving_pct
        )

    # ========================================================
    # HILL DETECTION
    # ========================================================

    def _find_uphill_segments(
        self,
        distances_m: np.ndarray,
        slopes_pct: np.ndarray,
    ) -> list[HillInfo]:

        distances = np.asarray(
            distances_m,
            dtype=np.float64,
        )

        slopes = np.asarray(
            slopes_pct,
            dtype=np.float64,
        )

        if len(distances) != len(slopes):
            raise ValueError(
                "distances_m and slopes_pct "
                "must have equal length"
            )

        if len(distances) == 0:
            return []

        if len(distances) > 1:
            step_m = float(
                np.median(
                    np.diff(distances)
                )
            )
        else:
            step_m = 10.0

        valid = (
            np.isfinite(distances)
            & np.isfinite(slopes)
        )

        mask = (
            valid
            & (
                slopes
                >= self.hill_threshold_pct
            )
        )

        segments = []
        start_index = None

        for i, is_hill in enumerate(mask):

            if is_hill and start_index is None:
                start_index = i

            finished = (
                start_index is not None
                and (
                    not is_hill
                    or i == len(mask) - 1
                )
            )

            if not finished:
                continue

            if is_hill:
                end_index = i
            else:
                end_index = i - 1

            start_distance = float(
                distances[start_index]
            )

            end_distance = float(
                distances[end_index]
            )

            length_m = (
                end_distance
                - start_distance
                + step_m
            )

            segment_slopes = slopes[
                start_index:
                end_index + 1
            ]

            if (
                length_m
                >= self.minimum_hill_length_m
            ):
                segments.append(
                    HillInfo(
                        start_distance_m=
                            start_distance,

                        end_distance_m=
                            end_distance,

                        length_m=
                            float(length_m),

                        mean_slope_pct=
                            float(
                                np.mean(
                                    segment_slopes
                                )
                            ),

                        max_slope_pct=
                            float(
                                np.max(
                                    segment_slopes
                                )
                            ),
                    )
                )

            start_index = None

        return segments

    def _select_hill(
        self,
        distances_m: np.ndarray,
        slopes_pct: np.ndarray,
    ) -> HillInfo | None:

        hills = self._find_uphill_segments(
            distances_m,
            slopes_pct,
        )

        for hill in hills:
            if (
                hill.start_distance_m
                <= self.preparation_distance_m
            ):
                return hill

        return None

    # ========================================================
    # FUEL HELPERS
    # ========================================================

    @staticmethod
    def _fuel_for_segment(
        fuel_lph: float,
        distance_m: float,
        speed_kmh: float,
    ) -> float:

        if (
            distance_m <= 0.0
            or speed_kmh <= 0.0
        ):
            return 0.0

        speed_m_s = (
            speed_kmh / 3.6
        )

        time_s = (
            distance_m
            / speed_m_s
        )

        return (
            fuel_lph
            * time_s
            / 3600.0
        )

    # ========================================================
    # PREPARATION
    # ========================================================

    def _simulate_preparation(
        self,
        current_speed_kmh: float,
        target_speed_kmh: float,
        current_slope_pct: float,
        distance_m: float,
    ) -> float:
        """
        Расход топлива до начала подъёма.

        Если target > current, автомобиль плавно
        набирает скорость на доступном расстоянии.

        Ускорение явно передаётся в физическую
        модель vehicle.py.
        """

        if distance_m <= 0.0:
            return 0.0

        v0 = (
            current_speed_kmh
            / 3.6
        )

        v1 = (
            target_speed_kmh
            / 3.6
        )

        average_v = (
            (v0 + v1)
            / 2.0
        )

        if average_v <= 0.0:
            return 0.0

        travel_time_s = (
            distance_m
            / average_v
        )

        acceleration = (
            (v1 - v0)
            / travel_time_s
        )

        steps = max(
            1,
            int(
                np.ceil(
                    distance_m
                    / 10.0
                )
            ),
        )

        ds = (
            distance_m
            / steps
        )

        fuel_total = 0.0

        for i in range(steps):

            fraction = (
                (i + 0.5)
                / steps
            )

            speed_kmh = (
                current_speed_kmh
                + (
                    target_speed_kmh
                    - current_speed_kmh
                )
                * fraction
            )

            fuel = (
                calculate_fuel_consumption(
                    speed_kmh=
                        speed_kmh,

                    grade_pct=
                        current_slope_pct,

                    vehicle=
                        self.vehicle,

                    acceleration_m_s2=
                        acceleration,
                )
            )

            fuel_total += (
                self._fuel_for_segment(
                    fuel_lph=
                        fuel.fuel_lph,

                    distance_m=
                        ds,

                    speed_kmh=
                        speed_kmh,
                )
            )

        return float(
            fuel_total
        )

    # ========================================================
    # HILL SIMULATION
    # ========================================================

    def _simulate_hill(
        self,
        baseline_speed_kmh: float,
        entry_speed_kmh: float,

        hill: HillInfo,

        distances_m: np.ndarray,
        slopes_pct: np.ndarray,
    ) -> tuple[
        float,
        float,
        float,
    ]:
        """
        Расчёт прохождения подъёма.

        baseline_speed_kmh:
            скорость, к которой разрешаем автомобилю
            вернуться после предварительного разгона.

        entry_speed_kmh:
            скорость входа на подъём.

        Дополнительная энергия:

            1/2*m*(
                v_entry^2 - v_baseline^2
            )

        используется для частичного покрытия
        работы против уклона.

        То есть уклон НЕ оплачивается одновременно
        полностью двигателем и кинетической энергией.

        Возвращает:
            fuel_liters,
            exit_speed_kmh,
            kinetic_energy_used_j
        """

        distances = np.asarray(
            distances_m,
            dtype=np.float64,
        )

        slopes = np.asarray(
            slopes_pct,
            dtype=np.float64,
        )

        mask = (
            (
                distances
                >= hill.start_distance_m
            )
            & (
                distances
                <= hill.end_distance_m
            )
        )

        hill_distances = (
            distances[mask]
        )

        hill_slopes = (
            slopes[mask]
        )

        if len(hill_distances) == 0:
            return (
                0.0,
                entry_speed_kmh,
                0.0,
            )

        if len(distances) > 1:
            default_step = float(
                np.median(
                    np.diff(distances)
                )
            )
        else:
            default_step = 10.0

        mass = (
            self.vehicle.total_mass_kg
        )

        baseline_v = (
            baseline_speed_kmh
            / 3.6
        )

        entry_v = (
            entry_speed_kmh
            / 3.6
        )

        baseline_energy = (
            0.5
            * mass
            * baseline_v ** 2
        )

        entry_energy = (
            0.5
            * mass
            * entry_v ** 2
        )

        # Только энергия, полученная благодаря
        # предварительному разгону.
        energy_reserve = max(
            0.0,
            entry_energy
            - baseline_energy,
        )

        initial_reserve = (
            energy_reserve
        )

        current_speed_kmh = (
            entry_speed_kmh
        )

        fuel_total = 0.0

        previous_distance = (
            hill.start_distance_m
            - default_step
        )

        for distance, slope in zip(
            hill_distances,
            hill_slopes,
        ):

            ds = float(
                distance
                - previous_distance
            )

            if (
                ds <= 0.0
                or ds
                > default_step * 2.0
            ):
                ds = default_step

            previous_distance = float(
                distance
            )

            slope = float(
                slope
            )

            # =================================================
            # Работа против уклона на этом маленьком участке.
            # =================================================

            alpha = np.arctan(
                slope / 100.0
            )

            grade_force_n = (
                mass
                * G
                * np.sin(alpha)
            )

            grade_work_j = max(
                0.0,
                grade_force_n
                * ds,
            )

            # =================================================
            # Часть grade work покрываем запасённой
            # кинетической энергией.
            # =================================================

            energy_from_reserve = min(
                energy_reserve,
                grade_work_j,
            )

            energy_reserve -= (
                energy_from_reserve
            )

            # Остаток работы против уклона
            # должен выполнить двигатель.
            remaining_grade_work = (
                grade_work_j
                - energy_from_reserve
            )

            # Переводим оставшуюся работу обратно
            # в эквивалентный уклон для vehicle.py.
            if (
                grade_work_j > 0.0
                and remaining_grade_work > 0.0
            ):
                grade_fraction = (
                    remaining_grade_work
                    / grade_work_j
                )

                effective_grade_pct = (
                    slope
                    * grade_fraction
                )

            elif slope > 0.0:
                effective_grade_pct = 0.0

            else:
                # На спуске сохраняем исходный уклон.
                effective_grade_pct = slope

            # =================================================
            # Текущая скорость определяется оставшимся
            # дополнительным запасом энергии.
            # =================================================

            current_energy = (
                baseline_energy
                + energy_reserve
            )

            current_v = np.sqrt(
                max(
                    2.0
                    * current_energy
                    / mass,
                    0.0,
                )
            )

            current_speed_kmh = max(
                baseline_speed_kmh,
                current_v * 3.6,
            )

            # =================================================
            # Двигатель оплачивает:
            #
            # - сопротивление качению;
            # - аэродинамику;
            # - только НЕПОКРЫТУЮ часть уклона.
            # =================================================

            fuel = (
                calculate_fuel_consumption(
                    speed_kmh=
                        current_speed_kmh,

                    grade_pct=
                        effective_grade_pct,

                    vehicle=
                        self.vehicle,

                    acceleration_m_s2=0.0,
                )
            )

            fuel_total += (
                self._fuel_for_segment(
                    fuel_lph=
                        fuel.fuel_lph,

                    distance_m=
                        ds,

                    speed_kmh=
                        current_speed_kmh,
                )
            )

        used_energy = (
            initial_reserve
            - energy_reserve
        )

        final_energy = (
            baseline_energy
            + energy_reserve
        )

        final_v = np.sqrt(
            max(
                2.0
                * final_energy
                / mass,
                0.0,
            )
        )

        exit_speed_kmh = (
            final_v
            * 3.6
        )

        return (
            float(fuel_total),
            float(exit_speed_kmh),
            float(used_energy),
        )

    # ========================================================
    # CANDIDATE
    # ========================================================

    def _evaluate_candidate(
        self,
        current_speed_kmh: float,
        target_speed_kmh: float,
        current_slope_pct: float,

        hill: HillInfo,

        distances_m: np.ndarray,
        slopes_pct: np.ndarray,
    ) -> CandidateResult:

        # До подъёма используем только реально
        # доступное расстояние.
        preparation_distance = max(
            hill.start_distance_m,
            0.0,
        )

        preparation_fuel = (
            self._simulate_preparation(
                current_speed_kmh=
                    current_speed_kmh,

                target_speed_kmh=
                    target_speed_kmh,

                current_slope_pct=
                    current_slope_pct,

                distance_m=
                    preparation_distance,
            )
        )

        (
            hill_fuel,
            exit_speed,
            energy_used_j,
        ) = self._simulate_hill(
            baseline_speed_kmh=
                current_speed_kmh,

            entry_speed_kmh=
                target_speed_kmh,

            hill=
                hill,

            distances_m=
                distances_m,

            slopes_pct=
                slopes_pct,
        )

        extra_energy_j = (
            additional_kinetic_energy_j(
                mass_kg=
                    self.vehicle.total_mass_kg,

                speed_from_kmh=
                    current_speed_kmh,

                speed_to_kmh=
                    target_speed_kmh,
            )
        )

        return CandidateResult(
            target_speed_kmh=
                float(target_speed_kmh),

            fuel_liters=
                float(
                    preparation_fuel
                    + hill_fuel
                ),

            preparation_fuel_liters=
                float(
                    preparation_fuel
                ),

            hill_fuel_liters=
                float(
                    hill_fuel
                ),

            extra_kinetic_energy_kj=
                float(
                    extra_energy_j
                    / 1000.0
                ),

            kinetic_energy_used_kj=
                float(
                    energy_used_j
                    / 1000.0
                ),

            hill_entry_speed_kmh=
                float(target_speed_kmh),

            hill_exit_speed_kmh=
                float(exit_speed),
        )

    # ========================================================
    # RECOMMENDATION
    # ========================================================

    def recommend(
        self,
        actual_speed_kmh: float,
        current_slope_pct: float,
        distances_m: np.ndarray,
        predicted_slopes_pct: np.ndarray,
    ) -> SpeedRecommendation:

        actual_speed_kmh = float(
            actual_speed_kmh
        )

        current_slope_pct = float(
            current_slope_pct
        )

        # ====================================================
        # LOW SPEED
        # ====================================================

        if (
            actual_speed_kmh
            < self.minimum_control_speed_kmh
        ):
            return self._simple_result(
                mode="LOW_SPEED",

                actual_speed_kmh=
                    actual_speed_kmh,

                reason=(
                    "Скорость слишком мала для "
                    "предиктивного управления."
                ),
            )

        # ====================================================
        # ALREADY ON HILL
        # ====================================================

        if (
            np.isfinite(
                current_slope_pct
            )
            and current_slope_pct
            >= self.current_hill_threshold_pct
        ):
            return self._simple_result(
                mode="ON_HILL",

                actual_speed_kmh=
                    actual_speed_kmh,

                hill_detected=True,

                reason=(
                    "Автомобиль уже находится "
                    "на подъёме."
                ),
            )

        # ====================================================
        # FIND HILL
        # ====================================================

        hill = self._select_hill(
            distances_m,
            predicted_slopes_pct,
        )

        if hill is None:
            return self._simple_result(
                mode="CRUISE",

                actual_speed_kmh=
                    actual_speed_kmh,

                reason=(
                    "Значимый подъём впереди "
                    "не обнаружен."
                ),
            )

        # ====================================================
        # CANDIDATE SPEEDS
        # ====================================================

        candidate_speeds = [
            actual_speed_kmh
        ]

        next_speed = float(
            np.ceil(
                actual_speed_kmh
            )
        )

        # Если ceil практически совпал с текущей
        # скоростью, начинаем со следующего шага.
        if (
            next_speed
            <= actual_speed_kmh + 1e-6
        ):
            next_speed += (
                self.speed_step_kmh
            )

        while (
            next_speed
            <= self.max_recommended_speed_kmh
            + 1e-9
        ):
            candidate_speeds.append(
                next_speed
            )

            next_speed += (
                self.speed_step_kmh
            )

        candidates = []

        for target_speed in candidate_speeds:

            result = (
                self._evaluate_candidate(
                    current_speed_kmh=
                        actual_speed_kmh,

                    target_speed_kmh=
                        target_speed,

                    current_slope_pct=
                        current_slope_pct,

                    hill=
                        hill,

                    distances_m=
                        distances_m,

                    slopes_pct=
                        predicted_slopes_pct,
                )
            )

            candidates.append(
                result
            )

        # ====================================================
        # OPTIMIZATION
        # ====================================================

        baseline = (
            candidates[0]
        )

        best = min(
            candidates,
            key=lambda candidate:
                candidate.fuel_liters,
        )

        saving_liters = (
            baseline.fuel_liters
            - best.fuel_liters
        )

        if baseline.fuel_liters > 0.0:
            saving_pct = (
                saving_liters
                / baseline.fuel_liters
                * 100.0
            )
        else:
            saving_pct = 0.0

        # ====================================================
        # Если экономия слишком мала,
        # оставляем исходную скорость.
        # ====================================================

        useful_acceleration = (
            best.target_speed_kmh
            > actual_speed_kmh + 1e-6

            and saving_pct
            >= self.minimum_saving_pct
        )

        if useful_acceleration:

            selected = best

            mode = (
                "PRE_ACCELERATION"
            )

            reason = (
                "Прогнозируется подъём. "
                "Предварительный разгон уменьшает "
                "расчётный расход на участке "
                "подготовка + подъём."
            )

        else:

            selected = baseline

            saving_liters = 0.0
            saving_pct = 0.0

            mode = (
                "HILL_NO_ACCELERATION"
            )

            reason = (
                "Подъём обнаружен, но затраты "
                "на предварительный разгон "
                "не дают значимой экономии."
            )

        return SpeedRecommendation(
            mode=mode,

            actual_speed_kmh=
                actual_speed_kmh,

            recommended_speed_kmh=
                selected.target_speed_kmh,

            speed_delta_kmh=
                (
                    selected.target_speed_kmh
                    - actual_speed_kmh
                ),

            hill_detected=True,

            hill_start_distance_m=
                hill.start_distance_m,

            hill_end_distance_m=
                hill.end_distance_m,

            hill_length_m=
                hill.length_m,

            hill_mean_slope_pct=
                hill.mean_slope_pct,

            hill_max_slope_pct=
                hill.max_slope_pct,

            baseline_fuel_liters=
                baseline.fuel_liters,

            optimized_fuel_liters=
                selected.fuel_liters,

            estimated_fuel_saving_liters=
                float(
                    saving_liters
                ),

            estimated_fuel_saving_pct=
                float(
                    saving_pct
                ),

            candidate_results=
                candidates,

            reason=reason,
        )

    # ========================================================
    # SIMPLE RESULT
    # ========================================================

    def _simple_result(
        self,
        mode: str,
        actual_speed_kmh: float,
        reason: str,
        hill_detected: bool = False,
    ) -> SpeedRecommendation:

        return SpeedRecommendation(
            mode=mode,

            actual_speed_kmh=
                actual_speed_kmh,

            recommended_speed_kmh=
                actual_speed_kmh,

            speed_delta_kmh=0.0,

            hill_detected=
                hill_detected,

            hill_start_distance_m=None,
            hill_end_distance_m=None,

            hill_length_m=0.0,

            hill_mean_slope_pct=0.0,
            hill_max_slope_pct=0.0,

            baseline_fuel_liters=None,
            optimized_fuel_liters=None,

            estimated_fuel_saving_liters=0.0,
            estimated_fuel_saving_pct=0.0,

            candidate_results=[],

            reason=reason,
        )