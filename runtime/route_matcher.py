from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

ROUTE_PATH = (
    PROJECT_ROOT
    / "Data"
    / "runtime"
    / "routes"
    / "demo_route.parquet"
)

SPEED_PATH = (
    PROJECT_ROOT
    / "Data"
    / "runtime"
    / "vehicle"
    / "demo_speed.csv"
)


def calculate_travelled_distance(
    time_s: np.ndarray,
    speed_kmh: np.ndarray,
) -> np.ndarray:
    """
    Интегрирует скорость по времени.

    На выходе:
        travelled_distance_m[i]

    Это расстояние, которое автомобиль прошёл
    от начала поездки к моменту time_s[i].

    Используется метод трапеций.
    """

    time_s = np.asarray(
        time_s,
        dtype=np.float64,
    )

    speed_kmh = np.asarray(
        speed_kmh,
        dtype=np.float64,
    )

    if len(time_s) != len(speed_kmh):
        raise ValueError(
            "time_s and speed_kmh must have equal length"
        )

    if len(time_s) < 2:
        raise ValueError(
            "At least two speed samples are required"
        )

    dt = np.diff(time_s)

    if np.any(dt <= 0):
        raise ValueError(
            "time_s must be strictly increasing"
        )

    speed_m_s = (
        speed_kmh / 3.6
    )

    # Расстояние между двумя соседними временными
    # отсчётами методом трапеций.
    segment_distance = (
        (
            speed_m_s[:-1]
            + speed_m_s[1:]
        )
        * 0.5
        * dt
    )

    travelled_distance = np.zeros(
        len(time_s),
        dtype=np.float64,
    )

    travelled_distance[1:] = (
        np.cumsum(segment_distance)
    )

    return travelled_distance


def match_speed_to_route(
    route: pd.DataFrame,
    speed_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Сопоставляет временной ряд скорости с маршрутом
    через физически пройденное расстояние.

    Никаких point_id для связи не используется.

    speed:
        time_s -> speed_kmh

    integration:
        time_s -> travelled_distance_m

    route:
        distance_m -> lat/lon/z/...
    """

    route = route.copy()
    speed_data = speed_data.copy()

    # -----------------------------------------------------
    # Проверка входных данных
    # -----------------------------------------------------

    required_route_columns = {
        "distance_m",
        "lat",
        "lon",
    }

    missing = (
        required_route_columns
        - set(route.columns)
    )

    if missing:
        raise ValueError(
            f"Route missing columns: {sorted(missing)}"
        )

    required_speed_columns = {
        "time_s",
        "speed_kmh",
    }

    missing = (
        required_speed_columns
        - set(speed_data.columns)
    )

    if missing:
        raise ValueError(
            f"Speed data missing columns: {sorted(missing)}"
        )

    # -----------------------------------------------------
    # Сортировка
    # -----------------------------------------------------

    route = route.sort_values(
        "distance_m"
    ).reset_index(
        drop=True
    )

    speed_data = speed_data.sort_values(
        "time_s"
    ).reset_index(
        drop=True
    )

    # Начало маршрута приводим к 0 м.
    route_distance = (
        route["distance_m"].to_numpy(
            dtype=np.float64
        )
    )

    route_distance = (
        route_distance
        - route_distance[0]
    )

    # -----------------------------------------------------
    # Интегрируем скорость
    # -----------------------------------------------------

    travelled_distance = (
        calculate_travelled_distance(
            time_s=speed_data[
                "time_s"
            ].to_numpy(
                dtype=np.float64
            ),

            speed_kmh=speed_data[
                "speed_kmh"
            ].to_numpy(
                dtype=np.float64
            ),
        )
    )

    route_length = float(
        route_distance[-1]
    )

    # Из-за численной погрешности последняя точка
    # может отличаться на доли метра.
    travelled_distance = np.clip(
        travelled_distance,
        0.0,
        route_length,
    )

    # -----------------------------------------------------
    # Создаём результат
    # -----------------------------------------------------

    result = pd.DataFrame(
        {
            "time_s":
                speed_data["time_s"].to_numpy(),

            "speed_kmh":
                speed_data["speed_kmh"].to_numpy(),

            "distance_m":
                travelled_distance,
        }
    )

    # -----------------------------------------------------
    # Интерполяция данных маршрута
    # -----------------------------------------------------
    #
    # Машина может находиться, например, на 123.7 м,
    # а точки маршрута расположены через 10 м.
    #
    # Поэтому положение между точками интерполируем.
    # -----------------------------------------------------

    interpolated_columns = [
        "lat",
        "lon",
        "z",
        "slope_pct",
        "z_dem",
        "dem_slope_30m",
        "dem_slope_100m",
    ]

    for column in interpolated_columns:

        if column not in route.columns:
            continue

        values = route[
            column
        ].to_numpy(
            dtype=np.float64
        )

        # np.interp не умеет корректно работать
        # с NaN внутри исходного массива.
        valid = (
            np.isfinite(route_distance)
            & np.isfinite(values)
        )

        if np.count_nonzero(valid) < 2:
            result[column] = np.nan
            continue

        result[column] = np.interp(
            travelled_distance,
            route_distance[valid],
            values[valid],
        )

    return result


def load_matched_trip(
    route_path=ROUTE_PATH,
    speed_path=SPEED_PATH,
) -> pd.DataFrame:
    """
    Загружает маршрут и CAN-профиль скорости
    и возвращает сопоставленную поездку.

    По умолчанию используются файлы первого
    демонстрационного маршрута.

    GUI может передать другие пути, например
    demo_route_2.parquet и demo_speed_2.csv.
    """

    route = pd.read_parquet(
        route_path
    )

    speed_data = pd.read_csv(
        speed_path
    )

    return match_speed_to_route(
        route=route,
        speed_data=speed_data,
    )