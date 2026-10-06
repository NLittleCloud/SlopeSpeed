from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# При прямом запуске файла корень проекта отсутствует в sys.path.
if __package__:
    from ..data.dataset import RouteSample, RouteWindowLoader
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from ML.Model1.data.dataset import RouteSample, RouteWindowLoader


EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class BaselineMetrics:
    """Агрегированные ошибки линейного baseline относительно Ground Truth."""

    mean_horizontal_error_m: float
    median_horizontal_error_m: float
    max_horizontal_error_m: float
    mean_z_error_m: float
    median_z_error_m: float
    max_z_error_m: float


def build_linear_baseline(sample: RouteSample) -> pd.DataFrame:
    """Строит N внутренних точек только по известным границам BEFORE/AFTER."""
    if sample.gap_size <= 0:
        raise ValueError(f"sample_id={sample.sample_id}: gap_size должен быть положительным")
    if sample.before.empty or sample.after.empty:
        raise ValueError(
            f"sample_id={sample.sample_id}: BEFORE и AFTER должны содержать точки"
        )

    # Ground Truth sample.gap здесь принципиально не используется.
    point_a = sample.before.iloc[-1]
    point_b = sample.after.iloc[0]
    coordinates_a = point_a[["lat", "lon", "z"]].to_numpy(dtype=np.float64)
    coordinates_b = point_b[["lat", "lon", "z"]].to_numpy(dtype=np.float64)
    if not np.isfinite(coordinates_a).all() or not np.isfinite(coordinates_b).all():
        raise ValueError(f"sample_id={sample.sample_id}: границы содержат NaN/inf")

    # A и B не входят в пропуск: используются только внутренние доли i/(N+1).
    fractions = np.arange(1, sample.gap_size + 1, dtype=np.float64) / (
        sample.gap_size + 1
    )
    interpolated = coordinates_a + fractions[:, None] * (coordinates_b - coordinates_a)
    first_point_id = int(point_a["point_id"]) + 1

    return pd.DataFrame(
        {
            "point_id": np.arange(
                first_point_id,
                first_point_id + sample.gap_size,
                dtype=np.int64,
            ),
            "lat": interpolated[:, 0],
            "lon": interpolated[:, 1],
            "z": interpolated[:, 2],
        }
    )


def validate_baseline(sample: RouteSample, baseline: pd.DataFrame) -> None:
    """Проверяет количество, ID и географические значения baseline."""
    prefix = f"sample_id={sample.sample_id!r}, road={sample.global_road_id!r}"
    required_columns = {"point_id", "lat", "lon", "z"}
    missing = required_columns.difference(baseline.columns)
    if missing:
        raise ValueError(f"{prefix}: в baseline отсутствуют столбцы {sorted(missing)}")
    if len(baseline) != sample.gap_size:
        raise ValueError(
            f"{prefix}: baseline содержит {len(baseline)} точек вместо {sample.gap_size}"
        )

    point_ids = baseline["point_id"].to_numpy(dtype=np.int64)
    if point_ids.size > 1 and np.any(np.diff(point_ids) != 1):
        raise ValueError(f"{prefix}: point_id baseline идут не последовательно")

    expected_first = int(sample.before.iloc[-1]["point_id"]) + 1
    expected_last = int(sample.after.iloc[0]["point_id"]) - 1
    if int(point_ids[0]) != expected_first:
        raise ValueError(
            f"{prefix}: первый point_id={point_ids[0]}, ожидалось {expected_first}"
        )
    if int(point_ids[-1]) != expected_last:
        raise ValueError(
            f"{prefix}: последний point_id={point_ids[-1]}, ожидалось {expected_last}"
        )

    values = baseline[["lat", "lon", "z"]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{prefix}: baseline содержит NaN или бесконечность")

    point_a = sample.before.iloc[-1][["lat", "lon", "z"]].to_numpy(dtype=np.float64)
    point_b = sample.after.iloc[0][["lat", "lon", "z"]].to_numpy(dtype=np.float64)
    if np.allclose(values[0], point_a, rtol=0.0, atol=1e-12):
        raise ValueError(f"{prefix}: первая baseline-точка совпала с A")
    if np.allclose(values[-1], point_b, rtol=0.0, atol=1e-12):
        raise ValueError(f"{prefix}: последняя baseline-точка совпала с B")


def haversine_distance_m(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Векторизованно вычисляет расстояние между lat/lon в метрах."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    haversine_a = (
        np.sin(delta_phi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2
    )
    haversine_a = np.clip(haversine_a, 0.0, 1.0)
    central_angle = 2.0 * np.arctan2(
        np.sqrt(haversine_a), np.sqrt(1.0 - haversine_a)
    )
    return EARTH_RADIUS_M * central_angle


def evaluate_baseline(sample: RouteSample, baseline: pd.DataFrame) -> BaselineMetrics:
    """Сравнивает уже построенный baseline с реальным GAP/Ground Truth."""
    validate_baseline(sample, baseline)
    if len(sample.gap) != len(baseline):
        raise ValueError(
            f"sample_id={sample.sample_id}: размеры baseline и Ground Truth различаются"
        )

    truth_point_ids = sample.gap["point_id"].to_numpy(dtype=np.int64)
    baseline_point_ids = baseline["point_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(truth_point_ids, baseline_point_ids):
        raise ValueError(
            f"sample_id={sample.sample_id}: point_id baseline и Ground Truth не совпадают"
        )

    horizontal_errors = haversine_distance_m(
        baseline["lat"].to_numpy(dtype=np.float64),
        baseline["lon"].to_numpy(dtype=np.float64),
        sample.gap["lat"].to_numpy(dtype=np.float64),
        sample.gap["lon"].to_numpy(dtype=np.float64),
    )
    z_errors = np.abs(
        baseline["z"].to_numpy(dtype=np.float64)
        - sample.gap["z"].to_numpy(dtype=np.float64)
    )
    if not np.isfinite(horizontal_errors).all() or not np.isfinite(z_errors).all():
        raise ValueError(f"sample_id={sample.sample_id}: метрики содержат NaN/inf")

    return BaselineMetrics(
        mean_horizontal_error_m=float(horizontal_errors.mean()),
        median_horizontal_error_m=float(np.median(horizontal_errors)),
        max_horizontal_error_m=float(horizontal_errors.max()),
        mean_z_error_m=float(z_errors.mean()),
        median_z_error_m=float(np.median(z_errors)),
        max_z_error_m=float(z_errors.max()),
    )


def print_full_result(
    sample: RouteSample,
    baseline: pd.DataFrame,
    metrics: BaselineMetrics,
) -> None:
    """Печатает подробный результат для первого окна."""
    point_a = sample.before.iloc[-1]
    point_b = sample.after.iloc[0]
    print("=" * 50)
    print("LINEAR BASELINE")
    print("=" * 50)
    print(f"sample_id: {sample.sample_id}")
    print(f"road: {sample.global_road_id}")
    print(f"gap_size: {sample.gap_size}")
    print(f"gap_category: {sample.gap_turn_category}")
    print()
    print("KNOWN BOUNDARIES")
    print("A / BEFORE END:")
    print(f"lat: {float(point_a['lat']):.8f}")
    print(f"lon: {float(point_a['lon']):.8f}")
    print(f"z: {float(point_a['z']):.6f}")
    print("B / AFTER START:")
    print(f"lat: {float(point_b['lat']):.8f}")
    print(f"lon: {float(point_b['lon']):.8f}")
    print(f"z: {float(point_b['z']):.6f}")
    print()
    print("BASELINE")
    print(f"points: {len(baseline)}")
    print(f"point_id: {int(baseline.iloc[0]['point_id'])} -> {int(baseline.iloc[-1]['point_id'])}")
    print("GROUND TRUTH")
    print(f"points: {len(sample.gap)}")
    print(f"point_id: {int(sample.gap.iloc[0]['point_id'])} -> {int(sample.gap.iloc[-1]['point_id'])}")
    print()
    print("ERROR")
    print(f"Mean horizontal error: {metrics.mean_horizontal_error_m:.6f} m")
    print(f"Median horizontal error: {metrics.median_horizontal_error_m:.6f} m")
    print(f"Max horizontal error: {metrics.max_horizontal_error_m:.6f} m")
    print(f"Mean Z error: {metrics.mean_z_error_m:.6f} m")
    print(f"Median Z error: {metrics.median_z_error_m:.6f} m")
    print(f"Max Z error: {metrics.max_z_error_m:.6f} m")
    print()
    print("VALIDATION: OK")
    print("=" * 50)


def main() -> None:
    loader = RouteWindowLoader(split="train")
    first_sample_id = str(loader.windows.iloc[0]["sample_id"])
    first_sample = loader.get_sample(first_sample_id)
    first_baseline = build_linear_baseline(first_sample)
    validate_baseline(first_sample, first_baseline)
    first_metrics = evaluate_baseline(first_sample, first_baseline)
    print_full_result(first_sample, first_baseline, first_metrics)

    print()
    print("CHECKS FOR ALL GAP SIZES")
    for gap_size in (30, 50, 70, 100, 150):
        matching = loader.windows.loc[loader.windows["gap_size"] == gap_size]
        if matching.empty:
            raise RuntimeError(f"В train windows нет примера gap_size={gap_size}")
        sample = loader.get_sample(str(matching.iloc[0]["sample_id"]))
        baseline = build_linear_baseline(sample)
        validate_baseline(sample, baseline)
        metrics = evaluate_baseline(sample, baseline)
        print(f"gap_size={gap_size}")
        print(f"mean horizontal error: {metrics.mean_horizontal_error_m:.6f} m")
        print(f"max horizontal error: {metrics.max_horizontal_error_m:.6f} m")
        print(f"mean Z error: {metrics.mean_z_error_m:.6f} m")
        print("VALIDATION: OK")

    turning = loader.windows.loc[
        loader.windows["gap_turn_category"] == "turn_45_plus"
    ]
    if turning.empty:
        raise RuntimeError("В train windows нет окна категории turn_45_plus")
    turning_sample = loader.get_sample(str(turning.iloc[0]["sample_id"]))
    turning_baseline = build_linear_baseline(turning_sample)
    validate_baseline(turning_sample, turning_baseline)
    turning_metrics = evaluate_baseline(turning_sample, turning_baseline)
    print()
    print("TURN_45_PLUS SAMPLE")
    print(f"sample_id: {turning_sample.sample_id}")
    print(f"road: {turning_sample.global_road_id}")
    print(f"gap_size: {turning_sample.gap_size}")
    print(f"gap_max_turn_deg: {turning_sample.gap_max_turn_deg:.6f}")
    print(f"mean horizontal error: {turning_metrics.mean_horizontal_error_m:.6f} m")
    print(f"max horizontal error: {turning_metrics.max_horizontal_error_m:.6f} m")
    print(f"mean Z error: {turning_metrics.mean_z_error_m:.6f} m")
    print("VALIDATION: OK")


if __name__ == "__main__":
    main()
