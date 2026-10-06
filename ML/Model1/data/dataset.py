from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


from ML.project_paths import EVALUATION_DATA, TRAINING_DATA

POINTS_PATH = TRAINING_DATA / "shared" / "eligible_road_points.parquet"
WINDOW_PATHS = {
    "train": TRAINING_DATA / "model1" / "train_windows.parquet",
    "val": TRAINING_DATA / "model1" / "val_windows.parquet",
    "test": EVALUATION_DATA / "model1_test_windows.parquet",
}

REQUIRED_POINT_COLUMNS = {"global_road_id", "district_id", "point_id", "z"}
REQUIRED_WINDOW_COLUMNS = {
    "sample_id",
    "global_road_id",
    "district_id",
    "split",
    "segment_id",
    "gap_size",
    "before_start_point_id",
    "before_end_point_id",
    "gap_start_point_id",
    "gap_end_point_id",
    "after_start_point_id",
    "after_end_point_id",
    "gap_max_turn_deg",
    "gap_turn_category",
    "context_before_points",
    "context_after_points",
}


@dataclass
class RouteSample:
    """Один искусственный пропуск и его исходные точки."""

    sample_id: str
    global_road_id: str
    district_id: str
    split: str
    segment_id: int
    gap_size: int
    gap_max_turn_deg: float
    gap_turn_category: str
    context_before_points: int
    context_after_points: int
    before_start_point_id: int
    before_end_point_id: int
    gap_start_point_id: int
    gap_end_point_id: int
    after_start_point_id: int
    after_end_point_id: int
    before: pd.DataFrame
    gap: pd.DataFrame
    after: pd.DataFrame


class RouteWindowLoader:
    """Загружает подготовленные Parquet и извлекает отдельные окна маршрута."""

    def __init__(
        self,
        split: str,
        points_path: Path | None = None,
        windows_path: Path | None = None,
    ) -> None:
        if (points_path is None) != (windows_path is None):
            raise ValueError("points_path и windows_path должны задаваться вместе")
        if points_path is None and split not in WINDOW_PATHS:
            allowed = ", ".join(WINDOW_PATHS)
            raise ValueError(f"Неизвестный split {split!r}. Допустимые значения: {allowed}")

        self.split = split
        self.points_path = POINTS_PATH if points_path is None else Path(points_path)
        self.windows_path = WINDOW_PATHS[split] if windows_path is None else Path(windows_path)
        self._validate_files_and_schemas()

        # Arrow-backed столбцы заметно уменьшают память для повторяющихся строковых ID.
        self.windows = pd.read_parquet(
            self.windows_path, engine="pyarrow", dtype_backend="pyarrow"
        )
        self.points = pd.read_parquet(
            self.points_path, engine="pyarrow", dtype_backend="pyarrow"
        )

        self._validate_loaded_data()
        self._windows_by_id = self.windows.set_index("sample_id", drop=False)
        self._road_slices = self._build_road_slices()
        self.points_memory_bytes = int(self.points.memory_usage(index=True, deep=True).sum())

    def _validate_files_and_schemas(self) -> None:
        if not self.points_path.is_file():
            raise FileNotFoundError(f"Не найден файл точек: {self.points_path}")
        if not self.windows_path.is_file():
            raise FileNotFoundError(f"Не найден файл окон: {self.windows_path}")

        point_columns = set(pq.ParquetFile(self.points_path).schema_arrow.names)
        window_columns = set(pq.ParquetFile(self.windows_path).schema_arrow.names)
        missing_points = REQUIRED_POINT_COLUMNS - point_columns
        missing_windows = REQUIRED_WINDOW_COLUMNS - window_columns
        if missing_points:
            raise ValueError(f"В points-файле отсутствуют столбцы: {sorted(missing_points)}")
        if missing_windows:
            raise ValueError(f"В windows-файле отсутствуют столбцы: {sorted(missing_windows)}")

    def _validate_loaded_data(self) -> None:
        if self.windows.empty:
            raise ValueError(f"Файл окон для split={self.split!r} пуст")
        if self.windows["sample_id"].isna().any():
            raise ValueError("В windows-файле обнаружен пустой sample_id")
        if not self.windows["sample_id"].is_unique:
            raise ValueError("sample_id в windows-файле не уникален")
        if not self.windows["split"].eq(self.split).all():
            raise ValueError(
                f"Windows-файл {self.windows_path.name} содержит другой split"
            )
        if self.points.empty:
            raise ValueError("Файл eligible_road_points.parquet пуст")

    def _build_road_slices(self) -> dict[str, tuple[int, int]]:
        """Создаёт компактный индекс начала и конца каждой дороги в DataFrame."""
        road_ids = self.points["global_road_id"]
        changes = road_ids.ne(road_ids.shift(1)).fillna(True).to_numpy(dtype=bool)
        starts = np.flatnonzero(changes)
        ends = np.r_[starts[1:], len(self.points)]
        identifiers = road_ids.iloc[starts].astype(str).tolist()

        if len(identifiers) != len(set(identifiers)):
            raise ValueError(
                "Точки одной global_road_id находятся в нескольких раздельных блоках"
            )
        return {
            road_id: (int(start), int(end))
            for road_id, start, end in zip(identifiers, starts, ends, strict=True)
        }

    def get_sample(self, sample_id: str) -> RouteSample:
        """Возвращает BEFORE, GAP/ground truth и AFTER для одного sample_id."""
        if sample_id not in self._windows_by_id.index:
            raise KeyError(
                f"sample_id={sample_id!r} не найден в {self.windows_path.name}"
            )

        metadata = self._windows_by_id.loc[sample_id]
        if isinstance(metadata, pd.DataFrame):
            raise RuntimeError(f"sample_id={sample_id!r} найден более одного раза")

        road_id = str(metadata["global_road_id"])
        if road_id not in self._road_slices:
            raise RuntimeError(
                f"sample_id={sample_id!r}: дорога {road_id!r} отсутствует в points-файле"
            )

        start, end = self._road_slices[road_id]
        road = self.points.iloc[start:end].sort_values("point_id", kind="stable")

        def select_part(first_point_id: int, last_point_id: int) -> pd.DataFrame:
            mask = road["point_id"].between(first_point_id, last_point_id, inclusive="both")
            # Возвращается небольшой независимый DataFrame со всеми исходными столбцами.
            return road.loc[mask].copy().reset_index(drop=True)

        sample = RouteSample(
            sample_id=str(metadata["sample_id"]),
            global_road_id=road_id,
            district_id=str(metadata["district_id"]),
            split=str(metadata["split"]),
            segment_id=int(metadata["segment_id"]),
            gap_size=int(metadata["gap_size"]),
            gap_max_turn_deg=float(metadata["gap_max_turn_deg"]),
            gap_turn_category=str(metadata["gap_turn_category"]),
            context_before_points=int(metadata["context_before_points"]),
            context_after_points=int(metadata["context_after_points"]),
            before_start_point_id=int(metadata["before_start_point_id"]),
            before_end_point_id=int(metadata["before_end_point_id"]),
            gap_start_point_id=int(metadata["gap_start_point_id"]),
            gap_end_point_id=int(metadata["gap_end_point_id"]),
            after_start_point_id=int(metadata["after_start_point_id"]),
            after_end_point_id=int(metadata["after_end_point_id"]),
            before=select_part(
                int(metadata["before_start_point_id"]),
                int(metadata["before_end_point_id"]),
            ),
            gap=select_part(
                int(metadata["gap_start_point_id"]),
                int(metadata["gap_end_point_id"]),
            ),
            after=select_part(
                int(metadata["after_start_point_id"]),
                int(metadata["after_end_point_id"]),
            ),
        )
        self.validate_sample(sample)
        return sample

    def validate_sample(self, sample: RouteSample) -> None:
        """Проверяет размеры, границы, последовательность и Z извлечённого окна."""
        prefix = f"sample_id={sample.sample_id!r}, road={sample.global_road_id!r}"

        if sample.split != self.split:
            raise ValueError(
                f"{prefix}: split sample={sample.split!r} не совпадает "
                f"с loader split={self.split!r}"
            )

        expected_lengths = {
            "BEFORE": (sample.before, sample.context_before_points),
            "GAP": (sample.gap, sample.gap_size),
            "AFTER": (sample.after, sample.context_after_points),
        }
        for part_name, (part, expected_length) in expected_lengths.items():
            if len(part) != expected_length:
                raise ValueError(
                    f"{prefix}: {part_name} содержит {len(part)} точек вместо "
                    f"{expected_length}"
                )
            if not part["global_road_id"].astype(str).eq(sample.global_road_id).all():
                raise ValueError(f"{prefix}: {part_name} содержит точки другой дороги")
            point_ids = part["point_id"].to_numpy(dtype=np.int64)
            if point_ids.size > 1 and np.any(np.diff(point_ids) != 1):
                raise ValueError(f"{prefix}: в {part_name} есть разрыв point_id")
            if part["z"].isna().any():
                raise ValueError(f"{prefix}: в {part_name} обнаружен NaN в Z")

        boundaries = [
            ("BEFORE start", sample.before.iloc[0]["point_id"], sample.before_start_point_id),
            ("BEFORE end", sample.before.iloc[-1]["point_id"], sample.before_end_point_id),
            ("GAP start", sample.gap.iloc[0]["point_id"], sample.gap_start_point_id),
            ("GAP end", sample.gap.iloc[-1]["point_id"], sample.gap_end_point_id),
            ("AFTER start", sample.after.iloc[0]["point_id"], sample.after_start_point_id),
            ("AFTER end", sample.after.iloc[-1]["point_id"], sample.after_end_point_id),
        ]
        for boundary_name, actual, expected in boundaries:
            if int(actual) != expected:
                raise ValueError(
                    f"{prefix}: {boundary_name}={actual}, ожидалось {expected}"
                )

        if sample.before_end_point_id + 1 != sample.gap_start_point_id:
            raise ValueError(f"{prefix}: разрыв между BEFORE и GAP")
        if sample.gap_end_point_id + 1 != sample.after_start_point_id:
            raise ValueError(f"{prefix}: разрыв между GAP и AFTER")

    @staticmethod
    def print_sample(sample: RouteSample) -> None:
        """Печатает компактное человекочитаемое описание окна."""
        print("=" * 50)
        print("ROUTE SAMPLE")
        print("=" * 50)
        print(f"sample_id: {sample.sample_id}")
        print(f"road: {sample.global_road_id}")
        print(f"district: {sample.district_id}")
        print(f"split: {sample.split}")
        print()
        print(f"gap_size: {sample.gap_size}")
        print(f"gap_turn: {sample.gap_max_turn_deg:.6f} deg")
        print(f"gap_category: {sample.gap_turn_category}")

        for title, part in (
            ("BEFORE", sample.before),
            ("GAP / GROUND TRUTH", sample.gap),
            ("AFTER", sample.after),
        ):
            print()
            print(title)
            print(f"points: {len(part)}")
            print(f"point_id: {int(part.iloc[0]['point_id'])} -> {int(part.iloc[-1]['point_id'])}")

        print()
        print("BOUNDARY COORDINATES")
        for title, row in (
            ("BEFORE END", sample.before.iloc[-1]),
            ("GAP START", sample.gap.iloc[0]),
            ("GAP END", sample.gap.iloc[-1]),
            ("AFTER START", sample.after.iloc[0]),
        ):
            print()
            print(f"{title}:")
            print(f"lat: {float(row['lat']):.8f}")
            print(f"lon: {float(row['lon']):.8f}")
            print(f"z: {float(row['z']):.6f}")
        print()
        print("VALIDATION: OK")
        print("=" * 50)


def main() -> None:
    loader = RouteWindowLoader(split="train")
    first_sample_id = str(loader.windows.iloc[0]["sample_id"])
    sample = loader.get_sample(first_sample_id)
    loader.print_sample(sample)

    print()
    print("CHECKS FOR ALL GAP SIZES")
    for gap_size in (30, 50, 70, 100, 150):
        matching = loader.windows.loc[loader.windows["gap_size"] == gap_size]
        if matching.empty:
            raise RuntimeError(f"В train windows нет примера gap_size={gap_size}")
        test_sample_id = str(matching.iloc[0]["sample_id"])
        loader.get_sample(test_sample_id)
        print(f"gap_size={gap_size}: OK")

    memory_mib = loader.points_memory_bytes / (1024**2)
    print()
    print(f"POINTS DATAFRAME MEMORY: {memory_mib:,.2f} MiB")


if __name__ == "__main__":
    main()
