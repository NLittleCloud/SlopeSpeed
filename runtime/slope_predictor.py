from __future__ import annotations

import numpy as np
import pandas as pd

from ML.Model2_Evaluation.contracts import EvaluationWindow
from ML.Model2_Evaluation.predictors.model2_2_v1_predictor import (
    Model2_2V1Predictor,
)


class RuntimeSlopePredictor:
    """
    Runtime-адаптер для замороженной Model2_2 v1.

    История:
        50 уже известных точек TxDOT.

    Будущее:
        100 точек (~1000 м), для которых известны
        только геометрия маршрута и Copernicus DEM.

    Будущие TxDOT z/dz/slope_pct модели НЕ передаются.
    """

    PAST_POINTS = 50
    FUTURE_POINTS = 100

    def __init__(self, device=None):
        self.predictor = Model2_2V1Predictor(
            device=device
        )

    @staticmethod
    def _check_finite(
        frame: pd.DataFrame,
        columns: list[str],
        name: str,
    ):
        for column in columns:
            if column not in frame.columns:
                raise ValueError(
                    f"{name}: missing column '{column}'"
                )

            values = frame[column].to_numpy(
                dtype=np.float64
            )

            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"{name}: column '{column}' "
                    f"contains NaN/Inf"
                )

    def can_predict(
        self,
        route: pd.DataFrame,
        current_index: int,
    ) -> bool:
        """
        Проверяет, можно ли построить прогноз
        из текущей точки маршрута.
        """

        if current_index < self.PAST_POINTS - 1:
            return False

        if (
            current_index + self.FUTURE_POINTS
            >= len(route)
        ):
            return False

        start = (
            current_index
            - self.PAST_POINTS
            + 1
        )

        end = (
            current_index
            + self.FUTURE_POINTS
            + 1
        )

        frame = route.iloc[
            start:end
        ]

        required = [
            "lat",
            "lon",
            "z_dem",
            "dem_dz",
            "dem_slope_30m",
            "dem_slope_100m",
        ]

        if len(frame) != (
            self.PAST_POINTS
            + self.FUTURE_POINTS
        ):
            return False

        for column in required:
            if column not in frame.columns:
                return False

            if not np.all(
                np.isfinite(
                    frame[column].to_numpy()
                )
            ):
                return False

        # В прошлом также должны быть реальные
        # измеренные данные профиля.
        past = frame.iloc[
            :self.PAST_POINTS
        ]

        for column in [
            "z",
            "dz",
            "slope_pct",
        ]:
            if column not in past.columns:
                return False

            if not np.all(
                np.isfinite(
                    past[column].to_numpy()
                )
            ):
                return False

        return True

    def predict(
        self,
        route: pd.DataFrame,
        current_index: int,
    ):
        """
        Возвращает прогноз Model2_2 на следующие
        100 точек (~1000 м).
        """

        if not self.can_predict(
            route,
            current_index,
        ):
            raise ValueError(
                "Model2_2 prediction is not available "
                f"at route index {current_index}"
            )

        start = (
            current_index
            - self.PAST_POINTS
            + 1
        )

        end = (
            current_index
            + self.FUTURE_POINTS
            + 1
        )

        frame = (
            route.iloc[start:end]
            .copy()
            .reset_index(drop=True)
        )

        past = (
            frame.iloc[
                :self.PAST_POINTS
            ]
            .copy()
            .reset_index(drop=True)
        )

        future = (
            frame.iloc[
                self.PAST_POINTS:
            ]
            .copy()
            .reset_index(drop=True)
        )

        # ====================================================
        # КРИТИЧЕСКИ ВАЖНО:
        # удаляем будущую истину TxDOT.
        # ====================================================

        future["z"] = 0.0
        future["dz"] = 0.0
        future["slope_pct"] = 0.0

        # Эти поля нужны общему builder'у датасета,
        # но НЕ являются входами нейросети.
        past["txdot_slope_30m"] = 0.0
        past["txdot_slope_100m"] = 0.0

        future["txdot_slope_30m"] = 0.0
        future["txdot_slope_100m"] = 0.0

        window = EvaluationWindow(
            window_id=(
                f"runtime_{current_index}"
            ),
            dataset_name="runtime_demo",
            district_id="24_ELP",
            global_road_id="demo_route",
            road_id="21471",
            segment_id=0,
            prediction_origin_distance_m=float(
                route.iloc[
                    current_index
                ]["distance_m"]
            ),
            past_points=past,
            future_points=future,
            metadata={
                "runtime": True,
                "current_index": int(
                    current_index
                ),
            },
        )

        prediction = self.predictor.predict(
            window
        )

        return prediction