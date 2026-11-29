import numpy as np
import pandas as pd

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QHBoxLayout,
    QMainWindow,
    QSplitter,
    QTabWidget,
    QWidget,
)

from runtime.trip_predictor import TripSlopePredictor
from runtime.vehicle import VehicleConfig

from .panels import LeftPanel, RightPanel


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)


ROUTES = {
    1: {
        "route": (
            PROJECT_ROOT
            / "Data"
            / "runtime"
            / "routes"
            / "demo_route.parquet"
        ),
        "speed": (
            PROJECT_ROOT
            / "Data"
            / "runtime"
            / "vehicle"
            / "demo_speed.csv"
        ),
    },

    2: {
        "route": (
            PROJECT_ROOT
            / "Data"
            / "runtime"
            / "routes"
            / "demo_route_2.parquet"
        ),
        "speed": (
            PROJECT_ROOT
            / "Data"
            / "runtime"
            / "vehicle"
            / "demo_speed_2.csv"
        ),
    },
}


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.setWindowTitle(
            "SlopeSpeedControl"
        )

        self.resize(
            1400,
            850,
        )

        self.setMinimumSize(
            1000,
            650,
        )


        # --------------------------------------------------
        # Visual theme
        # --------------------------------------------------

        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #F3F6F9;
                color: #172433;
                font-family: "Segoe UI";
                font-size: 12px;
            }

            QGroupBox {
                background-color: #FFFFFF;
                border: 1px solid #DCE4EB;
                border-radius: 10px;
                margin-top: 12px;
                padding-top: 10px;
                font-weight: 600;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 5px;
                color: #526273;
                font-weight: 700;
            }

            QLabel {
                background: transparent;
            }

            QLabel#mutedLabel, QLabel#sectionCaption {
                color: #718096;
                font-size: 11px;
            }

            QPushButton {
                background-color: #FFFFFF;
                border: 1px solid #CBD6E0;
                border-radius: 7px;
                padding: 7px 10px;
                color: #24384B;
                font-weight: 600;
            }

            QPushButton:hover {
                background-color: #EEF5FC;
                border-color: #8DBBE8;
            }

            QPushButton:pressed {
                background-color: #DCEEFF;
            }

            QComboBox {
                background-color: #FFFFFF;
                border: 1px solid #CBD6E0;
                border-radius: 7px;
                padding: 6px 8px;
                color: #24384B;
            }

            QComboBox QAbstractItemView {
                background: #FFFFFF;
                color: #24384B;
                selection-background-color: #E4F1FD;
            }

            QProgressBar {
                background-color: #E5EBF0;
                border: none;
                border-radius: 4px;
                min-height: 7px;
                max-height: 7px;
                text-align: right;
                color: #667789;
            }

            QProgressBar::chunk {
                background-color: #2387F3;
                border-radius: 4px;
            }

            QTabWidget::pane {
                border: 1px solid #DCE4EB;
                background-color: #FFFFFF;
            }

            QTabBar::tab {
                background-color: #F3F6F9;
                color: #667789;
                padding: 8px 14px;
                border: 1px solid #DCE4EB;
            }

            QTabBar::tab:selected {
                background-color: #FFFFFF;
                color: #172433;
                border-bottom: 2px solid #2387F3;
            }

            QSplitter::handle {
                background: #E1E7ED;
            }

            QScrollBar:vertical {
                background: #F3F6F9;
                width: 10px;
            }

            QScrollBar::handle:vertical {
                background: #C8D2DC;
                border-radius: 5px;
                min-height: 25px;
            }
        """)

        pg_config = {
            "background": "#FFFFFF",
            "foreground": "#657789",
            "antialias": True,
        }
        import pyqtgraph as pg
        pg.setConfigOptions(**pg_config)

        # --------------------------------------------------
        # UI
        # --------------------------------------------------

        self.central_widget = QWidget()

        self.main_layout = QHBoxLayout(
            self.central_widget
        )

        self.main_splitter = QSplitter(
            Qt.Orientation.Horizontal
        )

        self.left_panel = LeftPanel()
        self.right_panel = RightPanel()

        self.main_splitter.addWidget(
            self.left_panel
        )

        self.main_splitter.addWidget(
            self.right_panel
        )

        self.main_splitter.setSizes(
            [455, 945]
        )

        self.main_splitter.setStretchFactor(
            0,
            0,
        )

        self.main_splitter.setStretchFactor(
            1,
            1,
        )

        self.main_layout.addWidget(
            self.main_splitter
        )

        self.lab_tabs = QTabWidget()
        self.lab_tabs.addTab(self.central_widget, "Лабораторная 1 — управление скоростью")
        self.setCentralWidget(self.lab_tabs)

        # --------------------------------------------------
        # Runtime state
        # --------------------------------------------------

        self.trip_predictor = None

        self.current_trip_index = 0

        self.simulation_speed = 10

        self.vehicle = VehicleConfig()

        from RouteCntrl.widget import RouteComparisonWidget
        self.route_comparison = RouteComparisonWidget(self.vehicle)
        self.lab_tabs.addTab(self.route_comparison, "Лабораторная 2 — выбор маршрута")

        self.fuel_times = []
        self.fuel_current = []
        self.fuel_recommended = []

        # Heavy telemetry cards/plots do not need to redraw every simulated second.
        # Map and route progress still update every step.
        self.telemetry_refresh_steps = 1
        self._last_telemetry_index = -999

        # --------------------------------------------------
        # Timer
        #
        # CSV имеет шаг 1 секунда.
        # При 10x одна секунда поездки проходит
        # каждые 100 мс реального времени.
        # --------------------------------------------------

        self.timer = QTimer(self)

        self.timer.timeout.connect(
            self._simulation_step
        )
        self.lab_tabs.currentChanged.connect(
            lambda index: self.pause_simulation() if index == 1 else None
        )

        # --------------------------------------------------
        # Signals
        # --------------------------------------------------

        controls = (
            self.left_panel
            .route_search_widget
        )

        controls.start_button.clicked.connect(
            self.start_simulation
        )

        controls.pause_button.clicked.connect(
            self.pause_simulation
        )

        controls.reset_button.clicked.connect(
            self.reset_simulation
        )

        controls.route_combo.currentIndexChanged.connect(
            self.route_changed
        )

        controls.speed_combo.currentIndexChanged.connect(
            self.simulation_speed_changed
        )

        # --------------------------------------------------
        # Vehicle UI
        # --------------------------------------------------

        (
            self.right_panel
            .vehicle_tab
            .set_vehicle_values(
                vehicle_mass=
                    self.vehicle.vehicle_mass_kg,

                cargo_mass=
                    self.vehicle.cargo_mass_kg,
            )
        )

        # --------------------------------------------------
        # Initial route
        # --------------------------------------------------

        self.load_route(1)

    # ======================================================
    # ROUTE
    # ======================================================

    def load_route(
        self,
        route_number: int,
    ) -> None:

        self.timer.stop()

        self.current_trip_index = 0
        self._last_telemetry_index = -999

        config = ROUTES[
            route_number
        ]

        print()
        print("=" * 60)
        print(
            f"GUI: loading route {route_number}"
        )
        print("=" * 60)

        print(
            "Route:",
            config["route"],
        )

        print(
            "Speed:",
            config["speed"],
        )

        self.trip_predictor = TripSlopePredictor(
            route_path=config["route"],
            speed_path=config["speed"],
        )

        # --------------------------------------------------
        # Передаём весь маршрут в MapLibre ОДИН раз
        # --------------------------------------------------

        route_points = (
            self.trip_predictor
            .route[
                ["lon", "lat"]
            ]
            .to_numpy()
            .tolist()
        )

        self.right_panel.map_widget.set_route(
            route_points
        )

        # --------------------------------------------------
        # Профиль высоты маршрута
        # --------------------------------------------------

        route = self.trip_predictor.route

        if "z" in route.columns:
            valid = (
                pd.to_numeric(route["distance_m"], errors="coerce").notna()
                & pd.to_numeric(route["z"], errors="coerce").notna()
            )

            self.right_panel.route_tab.set_elevation_profile(
                route.loc[valid, "distance_m"].to_numpy(dtype=float),
                route.loc[valid, "z"].to_numpy(dtype=float),
            )

        # История расхода относится к конкретному маршруту.
        self.fuel_times.clear()
        self.fuel_current.clear()
        self.fuel_recommended.clear()
        self.left_panel.fuel_widget.clear_history()
        self.left_panel.slope_widget.clear_prediction()
        self.left_panel.slope_widget.clear_future_truth()

        self._update_ui()


    def route_changed(self) -> None:

        controls = (
            self.left_panel
            .route_search_widget
        )

        route_number = (
            controls
            .route_combo
            .currentData()
        )

        self.load_route(
            int(route_number)
        )

    # ======================================================
    # SIMULATION
    # ======================================================

    def start_simulation(self) -> None:

        if self.trip_predictor is None:
            return

        interval_ms = max(
            1,
            round(
                1000
                / self.simulation_speed
            ),
        )

        self.timer.start(
            interval_ms
        )

        self.left_panel.status_widget.set_status(
            "Движение"
        )

    def pause_simulation(self) -> None:

        self.timer.stop()

        self.left_panel.status_widget.set_status(
            "Пауза"
        )

    def reset_simulation(self) -> None:

        self.timer.stop()

        self.current_trip_index = 0
        self._last_telemetry_index = -999

        self.fuel_times.clear()
        self.fuel_current.clear()
        self.fuel_recommended.clear()

        self.left_panel.fuel_widget.clear_history()
        self.left_panel.slope_widget.clear_prediction()
        self.left_panel.slope_widget.clear_future_truth()

        self._update_ui()

        self.right_panel.map_widget.reset_route()

        self.left_panel.status_widget.set_status(
            "Готов к запуску"
        )

    def simulation_speed_changed(
        self,
    ) -> None:

        controls = (
            self.left_panel
            .route_search_widget
        )

        self.simulation_speed = int(
            controls
            .speed_combo
            .currentData()
        )

        if self.timer.isActive():

            interval_ms = max(
                1,
                round(
                    1000
                    / self.simulation_speed
                ),
            )

            self.timer.setInterval(
                interval_ms
            )

    def _simulation_step(
        self,
    ) -> None:

        if self.trip_predictor is None:
            return

        trip = self.trip_predictor.trip

        if (
            self.current_trip_index
            >= len(trip) - 1
        ):
            self.timer.stop()

            self.left_panel.status_widget.set_status(
                "Маршрут завершён"
            )

            return

        self.current_trip_index += 1

        self._update_ui()

    # ======================================================
    # UI UPDATE
    # ======================================================

    def _update_ui(
        self,
    ) -> None:

        if self.trip_predictor is None:
            return

        trip = self.trip_predictor.trip

        if trip.empty:
            return

        index = min(
            self.current_trip_index,
            len(trip) - 1,
        )

        row = trip.iloc[index]

        state = (
            self.trip_predictor
            .get_control_state(index)
        )

        telemetry_due = (
            index == 0
            or index >= len(trip) - 1
            or (index - self._last_telemetry_index) >= self.telemetry_refresh_steps
        )

        # --------------------------------------------------
        # MAP
        # --------------------------------------------------

        lon = float(
            state["lon"]
        )

        lat = float(
            state["lat"]
        )

        route_index = int(
            state["route_index"]
        )

        # Heading берём из точки маршрута.
        route_row = (
            self.trip_predictor
            .route
            .iloc[
                route_index
            ]
        )

        heading_value = route_row.get(
            "heading",
            0.0,
        )

        if (
            heading_value is None
            or pd.isna(heading_value)
        ):
            heading = 0.0
        else:
            heading = float(
                heading_value
            )


        self.right_panel.map_widget.set_vehicle_position(
            lon=lon,
            lat=lat,
            heading=heading,
        )

        self.right_panel.map_widget.set_route_progress(
            route_index
        )

        # --------------------------------------------------
        # Speed
        # --------------------------------------------------

        actual_speed = float(
            state.get(
                "actual_speed_kmh",
                row["speed_kmh"],
            )
        )

        recommended_speed = float(
            state.get(
                "recommended_speed_kmh",
                actual_speed,
            )
        )

        (
            self.left_panel
            .speed_widget
            .set_speeds(
                actual_speed,
                recommended_speed,
            )
        )

        # --------------------------------------------------
        # Slope + Model2_2 prediction
        # --------------------------------------------------

        current_slope = float(
            state.get(
                "current_slope_pct",
                row.get("slope_pct", 0.0),
            )
        )

        control = state.get("control")
        prediction = state.get("prediction")

        future_slope = current_slope
        preview_distance = 0

        if control is not None and getattr(control, "hill_detected", False):
            hill_start = getattr(control, "hill_start_distance_m", None)
            hill_mean = getattr(control, "hill_mean_slope_pct", None)

            if hill_start is not None:
                preview_distance = max(0, int(hill_start))

            if hill_mean is not None:
                future_slope = float(hill_mean)

        if telemetry_due:
            # Educational view: keep the already travelled road profile visible.
            # x=0 is the current vehicle position; negative x is the past.
            try:
                route_index = int(state.get("route_index", 0))
                route_df = self.trip_predictor.route

                current_route_distance = float(
                    self.trip_predictor.route_distance[route_index]
                )
                history_start_distance = max(
                    0.0,
                    current_route_distance - 500.0,
                )

                history_start_index = int(
                    np.searchsorted(
                        self.trip_predictor.route_distance,
                        history_start_distance,
                        side="left",
                    )
                )

                history_slice = route_df.iloc[
                    history_start_index:route_index + 1
                ]

                history_x = (
                    self.trip_predictor.route_distance[
                        history_start_index:route_index + 1
                    ]
                    - current_route_distance
                )

                history_y = pd.to_numeric(
                    history_slice["slope_pct"],
                    errors="coerce",
                ).to_numpy(dtype=float)

                self.left_panel.slope_widget.set_history(
                    history_x,
                    history_y,
                )

                # --------------------------------------------------
                # FUTURE GROUND TRUTH — EDUCATIONAL DISPLAY ONLY
                # --------------------------------------------------
                # This uses the known route dataset after the current
                # vehicle position so that the student can compare the
                # AI forecast with the actual profile. These values are
                # NOT sent to Model2_2 or to the speed controller.

                future_end_distance = min(
                    self.trip_predictor.total_route_distance_m,
                    current_route_distance + 1000.0,
                )

                future_end_index = int(
                    np.searchsorted(
                        self.trip_predictor.route_distance,
                        future_end_distance,
                        side="right",
                    )
                )

                future_slice = route_df.iloc[
                    route_index:future_end_index
                ]

                future_truth_x = (
                    self.trip_predictor.route_distance[
                        route_index:future_end_index
                    ]
                    - current_route_distance
                )

                future_truth_y = pd.to_numeric(
                    future_slice["slope_pct"],
                    errors="coerce",
                ).to_numpy(dtype=float)

                self.left_panel.slope_widget.set_future_truth(
                    future_truth_x,
                    future_truth_y,
                )

            except Exception:
                self.left_panel.slope_widget.set_history([], [])
                self.left_panel.slope_widget.clear_future_truth()

            (
                self.left_panel
                .slope_widget
                .set_grades(
                    current_grade=current_slope,
                    future_grade=future_slope,
                    preview_distance=preview_distance,
                )
            )

            if (
                state.get("prediction_available", False)
                and prediction is not None
            ):
                self.left_panel.slope_widget.set_prediction(
                    None,
                    np.asarray(prediction.prediction, dtype=float),
                )
            else:
                self.left_panel.slope_widget.clear_prediction()
                self.left_panel.slope_widget.clear_future_truth()

        # --------------------------------------------------
        # Fuel
        # --------------------------------------------------

        current_fuel = float(
            state.get(
                "current_fuel_l_per_100km",
                0.0,
            )
        )

        recommended_fuel = float(
            state.get(
                "recommended_fuel_l_per_100km",
                current_fuel,
            )
        )

        (
            self.left_panel
            .fuel_widget
            .set_consumption(
                current=current_fuel,
                recommended=recommended_fuel,
            )
        )

        # Храним историю один раз на каждый индекс поездки.
        time_s_for_history = float(row.get("time_s", index))

        if (
            not self.fuel_times
            or time_s_for_history > self.fuel_times[-1]
        ):
            self.fuel_times.append(time_s_for_history)
            self.fuel_current.append(current_fuel)
            self.fuel_recommended.append(recommended_fuel)

            # Для GUI достаточно последних 600 секунд.
            if len(self.fuel_times) > 600:
                self.fuel_times = self.fuel_times[-600:]
                self.fuel_current = self.fuel_current[-600:]
                self.fuel_recommended = self.fuel_recommended[-600:]

        if telemetry_due:
            self.left_panel.fuel_widget.set_history(
                self.fuel_times,
                self.fuel_current,
                self.fuel_recommended,
            )

        # --------------------------------------------------
        # Controller status
        # --------------------------------------------------

        mode = str(
            state.get(
                "control_mode",
                "MODEL_UNAVAILABLE",
            )
        )

        status_text = (
            self._mode_to_text(
                mode
            )
        )


        if telemetry_due:
            (
                self.left_panel
                .status_widget
                .set_status(
                    status_text
                )
            )

            self._last_telemetry_index = index

        # --------------------------------------------------
        # Route progress
        # --------------------------------------------------

        travelled_m = float(
            row.get(
                "distance_m",
                0.0,
            )
        )

        total_m = (
            self.trip_predictor
            .total_route_distance_m
        )

        time_s = float(
            row.get(
                "time_s",
                index,
            )
        )

        (
            self.right_panel
            .route_tab
            .set_trip_values(
                total_distance=
                    total_m / 1000.0,

                travelled_distance=
                    travelled_m / 1000.0,

                elapsed_time=
                    self._format_time(
                        time_s
                    ),
            )
        )

    # ======================================================
    # HELPERS
    # ======================================================

    @staticmethod
    def _format_time(
        seconds: float,
    ) -> str:

        total_seconds = int(
            round(seconds)
        )

        hours = (
            total_seconds
            // 3600
        )

        minutes = (
            total_seconds % 3600
        ) // 60

        secs = (
            total_seconds
            % 60
        )

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{secs:02d}"
        )

    @staticmethod
    def _mode_to_text(
        mode: str,
    ) -> str:

        names = {
            "MODEL_UNAVAILABLE":
                "Недостаточно данных для прогноза",

            "CRUISE":
                "Равномерное движение",

            "PRE_ACCELERATION":
                "Рекомендуется разгон перед подъёмом",

            "ON_HILL":
                "Движение на подъёме",

            "HILL_NO_ACCELERATION":
                "Подъём впереди — дополнительный разгон не требуется",

            "LOW_SPEED":
                "Низкая скорость",
        }

        return names.get(
            mode,
            mode,
        )
