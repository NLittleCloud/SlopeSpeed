from pathlib import Path

from PySide6.QtCore import Qt, QUrl, QRectF
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtGui import QColor, QFont, QPainter, QPen
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QComboBox,
    QDial,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class RouteSearchWidget(QGroupBox):
    def __init__(self) -> None:
        super().__init__("Демонстрация")

        self.route_combo = QComboBox()
        self.route_combo.addItem(
            "Маршрут 1 — 66 км",
            1,
        )
        self.route_combo.addItem(
            "Маршрут 2 — горный, 30 км",
            2,
        )

        self.start_button = QPushButton(
            "▶ Старт"
        )

        self.pause_button = QPushButton(
            "⏸ Пауза"
        )

        self.reset_button = QPushButton(
            "↺ Сброс"
        )

        self.speed_combo = QComboBox()

        for value in [1, 5, 10, 30]:
            self.speed_combo.addItem(
                f"{value}×",
                value,
            )

        self.speed_combo.setCurrentText(
            "10×"
        )

        self.buttons_layout = QHBoxLayout()
        self.buttons_layout.addWidget(
            self.start_button
        )
        self.buttons_layout.addWidget(
            self.pause_button
        )
        self.buttons_layout.addWidget(
            self.reset_button
        )

        self.layout = QVBoxLayout(self)

        self.layout.addWidget(
            QLabel("Маршрут:")
        )

        self.layout.addWidget(
            self.route_combo
        )

        self.layout.addLayout(
            self.buttons_layout
        )

        self.layout.addWidget(
            QLabel("Скорость симуляции:")
        )

        self.layout.addWidget(
            self.speed_combo
        )

class StatusWidget(QGroupBox):
    def __init__(self) -> None:
        super().__init__("Рекомендация")

        self.status_text = "Скорость соответствует рекомендации"
        self.status_label = QLabel(self.status_text)
        self.status_label.setWordWrap(True)

        self.layout = QVBoxLayout(self)
        self.layout.addWidget(self.status_label)

    def set_status(self, text: str) -> None:
        self.status_text = text
        self.status_label.setText(text)




class Speedometer(QWidget):
    """Speedometer: current speed arc + clearly visible recommended-speed marker."""

    def __init__(self, maximum_speed: int = 100) -> None:
        super().__init__()
        self.maximum_speed = maximum_speed
        self.speed = 0.0
        self.recommended_speed = 0.0
        self.setMinimumSize(250, 155)

    def set_speeds(self, speed: float, recommended_speed: float) -> None:
        self.speed = max(0.0, min(float(speed), float(self.maximum_speed)))
        self.recommended_speed = max(
            0.0, min(float(recommended_speed), float(self.maximum_speed))
        )
        self.update()

    def paintEvent(self, event) -> None:
        import math

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h * 0.82
        radius = min(w * 0.40, h * 0.72)
        start_deg, span_deg = 210.0, 240.0
        rect = QRectF(cx - radius, cy - radius, radius * 2, radius * 2)

        # Neutral background.
        pen = QPen(QColor("#DDE5EC"), 12)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(rect, int(-start_deg * 16), int(-span_deg * 16))

        # Current speed.
        current_fraction = self.speed / self.maximum_speed if self.maximum_speed else 0.0
        pen = QPen(QColor("#2387F3"), 12)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(
            rect,
            int(-start_deg * 16),
            int(-(span_deg * current_fraction) * 16),
        )

        # Ticks.
        for value in range(0, self.maximum_speed + 1, 10):
            f = value / self.maximum_speed
            angle = math.radians(start_deg + span_deg * f)
            x1 = cx + math.cos(angle) * (radius - 3)
            y1 = cy + math.sin(angle) * (radius - 3)
            tick_len = 12 if value % 20 == 0 else 7
            x2 = cx + math.cos(angle) * (radius - tick_len)
            y2 = cy + math.sin(angle) * (radius - tick_len)
            painter.setPen(QPen(QColor("#7E8D9C"), 2 if value % 20 == 0 else 1))
            painter.drawLine(int(x1), int(y1), int(x2), int(y2))

            if value % 20 == 0:
                tx = cx + math.cos(angle) * (radius - 28)
                ty = cy + math.sin(angle) * (radius - 28)
                painter.setPen(QColor("#667789"))
                painter.setFont(QFont("Segoe UI", 8))
                painter.drawText(
                    QRectF(tx - 18, ty - 10, 36, 20),
                    Qt.AlignmentFlag.AlignCenter,
                    str(value),
                )

        # Recommended speed marker: green triangle on the scale.
        rf = self.recommended_speed / self.maximum_speed if self.maximum_speed else 0.0
        ra = math.radians(start_deg + span_deg * rf)
        mx = cx + math.cos(ra) * (radius + 3)
        my = cy + math.sin(ra) * (radius + 3)
        ux, uy = math.cos(ra), math.sin(ra)
        px, py = -uy, ux
        tip = (mx - ux * 12, my - uy * 12)
        left = (mx + px * 7, my + py * 7)
        right = (mx - px * 7, my - py * 7)
        from PySide6.QtGui import QPolygonF
        from PySide6.QtCore import QPointF
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#20A66A"))
        painter.drawPolygon(QPolygonF([
            QPointF(*tip), QPointF(*left), QPointF(*right)
        ]))

        # Current speed in the center.
        painter.setPen(QColor("#172433"))
        font = QFont("Segoe UI", 29)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            QRectF(0, cy - 70, w, 46),
            Qt.AlignmentFlag.AlignCenter,
            f"{self.speed:.0f}",
        )
        painter.setPen(QColor("#718096"))
        painter.setFont(QFont("Segoe UI", 9))
        painter.drawText(
            QRectF(0, cy - 30, w, 22),
            Qt.AlignmentFlag.AlignCenter,
            "текущая, км/ч",
        )


class SpeedWidget(QGroupBox):
    def __init__(self) -> None:
        super().__init__("Скорость")

        self.current_speed = 0.0
        self.recommended_speed = 0.0
        self.maximum_speed = 100

        self.target_label = QLabel()
        self.target_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.target_label.setMinimumHeight(42)

        self.speedometer = Speedometer(self.maximum_speed)

        self.current_small = QLabel()
        self.current_small.setObjectName("mutedLabel")
        self.current_small.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(10, 12, 10, 10)
        self.layout.setSpacing(4)
        self.layout.addWidget(self.target_label)
        self.layout.addWidget(self.speedometer)
        self.layout.addWidget(self.current_small)

        self.update_values()

    def set_speeds(self, current_speed: float, recommended_speed: float) -> None:
        self.current_speed = float(current_speed)
        self.recommended_speed = float(recommended_speed)
        self.update_values()

    def update_values(self) -> None:
        difference = self.recommended_speed - self.current_speed
        self.speedometer.set_speeds(self.current_speed, self.recommended_speed)

        self.target_label.setText(
            f"ЦЕЛЕВАЯ СКОРОСТЬ   {self.recommended_speed:.0f} КМ/Ч"
        )
        self.target_label.setStyleSheet(
            """
            QLabel {
                color: #16734A;
                background: #E9F8F1;
                border: 1px solid #9BD7BB;
                border-radius: 9px;
                font-size: 16px;
                font-weight: 800;
                padding: 7px;
            }
            """
        )

        if abs(difference) < 0.5:
            diff_text = "скорость соответствует цели"
        elif difference > 0:
            diff_text = f"сейчас {self.current_speed:.0f} км/ч  ·  +{difference:.0f} км/ч до цели"
        else:
            diff_text = f"сейчас {self.current_speed:.0f} км/ч  ·  {difference:.0f} км/ч до цели"

        self.current_small.setText(diff_text)


class SlopeWidget(QGroupBox):
    def __init__(self) -> None:
        super().__init__("Что ждёт впереди")

        self.current_grade = 0.0
        self.future_grade = 0.0
        self.preview_distance = 0

        self.forecast_card = QLabel()
        self.forecast_card.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.forecast_card.setWordWrap(True)
        self.forecast_card.setMinimumHeight(76)

        self.forecast_detail = QLabel("")
        self.forecast_detail.setObjectName("mutedLabel")
        self.forecast_detail.setWordWrap(True)
        self.forecast_detail.hide()

        self.slope_chart = pg.PlotWidget()
        self.slope_chart.setMinimumHeight(165)
        self.slope_chart.setLabel("bottom", "Относительно машины", units="м")
        self.slope_chart.setLabel("left", "Уклон", units="%")
        self.slope_chart.showGrid(x=True, y=True, alpha=0.16)
        self.slope_chart.setXRange(-500, 1000, padding=0)
        self.slope_chart.setYRange(-20, 20, padding=0)
        self.slope_chart.disableAutoRange()

        # Passed road profile (left of x=0).
        self.history_curve = self.slope_chart.plot(
            [], [], pen=pg.mkPen("#8796A5", width=2.0)
        )

        # AI forecast (right of x=0).
        self.prediction_curve = self.slope_chart.plot(
            [], [], pen=pg.mkPen("#2387F3", width=2.7)
        )

        # Ground truth from the route dataset (right of x=0).
        # IMPORTANT: this curve is evaluation/visualization only.
        # It is not passed to Model2_2 or the speed controller.
        self.future_truth_curve = self.slope_chart.plot(
            [], [],
            pen=pg.mkPen(
                "#7C8792",
                width=2.0,
                style=Qt.PenStyle.DashLine,
            ),
        )

        # Horizontal zero-grade reference.
        self.zero_line = pg.InfiniteLine(
            pos=0.0, angle=0,
            pen=pg.mkPen("#9AA9B7", width=1, style=Qt.PenStyle.DashLine),
        )
        self.slope_chart.addItem(self.zero_line)

        # x=0 is always the vehicle's current position.
        self.current_position_line = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            pen=pg.mkPen("#E05252", width=2),
        )
        self.slope_chart.addItem(self.current_position_line)

        self.current_position_label = pg.TextItem(
            text="СЕЙЧАС",
            color="#C83E3E",
            anchor=(0.0, 1.0),
        )
        self.current_position_label.setPos(12, 19)
        self.slope_chart.addItem(self.current_position_label)

        self.current_grade_label = QLabel()
        self.current_grade_label.setObjectName("mutedLabel")

        self.profile_legend = QLabel(
            "Серый — факт   |   Синий — прогноз AI   |   Серый пунктир — будущий факт"
        )
        self.profile_legend.setObjectName("mutedLabel")
        self.profile_legend.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(10, 12, 10, 10)
        self.layout.setSpacing(7)
        self.layout.addWidget(self.forecast_card)
        self.layout.addWidget(self.forecast_detail)
        self.layout.addWidget(self.slope_chart)
        self.layout.addWidget(self.profile_legend)
        self.layout.addWidget(self.current_grade_label)

        self.forecast_card.hide()
        self.update_values()

    def _set_forecast_card(self, title, detail, fg, bg, border) -> None:
        self.forecast_card.setText(title if not detail else f"{title}\n{detail}")
        self.forecast_card.setStyleSheet(
            f"""
            QLabel {{
                color: {fg};
                background: {bg};
                border: 1px solid {border};
                border-radius: 10px;
                font-size: 16px;
                font-weight: 800;
                padding: 9px;
            }}
            """
        )

    def set_grades(
        self,
        current_grade: float,
        future_grade: float,
        preview_distance: int,
    ) -> None:
        self.current_grade = float(current_grade)
        self.future_grade = float(future_grade)
        self.preview_distance = int(preview_distance)
        self.update_values()

    def set_history(self, distances_m, slopes_pct) -> None:
        """Show the already travelled road profile to the left of x=0."""
        import numpy as np

        if distances_m is None or slopes_pct is None:
            self.history_curve.setData([], [])
            return

        x = np.asarray(distances_m, dtype=float).reshape(-1)
        y = np.asarray(slopes_pct, dtype=float).reshape(-1)
        valid = np.isfinite(x) & np.isfinite(y)

        if not valid.any():
            self.history_curve.setData([], [])
            return

        self.history_curve.setData(x[valid], y[valid])

    def set_future_truth(self, distances_m, slopes_pct) -> None:
        """Show future route ground truth only for educational comparison."""
        import numpy as np

        if distances_m is None or slopes_pct is None:
            self.future_truth_curve.setData([], [])
            return

        x = np.asarray(distances_m, dtype=float).reshape(-1)
        y = np.asarray(slopes_pct, dtype=float).reshape(-1)

        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= 0.0)
            & (x <= 1000.0)
        )

        if not valid.any():
            self.future_truth_curve.setData([], [])
            return

        self.future_truth_curve.setData(x[valid], y[valid])

    def set_prediction(self, distances_m, slopes_pct) -> None:
        import numpy as np

        if slopes_pct is None:
            self.clear_prediction()
            return

        raw = np.asarray(slopes_pct, dtype=float).reshape(-1)
        finite = np.isfinite(raw)
        if not finite.any():
            self.clear_prediction()
            return

        y = raw[finite]
        x = np.linspace(10.0, 1000.0, len(y), dtype=float)

        self.prediction_curve.setData(x, y)
        self.slope_chart.setXRange(-500, 1000, padding=0)

        max_abs = float(np.nanmax(np.abs(y)))
        limit = 20.0 if max_abs <= 20.0 else min(50.0, max(25.0, max_abs * 1.10))
        self.slope_chart.setYRange(-limit, limit, padding=0)
        self.current_position_label.setPos(12, limit * 0.94)

        # Driver-oriented event detection.
        # Use a short moving average so a single noisy point does not become
        # "a steep hill". With 100 points / ~1000 m, window=7 is ~70 m.
        window = min(7, len(y))
        if window > 1:
            kernel = np.ones(window, dtype=float) / window
            smooth = np.convolve(y, kernel, mode="same")
        else:
            smooth = y

        up_i = int(np.argmax(smooth))
        down_i = int(np.argmin(smooth))
        up = float(smooth[up_i])
        down = float(smooth[down_i])

        if up >= 3.0 and up >= abs(down):
            dist = int(round(x[up_i] / 10.0) * 10)
            adjective = "КРУТОЙ ПОДЪЁМ" if up >= 6.0 else "ПОДЪЁМ"
            self.forecast_card.show()
            self._set_forecast_card(
                f"{adjective} {up:+.1f} %  ·  через ~{dist} м",
                "",
                "#9A5A00", "#FFF4DC", "#F1C36D",
            )
            self.forecast_detail.hide()
        elif down <= -3.0:
            dist = int(round(x[down_i] / 10.0) * 10)
            adjective = "КРУТОЙ СПУСК" if down <= -6.0 else "СПУСК"
            self.forecast_card.show()
            self._set_forecast_card(
                f"{adjective} {down:+.1f} %  ·  через ~{dist} м",
                "",
                "#1769AA", "#EAF5FF", "#9BCBF2",
            )
            self.forecast_detail.hide()
        else:
            self.forecast_card.hide()
            self.forecast_detail.hide()

    def clear_future_truth(self) -> None:
        self.future_truth_curve.setData([], [])

    def clear_prediction(self) -> None:
        self.prediction_curve.setData([], [])
        self.slope_chart.setXRange(-500, 1000, padding=0)
        self.slope_chart.setYRange(-20, 20, padding=0)
        self.current_position_label.setPos(12, 19)
        self.forecast_card.hide()
        self.forecast_detail.hide()

    def update_values(self) -> None:
        g = self.current_grade
        if g > 3.0:
            current_text = f"Сейчас: подъём {g:+.1f} %"
        elif g < -3.0:
            current_text = f"Сейчас: спуск {g:+.1f} %"
        else:
            current_text = f"Сейчас: уклон {g:+.1f} %"
        self.current_grade_label.setText(current_text)


class FuelWidget(QGroupBox):
    def __init__(self) -> None:
        super().__init__("Расход топлива")

        self.current_consumption = 0.0
        self.recommended_consumption = 0.0

        self.current_consumption_label = QLabel()
        self.recommended_consumption_label = QLabel()
        self.saving_label = QLabel()

        self.fuel_chart = pg.PlotWidget()
        self.fuel_chart.setMinimumHeight(155)
        self.fuel_chart.setLabel("bottom", "Последние", units="с")
        self.fuel_chart.setLabel("left", "л/100 км")
        self.fuel_chart.showGrid(x=True, y=True, alpha=0.16)
        self.fuel_chart.setXRange(-120, 0, padding=0)
        self.fuel_chart.setYRange(0, 80, padding=0)
        self.fuel_chart.disableAutoRange()

        self.current_curve = self.fuel_chart.plot(
            [], [],
            pen=pg.mkPen("#556575", width=2.2),
        )
        self.recommended_curve = self.fuel_chart.plot(
            [], [],
            pen=pg.mkPen("#20A66A", width=2.2, style=Qt.PenStyle.DashLine),
        )

        self.layout = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(self.current_consumption_label)
        top.addStretch()
        top.addWidget(self.saving_label)
        self.layout.addLayout(top)

        self.layout.addWidget(self.recommended_consumption_label)
        self.layout.addWidget(self.fuel_chart)

        self.update_values()

    def set_consumption(
        self,
        current: float,
        recommended: float,
    ) -> None:
        self.current_consumption = float(current)
        self.recommended_consumption = float(recommended)
        self.update_values()

    def set_history(
        self,
        times_s,
        current_values,
        recommended_values,
    ) -> None:
        if not times_s:
            self.clear_history()
            return

        # Smooth only presentation; physical/runtime values are untouched.
        import numpy as np

        t = np.asarray(times_s, dtype=float)
        cur = np.asarray(current_values, dtype=float)
        rec = np.asarray(recommended_values, dtype=float)

        def smooth(values, window=15):
            if len(values) < 2:
                return values
            window = min(window, len(values))
            kernel = np.ones(window, dtype=float) / window
            padded = np.pad(values, (window - 1, 0), mode="edge")
            return np.convolve(padded, kernel, mode="valid")

        cur_s = smooth(cur)
        rec_s = smooth(rec)

        # Display as relative time so the graph does not rescale/jump.
        x = t - t[-1]
        mask = x >= -120

        self.current_curve.setData(x[mask], cur_s[mask])
        self.recommended_curve.setData(x[mask], rec_s[mask])

    def clear_history(self) -> None:
        self.current_curve.setData([], [])
        self.recommended_curve.setData([], [])

    def update_values(self) -> None:
        self.current_consumption_label.setText(
            f"<b>{self.current_consumption:.1f}</b> л/100 км"
        )
        self.recommended_consumption_label.setText(
            "При рекомендации: "
            f"<b>{self.recommended_consumption:.1f}</b> л/100 км"
        )

        if self.current_consumption > 0:
            saving = (
                (self.current_consumption - self.recommended_consumption)
                / self.current_consumption
                * 100.0
            )
        else:
            saving = 0.0

        if saving > 0.5:
            self.saving_label.setText(f"▼ {saving:.1f}%")
            self.saving_label.setStyleSheet(
                "color:#16734A; font-weight:700;"
            )
        elif saving < -0.5:
            self.saving_label.setText(f"▲ {abs(saving):.1f}%")
            self.saving_label.setStyleSheet(
                "color:#9A5A00; font-weight:700;"
            )
        else:
            self.saving_label.setText("≈ 0%")
            self.saving_label.setStyleSheet(
                "color:#718096; font-weight:700;"
            )


class MapWidget(QWebEngineView):
    def __init__(self) -> None:
        super().__init__()

        self.route_points = []
        self.vehicle_position = None
        self.current_route_index = 0

        self.web_page_loaded = False

        map_path = (
            Path(__file__)
            .resolve()
            .parents[1]
            / "map"
            / "map.html"
        )

        map_html = map_path.read_text(
            encoding="utf-8"
        )

        # Когда HTML полностью загрузился,
        # повторно отправляем маршрут.
        self.loadFinished.connect(
            self._on_load_finished
        )

        self.setHtml(
            map_html,
            QUrl(
                "https://tiles.openfreemap.org/"
            ),
        )

    # ============================================================
    # HTML LOADED
    # ============================================================

    def _on_load_finished(
        self,
        success: bool,
    ) -> None:

        if not success:
            print(
                "Map HTML loading failed"
            )
            return

        self.web_page_loaded = True

        print(
            "Map HTML loaded"
        )

        # HTML загрузился, но сама MapLibre style
        # может ещё грузиться.
        #
        # В map.html setRoute умеет сохранить
        # маршрут как pendingRoute до события map.load.

        if self.route_points:
            self._send_route_to_js()

        if self.vehicle_position is not None:

            lon, lat, heading = (
                self.vehicle_position
            )

            self.set_vehicle_position(
                lon,
                lat,
                heading,
            )

    # ============================================================
    # ROUTE
    # ============================================================

    def set_route(
        self,
        route_points,
    ) -> None:

        self.route_points = (
            route_points
        )

        self.current_route_index = 0

        # Если HTML ещё не загрузился,
        # просто сохраняем данные.
        #
        # _on_load_finished отправит их позже.

        if not self.web_page_loaded:
            return

        self._send_route_to_js()

    def _send_route_to_js(
        self,
    ) -> None:

        if not self.route_points:
            return

        import json

        data = json.dumps(
            self.route_points,
            ensure_ascii=False,
            allow_nan=False,
        )

        script = f"""
        if (typeof window.setRoute === 'function') {{
            window.setRoute({data});
        }}
        """

        self.page().runJavaScript(
            script
        )

    # ============================================================
    # VEHICLE
    # ============================================================

    def set_vehicle_position(
        self,
        lon: float,
        lat: float,
        heading: float = 0.0,
    ) -> None:

        self.vehicle_position = (
            float(lon),
            float(lat),
            float(heading),
        )

        if not self.web_page_loaded:
            return

        script = f"""
        if (
            typeof window.setVehiclePosition
            === 'function'
        ) {{
            window.setVehiclePosition(
                {float(lon)},
                {float(lat)},
                {float(heading)}
            );
        }}
        """

        self.page().runJavaScript(
            script
        )

    # ============================================================
    # PROGRESS
    # ============================================================

    def set_route_progress(
        self,
        route_index: int,
    ) -> None:

        self.current_route_index = int(
            route_index
        )

        if not self.web_page_loaded:
            return

        script = f"""
        if (
            typeof window.setRouteProgress
            === 'function'
        ) {{
            window.setRouteProgress(
                {self.current_route_index}
            );
        }}
        """

        self.page().runJavaScript(
            script
        )

    # ============================================================
    # RESET
    # ============================================================

    def reset_route(
        self,
    ) -> None:

        self.current_route_index = 0

        if not self.web_page_loaded:
            return

        script = """
        if (
            typeof window.resetRoute
            === 'function'
        ) {
            window.resetRoute();
        }
        """

        self.page().runJavaScript(
            script
        )


class VehicleTab(QWidget):
    def __init__(self) -> None:
        super().__init__()

        self.vehicle_mass = 0.0
        self.cargo_mass = 0.0

        self.vehicle_mass_label = QLabel()
        self.cargo_mass_label = QLabel()
        self.total_mass_label = QLabel()

        self.layout = QFormLayout(self)

        self.layout.addRow(
            "Тип:",
            QLabel("Демонстрационный грузовик"),
        )

        self.layout.addRow(
            "Масса ТС:",
            self.vehicle_mass_label,
        )

        self.layout.addRow(
            "Масса груза:",
            self.cargo_mass_label,
        )

        self.layout.addRow(
            "Полная масса:",
            self.total_mass_label,
        )

        self.update_values()

    def set_vehicle_values(
        self,
        vehicle_mass: float,
        cargo_mass: float,
    ) -> None:

        self.vehicle_mass = vehicle_mass
        self.cargo_mass = cargo_mass

        self.update_values()

    def update_values(self) -> None:

        total_mass = (
            self.vehicle_mass
            + self.cargo_mass
        )

        self.vehicle_mass_label.setText(
            f"{self.vehicle_mass:,.0f} кг"
        )

        self.cargo_mass_label.setText(
            f"{self.cargo_mass:,.0f} кг"
        )

        self.total_mass_label.setText(
            f"{total_mass:,.0f} кг"
        )


class RouteTab(QWidget):
    def __init__(self) -> None:
        super().__init__()

        self.total_distance = 0.0
        self.travelled_distance = 0.0
        self.elapsed_time = "00:00:00"

        self.trip_progress = QProgressBar()
        self.trip_progress.setRange(0, 100)

        self.total_distance_label = QLabel()
        self.elapsed_time_label = QLabel()
        self.travelled_distance_label = QLabel()
        self.remaining_distance_label = QLabel()

        self.elevation_chart = pg.PlotWidget()
        self.elevation_chart.setMinimumHeight(170)
        self.elevation_chart.setLabel("bottom", "Расстояние", units="км")
        self.elevation_chart.setLabel("left", "Высота", units="м")
        self.elevation_chart.showGrid(x=True, y=True, alpha=0.15)

        self.elevation_curve = self.elevation_chart.plot(
            [], [],
            pen=pg.mkPen("#556575", width=2.0),
            fillLevel=None,
        )
        self.position_marker = self.elevation_chart.plot(
            [], [],
            pen=None,
            symbol="o",
            symbolSize=11,
            symbolBrush="#2387F3",
            symbolPen=pg.mkPen("#FFFFFF", width=2),
        )

        self._profile_x = []
        self._profile_y = []

        self.layout = QVBoxLayout(self)
        self.info_layout = QGridLayout()

        self.info_layout.addWidget(QLabel("Расстояние:"), 0, 0)
        self.info_layout.addWidget(self.total_distance_label, 0, 1)
        self.info_layout.addWidget(QLabel("Время в пути:"), 0, 2)
        self.info_layout.addWidget(self.elapsed_time_label, 0, 3)
        self.info_layout.addWidget(QLabel("Пройдено:"), 1, 0)
        self.info_layout.addWidget(self.travelled_distance_label, 1, 1)
        self.info_layout.addWidget(QLabel("Осталось:"), 1, 2)
        self.info_layout.addWidget(self.remaining_distance_label, 1, 3)

        self.layout.addWidget(self.trip_progress)
        self.layout.addLayout(self.info_layout)
        self.layout.addWidget(self.elevation_chart)

        self.update_values()

    def set_elevation_profile(self, distance_m, elevation_m) -> None:
        import numpy as np

        x = np.asarray(distance_m, dtype=float) / 1000.0
        y = np.asarray(elevation_m, dtype=float)

        self._profile_x = x
        self._profile_y = y
        self.elevation_curve.setData(x, y)

        if len(x):
            self.elevation_chart.setXRange(float(x.min()), float(x.max()), padding=0.01)
        if len(y):
            y_min = float(np.nanmin(y))
            y_max = float(np.nanmax(y))
            pad = max(5.0, (y_max - y_min) * 0.08)
            self.elevation_chart.setYRange(y_min - pad, y_max + pad, padding=0)

        self.elevation_chart.disableAutoRange()
        self._update_position_marker()

    def set_trip_values(
        self,
        total_distance: float,
        travelled_distance: float,
        elapsed_time: str,
    ) -> None:
        self.total_distance = float(total_distance)
        self.travelled_distance = float(travelled_distance)
        self.elapsed_time = elapsed_time
        self._update_position_marker()
        self.update_values()

    def _update_position_marker(self) -> None:
        if len(self._profile_x) == 0:
            self.position_marker.setData([], [])
            return

        import numpy as np

        x = float(self.travelled_distance)
        y = float(np.interp(x, self._profile_x, self._profile_y))
        self.position_marker.setData([x], [y])

    def update_values(self) -> None:
        remaining = max(
            self.total_distance - self.travelled_distance,
            0.0,
        )

        if self.total_distance > 0:
            progress = round(
                self.travelled_distance
                / self.total_distance
                * 100
            )
        else:
            progress = 0

        self.trip_progress.setValue(progress)
        self.total_distance_label.setText(
            f"{self.total_distance:.2f} км"
        )
        self.elapsed_time_label.setText(self.elapsed_time)
        self.travelled_distance_label.setText(
            f"{self.travelled_distance:.2f} км"
        )
        self.remaining_distance_label.setText(
            f"{remaining:.2f} км"
        )

