"""Laboratory 2 UI. All plots and route data work without network access."""
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .model import compare, load_catalog, scenarios

# Поставьте False, чтобы убрать график скорости из второй лабораторной.
# На расчёт маршрутов, топлива и времени этот переключатель не влияет.
SHOW_SPEED_PLOT = True


class RouteComparisonWidget(QWidget):
    def __init__(self, vehicle, parent=None):
        super().__init__(parent)
        self.vehicle = vehicle
        self.manifest, self.routes = load_catalog()
        self.results = []
        self.colors = ["#2078cc", "#dd8530", "#36a080", "#af63c6", "#d65165"]
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Пять фиксированных маршрутов A → Б по данным 24_ELP. Геометрия и высоты — из датасета; "
            "платные участки, тарифы и ограничения скорости — учебные допущения. Поиск маршрутов и интернет не используются.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        top = QHBoxLayout()
        settings = QGroupBox("Условия сравнения")
        form = QFormLayout(settings)
        self.fuel_price = self._number(0, 1000, 75, " ₽/л")
        self.toll_factor = self._number(0, 10, 1, " ×")
        self.time_price = self._number(0, 10000, 0, " ₽/ч")
        self.deadline = self._number(0, 24, 0, " ч")
        self.deadline.setSpecialValueText("Без ограничения")
        self.cargo = self._number(0, 60000, vehicle.cargo_mass_kg, " кг")
        self.criterion = QComboBox()
        for name, value in [("Минимум затрат", "cost"), ("Минимум топлива", "fuel"), ("Минимум времени", "time")]:
            self.criterion.addItem(name, value)
        for label, control in [("Топливо", self.fuel_price), ("Множитель тарифов", self.toll_factor),
                               ("Стоимость времени", self.time_price), ("Максимум времени", self.deadline),
                               ("Масса груза", self.cargo), ("Критерий", self.criterion)]:
            form.addRow(label, control)
        buttons = QHBoxLayout()
        run = QPushButton("Сравнить 5 маршрутов")
        run.clicked.connect(self.recalculate)
        export = QPushButton("Экспорт CSV")
        export.clicked.connect(self.export_csv)
        buttons.addWidget(run)
        buttons.addWidget(export)
        form.addRow(buttons)
        top.addWidget(settings, 1)
        self.summary = QLabel("Нажмите «Сравнить 5 маршрутов» для расчёта.")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        top.addWidget(self.summary, 2)
        layout.addLayout(top)
        self.table = QTableWidget(0, 11)
        self.table.setHorizontalHeaderLabels([
            "Маршрут", "км", "Платно, км", "Средняя, км/ч", "Время, ч", "Топливо, л",
            "Топливо, ₽", "Дорога, ₽", "Деньги, ₽", "С временем, ₽", "Лимит"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self.show_selected)
        self.table.setMinimumHeight(190)
        layout.addWidget(self.table)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.map_plot = pg.PlotWidget(title="Геометрия маршрутов • A → Б")
        self.map_plot.setLabel("bottom", "Восток от A", units="км")
        self.map_plot.setLabel("left", "Север от A", units="км")
        self.map_plot.setAspectLocked(True)
        self.map_plot.addLegend()
        split.addWidget(self.map_plot)
        tabs = QTabWidget()
        self.height_plot = pg.PlotWidget(title="Профиль высоты • база 100 м")
        self.speed_plot = pg.PlotWidget(title="Скорость с корректировкой по подъёмам") if SHOW_SPEED_PLOT else None
        self.cost_plot = pg.PlotWidget(title="Накопленные денежные затраты")
        plot_specs = [(self.height_plot, "Высота", "м")]
        if self.speed_plot is not None:
            self.speed_plot.addLegend()
            plot_specs.append((self.speed_plot, "Скорость", "км/ч"))
        plot_specs.append((self.cost_plot, "Затраты", "₽"))
        for plot, title, unit in plot_specs:
            plot.setLabel("bottom", "Расстояние", units="км")
            plot.setLabel("left", title, units=unit)
            plot.showGrid(x=True, y=True, alpha=.15)
            tabs.addTab(plot, title)
        split.addWidget(tabs)
        layout.addWidget(split, 1)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.details)
        self.draw_map()
        self.details.setText("Общие точки A и Б не привязаны к названиям городов. Стыки дорог до 25 м — допущение связности; "
                             "направления движения и доступность поворотов в исходном наборе не проверяются.")
        for control in (self.fuel_price, self.toll_factor, self.time_price, self.deadline, self.cargo):
            control.valueChanged.connect(self.parameters_changed)
        self.criterion.currentIndexChanged.connect(self.parameters_changed)

    def showEvent(self, event):
        super().showEvent(event)
        if not self.results:
            self.recalculate()

    def parameters_changed(self, *_):
        if self.results:
            self.summary.setText("Параметры изменены. Нажмите «Сравнить 5 маршрутов». "
                                 "Таблица, графики и экспорт пока относятся к предыдущему расчёту.")

    @staticmethod
    def _number(minimum, maximum, value, suffix):
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(2)
        widget.setValue(value)
        widget.setSuffix(suffix)
        return widget

    def draw_map(self, selected=None):
        self.map_plot.clear()
        origin = self.manifest["start"]
        for rid, route in self.routes.items():
            x = (route.lon.to_numpy(float)-origin["lon"]) * 111.32 * np.cos(np.radians(origin["lat"]))
            y = (route.lat.to_numpy(float)-origin["lat"]) * 111.32
            self.map_plot.plot(x, y, pen=pg.mkPen(self.colors[rid-1], width=4 if rid == selected else 1.5),
                               name=f"Маршрут {rid}")
        if selected is not None:
            route = self.routes[selected]
            paid = route.toll_rub_km.to_numpy() > 0
            x = (route.lon.to_numpy(float)-origin["lon"]) * 111.32 * np.cos(np.radians(origin["lat"]))
            y = (route.lat.to_numpy(float)-origin["lat"]) * 111.32
            self.map_plot.plot(x[paid], y[paid], pen=None, symbol="o", symbolSize=3,
                               symbolBrush="#dd8530", symbolPen=None, name="Платные участки")
        end = self.manifest["end"]
        end_x = (end["lon"]-origin["lon"]) * 111.32 * np.cos(np.radians(origin["lat"]))
        end_y = (end["lat"]-origin["lat"]) * 111.32
        self.map_plot.plot([0, end_x], [0, end_y], pen=None, symbol="o", symbolSize=10, symbolBrush="#172433")
        for text, x, y in [("A", 0, 0), ("Б", end_x, end_y)]:
            label = pg.TextItem(text, color="#172433", anchor=(0, 1))
            label.setPos(x, y)
            self.map_plot.addItem(label)

    def recalculate(self):
        try:
            # A copy of the same lab-1 model; changing lab-2 cargo does not
            # mutate an already running lab-1 simulation.
            vehicle = replace(self.vehicle, cargo_mass_kg=self.cargo.value())
            trips = scenarios(tuple(sorted(asdict(vehicle).items())))
            self.results = compare(trips, self.fuel_price.value(), self.toll_factor.value(),
                                   self.time_price.value(), self.deadline.value(), self.criterion.currentData())
        except Exception as error:
            QMessageBox.warning(self, "Расчёт маршрутов", str(error))
            return
        self.table.setRowCount(0)
        for row, result in enumerate(self.results):
            self.table.insertRow(row)
            trip = result.trip
            values = [f"Маршрут {trip.route_id}", f"{trip.distance_km:.2f}", f"{trip.toll_km:.2f}",
                      f"{trip.average_speed_kmh:.1f}", f"{trip.hours:.2f}", f"{trip.fuel_l:.2f}",
                      f"{result.fuel_rub:.0f}", f"{result.toll_rub:.0f}", f"{result.cash_rub:.0f}",
                      f"{result.total_rub:.0f}", "Да" if result.feasible else "Превышен"]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if row == 0 and result.feasible:
                    item.setBackground(QColor("#dcf4e5"))
                elif not result.feasible:
                    item.setBackground(QColor("#ffe7e7"))
                self.table.setItem(row, col, item)
        feasible = [r for r in self.results if r.feasible]
        if feasible:
            best = feasible[0]
            self.summary.setText(
                f"Лучший по критерию «{self.criterion.currentText()}»: маршрут {best.trip.route_id}.\n"
                f"{best.trip.distance_km:.2f} км · {best.trip.hours:.2f} ч · {best.trip.fuel_l:.2f} л\n"
                f"Топливо {best.fuel_rub:.0f} ₽ + дорога {best.toll_rub:.0f} ₽ = {best.cash_rub:.0f} ₽.\n"
                f"С учётом стоимости времени: {best.total_rub:.0f} ₽.\n"
                "Исходная скорость — профиль demo_speed.csv из лабораторной 1, "
                "масштабированный по длине пути. Контроллер лабораторной 1 корректирует "
                "скорость перед подъёмами с учётом ограничений. Сравниваются 5 маршрутов.")
        else:
            self.summary.setText("Ни один маршрут не укладывается в заданное время. "
                                 "В таблице показаны расчётные поездки по всем маршрутам. Победителя нет.")
        self.snapshot_fuel_price = self.fuel_price.value()
        self.snapshot_toll_factor = self.toll_factor.value()
        self.snapshot_time_price = self.time_price.value()
        self.snapshot_criterion = self.criterion.currentData()
        self.snapshot_deadline = self.deadline.value()
        self.snapshot_cargo = self.cargo.value()
        self.table.selectRow(0)
        self.show_selected()

    def show_selected(self):
        row = self.table.currentRow()
        if not 0 <= row < len(self.results) or not hasattr(self, "snapshot_fuel_price"):
            return
        result = self.results[row]
        trip = result.trip
        route = self.routes[trip.route_id]
        profile = trip.profile
        self.draw_map(trip.route_id)
        for plot in (self.height_plot, self.cost_plot):
            plot.clear()
        self.height_plot.plot(profile.distance_km, profile.elevation_m, pen=pg.mkPen("#36a080", width=2))
        if self.speed_plot is not None:
            self.speed_plot.clear()
            self.speed_plot.plot(profile.distance_km, profile.baseline_speed_kmh,
                                 pen=pg.mkPen("#8996a4", width=1.5), name="Исходная скорость (профиль ЛР1)")
            self.speed_plot.plot(profile.distance_km, profile.speed_kmh,
                                 pen=pg.mkPen("#2078cc", width=2), name="Скорость с рекомендацией ЛР1")
            self.speed_plot.plot(profile.distance_km, profile.speed_limit_kmh,
                                 pen=pg.mkPen("#dd8530", width=1.5, style=Qt.PenStyle.DashLine),
                                 name="Ограничение участка")
        costs = profile.fuel_l * self.snapshot_fuel_price + profile.base_toll_rub * self.snapshot_toll_factor
        self.cost_plot.plot(profile.distance_km, costs, pen=pg.mkPen("#dd8530", width=2))
        # Mark actual charged portions, rather than drawing invented toll roads.
        paid = route.toll_rub_km.to_numpy() > 0
        self.height_plot.plot(route.distance_m.to_numpy()[paid]/1000,
                              profile.elevation_m.to_numpy()[paid], pen=None, symbol="o", symbolSize=3, symbolBrush="#dd8530", symbolPen=None)
        entry = next(e for e in self.manifest["routes"] if e["id"] == trip.route_id)
        self.details.setText(
            f"Маршрут {trip.route_id}: road_id {', '.join(map(str, entry['road_ids']))}. "
            f"Стыки: {entry['connector_km']*1000:.0f} м; максимальный шаг {entry['max_step_m']:.1f} м.\n"
            "Учебные платные зоны: road_id 22567, км 5–30 — 80 ₽/км; road_id 22557, км 10–35 — 120 ₽/км "
            f"(множитель {self.snapshot_toll_factor:g}). Оранжевые точки — платные участки. "
            "Скорость: до 90 км/ч на платных зонах, до 65 на остальных, до 25 на стыках. "
            "Уклон рассчитан по высотам с базой 100 м. Пробки и остановки не моделируются. "
            f"Контроллер лабораторной 1 применил корректировку перед подъёмами на {int(profile.hill_control.sum())} точках. "
            "Доступность поворотов и одностороннее движение не подтверждены исходными данными.")

    def export_csv(self):
        if not self.results:
            QMessageBox.information(self, "Экспорт", "Сначала выполните сравнение.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить сравнение", "route_comparison.csv", "CSV (*.csv)")
        if not path:
            return
        rows = [{"route": r.trip.route_id, "distance_km": r.trip.distance_km,
                 "average_speed_kmh": r.trip.average_speed_kmh, "time_h": r.trip.hours, "fuel_l": r.trip.fuel_l,
                 "speed_source": "Data/runtime/vehicle/demo_speed.csv (scaled by distance)",
                 "toll_km": r.trip.toll_km, "fuel_rub": r.fuel_rub, "toll_rub": r.toll_rub,
                 "cash_rub": r.cash_rub, "total_rub": r.total_rub, "feasible": r.feasible,
                 "fuel_price": self.snapshot_fuel_price, "toll_factor": self.snapshot_toll_factor,
                 "time_price": self.snapshot_time_price, "deadline_h": self.snapshot_deadline,
                 "cargo_kg": self.snapshot_cargo, "criterion": self.snapshot_criterion}
                for r in self.results]
        try:
            pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig", sep=";")
        except OSError as error:
            QMessageBox.warning(self, "Экспорт", str(error))
