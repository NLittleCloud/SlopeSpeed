from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSplitter, QTabWidget, QVBoxLayout, QWidget

from .widgets import (
    FuelWidget,
    MapWidget,
    RouteSearchWidget,
    RouteTab,
    SlopeWidget,
    SpeedWidget,
    StatusWidget,
    VehicleTab,
)


class LeftPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()

        self.setMinimumWidth(300)
        self.setMaximumWidth(450)

        self.layout = QVBoxLayout(self)
        self.route_search_widget = RouteSearchWidget()
        self.status_widget = StatusWidget()
        self.speed_widget = SpeedWidget()
        self.slope_widget = SlopeWidget()
        self.fuel_widget = FuelWidget()

        self.layout.addWidget(self.status_widget)
        self.layout.addWidget(self.speed_widget)
        self.layout.addWidget(self.slope_widget)
        self.layout.addWidget(self.fuel_widget)
        self.layout.addStretch()
        self.layout.addWidget(self.route_search_widget)


class RightPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()

        self.layout = QVBoxLayout(self)
        self.vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        self.map_widget = MapWidget()
        self.bottom_tabs = QTabWidget()
        self.vehicle_tab = VehicleTab()
        self.route_tab = RouteTab()

        self.bottom_tabs.addTab(self.vehicle_tab, "Транспортное средство")
        self.bottom_tabs.addTab(self.route_tab, "Маршрут")

        self.vertical_splitter.addWidget(self.map_widget)
        self.vertical_splitter.addWidget(self.bottom_tabs)
        self.vertical_splitter.setSizes([600, 250])
        self.vertical_splitter.setStretchFactor(0, 1)
        self.vertical_splitter.setStretchFactor(1, 0)
        self.layout.addWidget(self.vertical_splitter)
