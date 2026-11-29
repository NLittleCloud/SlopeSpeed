"""Offline data integrity, economics, kinematics and Qt integration checks."""
from dataclasses import asdict
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from RouteCntrl.model import compare, load_catalog, scenarios
from runtime.vehicle import VehicleConfig


class RouteComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.routes = load_catalog()
        cls.trips = scenarios(tuple(sorted(asdict(VehicleConfig()).items())))

    def test_five_connected_routes_with_common_endpoints(self):
        self.assertEqual(len(self.routes), 5)
        reference = self.routes[1]
        for route in self.routes.values():
            self.assertGreater(route.distance_m.iloc[-1], 80000)
            self.assertTrue(np.isfinite(route[["lat", "lon", "z"]].to_numpy(float)).all())
            ds = np.diff(route.distance_m)
            self.assertTrue((ds > 0).all())
            self.assertLessEqual(ds.max(), 25.01)
            for index in (0, -1):
                np.testing.assert_allclose(route.iloc[index][["lat", "lon"]].to_numpy(float),
                                           reference.iloc[index][["lat", "lon"]].to_numpy(float), atol=1e-10)
        self.assertEqual(len({tuple(r.road_id.unique()) for r in self.routes.values()}), 5)

    def test_tariffs_consistent_for_shared_physical_points(self):
        import pandas as pd
        points = pd.concat(self.routes.values())
        points = points[~points.connector]
        self.assertEqual(points.groupby(["road_id", "point_id"]).toll_rub_km.nunique().max(), 1)
        for route in self.routes.values():
            self.assertTrue((route.toll_rub_km == 0).any())
            self.assertTrue((route.toll_rub_km > 0).any())

    def test_kinematics_and_energy(self):
        self.assertEqual(len(self.trips), 5)
        for trip in self.trips:
            profile = trip.profile
            v = profile.speed_kmh.to_numpy() / 3.6
            ds = np.diff(profile.distance_km.to_numpy()) * 1000
            acceleration = np.diff(v**2) / (2*ds)
            self.assertLessEqual(acceleration.max(), .500001)
            self.assertGreaterEqual(acceleration.min(), -.800001)
            self.assertEqual(v[0], 0)
            self.assertEqual(v[-1], 0)
            self.assertTrue((profile.speed_kmh <= profile.speed_limit_kmh + 1e-8).all())
            self.assertTrue((np.diff(profile.fuel_l) >= 0).all())
            self.assertGreater(trip.fuel_l, 0)
            self.assertAlmostEqual(profile.hours.iloc[-1], trip.hours)

    def test_shared_hill_controller_changes_actual_trip(self):
        from RouteCntrl.model import hill_speed_targets
        corrected = [t for t in self.trips if t.profile.hill_control.any()]
        self.assertTrue(corrected)
        self.assertTrue(any((t.profile.speed_kmh > t.profile.baseline_speed_kmh + .1).any() for t in corrected))
        distance = np.arange(0., 2010., 10.)
        targets, active = hill_speed_targets(distance, np.zeros(len(distance)),
                                             np.full(len(distance), 65.), 55., VehicleConfig())
        np.testing.assert_allclose(targets, 55.)
        self.assertFalse(active.any())
        # Even if an optimiser asks to accelerate, a lower limit anywhere
        # across preparation/uphill must take precedence.
        trip = corrected[0]
        route = self.routes[trip.route_id]
        targets, active = hill_speed_targets(route.distance_m.to_numpy(float),
                                             trip.profile.elevation_m.to_numpy(),
                                             np.full(len(route), 45.), 45., VehicleConfig())
        self.assertLessEqual(targets.max(), 45.)
        self.assertFalse(active.any())

    def test_economics_and_deadlines(self):
        paid = compare(self.trips)
        free = compare(self.trips, toll_factor=0)
        self.assertNotEqual(paid[0].trip.route_id, free[0].trip.route_id)
        for result in paid:
            self.assertAlmostEqual(result.cash_rub, result.trip.fuel_l * 75 + result.toll_rub)
        for result in compare(self.trips, time_price=800):
            self.assertAlmostEqual(result.total_rub, result.cash_rub + result.trip.hours*800)
        self.assertTrue(all(not r.feasible for r in compare(self.trips, max_hours=1)))
        mixed = compare(self.trips, max_hours=2)
        self.assertTrue(mixed[0].feasible)
        self.assertTrue(any(not r.feasible for r in mixed))
        with self.assertRaises(ValueError):
            compare(self.trips, fuel_price=float("nan"))

    def test_widget_and_infeasible_state(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from PySide6.QtGui import QFont, QFontDatabase
        import pyqtgraph as pg
        from RouteCntrl.widget import RouteComparisonWidget
        app = QApplication.instance() or QApplication([])
        # Windows offscreen Qt has no system font discovery.
        font = Path("C:/Windows/Fonts/segoeui.ttf")
        if font.exists():
            QFontDatabase.addApplicationFont(str(font))
            app.setFont(QFont("Segoe UI", 10))
        pg.setConfigOptions(background="white", foreground="#526273")
        widget = RouteComparisonWidget(VehicleConfig())
        widget.resize(1400, 950)
        widget.recalculate()
        self.assertEqual(widget.table.rowCount(), 5)
        self.assertIsNotNone(widget.speed_plot)
        self.assertEqual(len(widget.speed_plot.listDataItems()), 3)
        self.assertEqual(widget.table.horizontalHeaderItem(3).text(), "Средняя, км/ч")
        self.assertIn("Лучший", widget.summary.text())
        widget.deadline.setValue(1)
        widget.recalculate()
        self.assertIn("Победителя нет", widget.summary.text())
        widget.deadline.setValue(0)
        widget.recalculate()
        widget.show()
        app.processEvents()
        # Optional render for visual inspection, not a runtime dependency.
        if os.environ.get("ROUTE_QA_IMAGE"):
            widget.grab().save(os.environ["ROUTE_QA_IMAGE"])
        widget.close()

    def test_baseline_speed_uses_first_lab_csv(self):
        from RouteCntrl.model import lab1_speed_profile, feasible_velocity
        for trip in self.trips:
            profile = trip.profile
            distance = profile.distance_km.to_numpy()*1000
            expected = feasible_velocity(lab1_speed_profile(distance),
                                         profile.speed_limit_kmh.to_numpy(), distance)*3.6
            np.testing.assert_allclose(profile.baseline_speed_kmh, expected)
            self.assertAlmostEqual(trip.average_speed_kmh, trip.distance_km/trip.hours)

    def test_shell_has_two_tabs_and_pauses_first_lab(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication, QWidget
        from ui.widgets.main_window import MainWindow
        app = QApplication.instance() or QApplication([])
        # Avoid instantiating the first lab's web map or loading its ML assets.
        with patch("ui.widgets.panels.MapWidget", QWidget), patch.object(MainWindow, "load_route"):
            window = MainWindow()
        self.assertEqual(window.lab_tabs.count(), 2)
        self.assertIs(window.lab_tabs.widget(1), window.route_comparison)
        self.assertIs(window.vehicle, window.route_comparison.vehicle)
        window.timer.start(1000)
        window.lab_tabs.setCurrentIndex(1)
        self.assertFalse(window.timer.isActive())
        window.close()


if __name__ == "__main__":
    unittest.main()
