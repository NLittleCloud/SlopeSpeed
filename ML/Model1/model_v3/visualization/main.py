from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from ML.Model1.model_v3.visualization.prepare_visualization_sample import prepare
from ML.Model1.model_v3.visualization.map_widget import MapWidget

HERE = Path(__file__).resolve().parent


def default_sample_id():
    import pandas as pd

    frame = pd.read_csv(HERE.parent / "evaluation/results/elp_v3_sample_metrics.csv")
    gain = frame.baseline_xy_mae_m - frame.v3_xy_mae_m
    return str(frame.loc[gain.idxmax(), "sample_id"])


class Window(QMainWindow):
    def __init__(self, d):
        super().__init__()
        metrics = d["metrics"]
        info = QLabel(
            f"{d['sample_id']} | {d['global_road_id']} | GAP {d['gap_size']} | {d['turn_category']}\nBaseline XY/Z: {metrics['baseline']['xy_mae_m']:.3f}/{metrics['baseline']['z_mae_m']:.3f} m | V2: {metrics['v2']['xy_mae_m']:.3f}/{metrics['v2']['z_mae_m']:.3f} m | V3: {metrics['v3']['xy_mae_m']:.3f}/{metrics['v3']['z_mae_m']:.3f} m | BEST XY: {d['best_xy_method']}"
        )
        map_widget = MapWidget()
        map_widget.set_routes(d)

        fig = Figure(figsize=(12, 5), tight_layout=True)
        canvas = FigureCanvasQTAgg(fig)
        x = d["distance_m"]
        z = fig.add_subplot(121)
        for key, label in [
            ("ground_truth_z", "Ground Truth"),
            ("baseline_z", "Baseline"),
            ("model_v2_z", "Model v2"),
            ("model_v3_z", "Model v3"),
        ]:
            z.plot(x, d[key], label=label)
        z.set(xlabel="Distance inside GAP, m", ylabel="Z, m", title="Height profile")
        z.grid(alpha=0.2)
        z.legend(fontsize=8)
        e = fig.add_subplot(122)
        for key, label in [
            ("baseline", "Baseline"),
            ("v2", "Model v2"),
            ("v3", "Model v3"),
        ]:
            e.plot(x, metrics[key]["xy_errors_m"], label=label)
        e.set(
            xlabel="Distance inside GAP, m",
            ylabel="XY error, m",
            title="Horizontal error",
        )
        e.grid(alpha=0.2)
        e.legend()
        lower = QWidget()
        lower_layout = QVBoxLayout(lower)
        lower_layout.setContentsMargins(0, 0, 0, 0)
        lower_layout.addWidget(canvas)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(map_widget)
        splitter.addWidget(lower)
        splitter.setSizes([650, 350])
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(info)
        layout.addWidget(splitter)
        self.setCentralWidget(widget)
        self.resize(1400, 950)
        self.setWindowTitle(f"Model 1 v3 — {d['sample_id']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-id")
    args = parser.parse_args()
    sample_id = args.sample_id or default_sample_id()
    path = HERE / "data" / f"{sample_id}.json"
    if not path.is_file():
        path = prepare(sample_id)
    app = QApplication([sys.argv[0]])
    window = Window(json.loads(path.read_text(encoding="utf-8")))
    window.show()
    if os.environ.get("MODEL1_V3_VIS_SMOKE_TEST") == "1":
        QTimer.singleShot(3000, app.quit)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
