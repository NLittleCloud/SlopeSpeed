# Финальная структура

## Data

- `Data/runtime/dem/cop30/` — runtime-кэш скачиваемых COP30 GeoTIFF; исходный Texas cache не переносился.
- `Data/training/shared/eligible_road_points.parquet` — общие подготовленные точки development districts.
- `Data/training/model1/` — train/val windows Model1 v3.
- `Data/training/model2/` — окна Model2 v1/v3.3.
- `Data/training/model2_2/` — COP30-enriched точки и окна Model2_2 v1.
- `Data/evaluation/model1_elp/` — точки и окна 24_ELP для Model1.
- `Data/evaluation/model2_common_elp/` — единые COP30-enriched точки и окна внешней оценки Model2.
- `Data/evaluation/model2_2_internal/` — frozen predictions для проверки интерфейса.

## ML

- `ML/project_paths.py` — единый корень путей проекта и Data.
- `ML/Model1/model_v3/` — финальная архитектура, checkpoint, обучение, evaluation и вся визуализация v3.
- `ML/Model1/model_v2/` — только архитектура и checkpoint, необходимые существующему сравнительному режиму визуализации v3.
- `ML/Model1/data`, `baseline`, `evaluation` — общие preprocessing/inference-функции Model1.
- `ML/Model2/model_v1/` — финальный GRU v1.
- `ML/Model2/model_v3/` — общий класс архитектуры и только config/checkpoint v3.3.
- `ML/Model2/model_v2/baselines.py` — единственная legacy-зависимость общего baseline-модуля v3.
- `ML/Model2_2/model_v1/` — финальная DEM residual model.
- `ML/DEM_Benchmark/` — только tile discovery/download/raster sampling и config; benchmark-результаты и кэш не перенесены.
- `ML/Model2_Evaluation/` — unified predictors, external ELP evaluation и visualization.

## Tests и приложение

- `tests/reference/reference_outputs.npz` — frozen outputs исходного проекта.
- `tests/test_regression.py` — old/new численная эквивалентность.
- `tests/test_smoke.py` — imports, assets, visualization imports и один training forward/loss для каждой модели.
- `ui/`, `main.py`, `.venv/` — существующее приложение и окружение сохранены без перемещения/пересоздания.
