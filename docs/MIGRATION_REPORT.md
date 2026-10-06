# Migration report

Дата проверки: 2026-10-06.

## 1. Найденные и перенесённые компоненты

| Категория | Компонент | Новый путь |
|---|---|---|
| RUNTIME/TRAINING | Model1 v3 | `ML/Model1/model_v3` |
| VISUALIZATION | полная Model1 v3 visualization | `ML/Model1/model_v3/visualization` |
| VISUALIZATION dependency | Model1 v2 model + best checkpoint | `ML/Model1/model_v2` |
| SHARED | Model1 data/baseline/inference | `ML/Model1/data`, `baseline`, `evaluation` |
| RUNTIME/TRAINING | Model2 v1 | `ML/Model2/model_v1` |
| RUNTIME/TRAINING | Model2 v3.3 control TCN | `ML/Model2/model_v3` |
| RUNTIME/TRAINING | Model2_2 v1 | `ML/Model2_2/model_v1` |
| RUNTIME | COP30 tile/download/sample | `ML/DEM_Benchmark` |
| EVALUATION/VISUALIZATION | unified Model2 + 24_ELP | `ML/Model2_Evaluation` |

## 2. Старые и новые data paths

- `Dataset2/1_Model1/FinalCombinedData/eligible_road_points.parquet` → `Data/training/shared/eligible_road_points.parquet`.
- Model1 train/val windows → `Data/training/model1/`.
- Model2 windows → `Data/training/model2/model2_windows.parquet`.
- Model2_2 enriched points/windows → `Data/training/model2_2/`.
- Model1 24_ELP → `Data/evaluation/model1_elp/`.
- unified Model2 24_ELP → `Data/evaluation/model2_common_elp/`.
- DEM cache → `Data/runtime/dem/cop30/`.

Все production/training/evaluation/visualization paths теперь идут через `ML/project_paths.py` либо модельный path config. Абсолютные `D:/...` пути не используются.

## 3. Финальные checkpoints и normalization

- Model1: `best_model_v3.pt`, epoch 16, best validation loss 0.0190669705.
- Model2 v1: `best_model2.pt`, epoch 14, best validation loss 0.2892816197.
- Model2 v3.3: `best_model2_v3_3.pt`, epoch 7, experiment `v3_3_control_tcn`, validation loss 0.7567892537.
- Model2_2: `best_model2_2_v1.pt`, epoch 17.
- Model2 v1: `ML/Model2/model_v1/data/normalization.json`.
- Model2 v3.3: `normalization_v3.json` и `control_target_normalization.json`.
- Model2_2: `normalization_v1.json`.

Model1 v3 математика сохранена: XY residual; Z из linear baseline; boundary `4*t*(1-t)`; turn/gap complexity без изменений.

## 4. Намеренно не переносилось

Исходные GPKG/LAZ/COPC, CSV-дубли, промежуточные Dataset2 стадии, Texas COP30 cache, benchmark reports/plots, `__pycache__`, rejected Model2 v3_default/v3.1/v3.2/v3.4 checkpoints/configs/history, last checkpoints и старые отдельные visualization experiments.

Две точечные legacy-зависимости сохранены обоснованно: Model1 v2 architecture/checkpoint нужен существующему сравнительному режиму полной v3 visualization; `Model2/model_v2/baselines.py` импортируется общим baseline-файлом v3. Это не перенос старых моделей как финальных вариантов.

## 5. Проверки

- Regression: PASS (`tests/test_regression.py`).
- Максимальная old/new разница Model1 v3: 0.0.
- Максимальная old/new разница Model2 v1: 0.0.
- Максимальная old/new разница Model2 v3.3, включая auxiliary outputs: 0.0.
- Максимальная old/new разница Model2_2 baseline/residual/final: 0.0.
- Максимальная old/new разница COP30 features/prediction: 0.0.
- Дополнительная canonical-проверка CUDA batch=128 против unified inference по одному окну для Model2_2: PASS, максимум 0.0023040771 п.п. при ранее обоснованном допуске 0.005 п.п.; прямая old/new CPU-регрессия выше остаётся ровно 0.0.
- Training smoke: PASS для Model1 v3, Model2 v1, Model2 v3.3 и Model2_2 v1; прочитан реальный batch, выполнены forward и loss, optimizer не запускался.
- Model1 v3 visualization: PASS в offscreen-режиме с авто-закрытием. QtWebEngine сообщил ожидаемые GPU-context warnings headless-среды, exit code 0.
- Model2 external ELP visualization: PASS на `model2_external_elp_00000001` с Agg backend. Для этого конкретного окна Model2 v1 корректно помечен unavailable из-за non-finite native input; COP30, v3.3 и Model2_2 рассчитаны.
- Production self-containment scan: PASS; ссылки на старый проект остаются только в документированном one-time генераторе `tests/generate_reference_outputs.py`.

## 6. Окружение и оставшиеся замечания

Использовано существующее `.venv`: Python 3.14.7, torch 2.11.0+cu128. Пакеты, конфигурация и binaries окружения не изменялись; после проверок были только регенерированы стандартные Python bytecode caches. `pytest` в нём отсутствует, поэтому тесты сделаны исполняемыми стандартными Python-скриптами; установки не потребовались.

В sandbox прямой venv launcher не смог стартовать из-за кодировки кириллического пути. Проверки выполнены тем же базовым Python 3.14 и пакетами непосредственно из `SlopeSpeedCntrl/.venv/Lib/site-packages`; это ограничение launcher/sandbox, не скрытая зависимость проекта.

Проект готов к дальнейшей интеграции GUI, загрузки нового маршрута, COP30 sampling и последующего расчёта рекомендуемой скорости. Сама логика оптимальной скорости в эту миграцию не добавлялась.
