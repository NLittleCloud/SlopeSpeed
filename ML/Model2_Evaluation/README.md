# Model2 unified predictor interface

This module provides representation-preserving adapters over existing canonical implementations. It does not copy model code, train models, alter checkpoints, or prepare `24_ELP`.

## Predictors

| Predictor | Canonical checkpoint | Input | Native physical output | Representation |
|---|---|---|---|---|
| `COP30Predictor` | none | future `dem_slope_30m` | 100 DEM slope values | `dem_point` |
| `Model2V1Predictor` | `ML/Model2/model_v1/checkpoints/best_model2.pt` | past 50×6; future geometry 70×4 | 70 raw `slope_pct` values | `point` |
| `Model2V33Predictor` | `ML/Model2/model_v3/checkpoints/v3_3_control_tcn/best_model2_v3_3.pt` | past 50×3 plus 10 past statistics | 7 mean-slope segments; severity/logits/probability auxiliary outputs | `segment` |
| `Model2_2V1Predictor` | `ML/Model2_2/model_v1/checkpoints/best_model2_2_v1.pt` | past 50×3; future COP30 100×5 | 100 `dem_slope_30m + residual` values | `point` |

Models are loaded once in predictor constructors, set to `eval()`, and called under `torch.inference_mode()`. Predictions are returned in physical slope percentage points. Neural adapters choose CUDA when available unless a device is supplied.

## Contracts and windows

`EvaluationWindow` carries metadata plus separate 50-point past and future tables. Ground Truth remains accessible for evaluation but predictors select only their permitted inputs. `PredictionResult` preserves `point`, `segment`, or `dem_point` representation; v3.3 segment outputs are never repeated into fake point values.

`window_data.py` supplies an internal loader and reusable `build_common_window()`. Route geometry is reconstructed from lat/lon with the exact migrated preparation formula. Numerical verification against stored canonical geometry is recorded by the smoke test.

One common origin is supported: 50 past + 100 future points. COP30 and Model2_2 use all 100 future points; v1 and v3.3 use the first 70. Actual stored distances determine point positions and segment centers.

## Target semantics and comparison policy

The targets are not identical:

- Model2 v1 predicts raw previous-to-current `slope_pct`.
- Model2 v3.3 predicts means of ten raw `slope_pct` values.
- Model2_2 predicts a residual correction to centered physical-scale `txdot_slope_30m`.
- COP30 supplies `dem_slope_30m`.

Therefore the interface does not silently rank all four methods against one point target.

1. Native point comparison, 0–700 m: v1 is evaluated against raw `slope_pct`; COP30 and Model2_2 are evaluated against `txdot_slope_30m`. Results must remain separate. V3.3 is not point-wise.
2. Native segment comparison, 0–700 m: `aggregate_points_to_segments()` uses the canonical reshape-to-7×10-and-mean rule. V1/v3.3 share the raw-slope segment target; COP30/Model2_2 share the 30 m target. A single cross-target ranking is not permitted until a common physical target is explicitly defined.
3. Full Model2_2 comparison, 0–1000 m: COP30 and Model2_2 are evaluated against `txdot_slope_30m` over 100 points.

## Leakage protection

Model2_2 receives only normalized past TxDOT profile and future DEM features. Future TxDOT `z`, `dz`, `slope_pct`, `txdot_slope_30m`, and `txdot_slope_100m` are used only as Ground Truth after prediction. V1 receives its canonical past profile and future horizontal geometry. V3.3 receives only its canonical past vertical profile/statistics. COP30 reads only DEM slopes.

## Validation and future external work

Run:

```text
python -m ML.Model2_Evaluation.smoke_test
```

Internal data are used only to verify adapters against existing canonical/frozen predictions. `results/interface_smoke_test.json` records exact differences, geometry verification, common-origin feasibility, target policy, and ELP readiness.

Final visualization and external statistics have not been produced. The next stage must prepare COP30-enriched common windows for `24_ELP`, reuse frozen development normalization, and run inference without retraining any model on `24_ELP`.
