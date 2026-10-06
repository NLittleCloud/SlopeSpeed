# Model2_2 v1 data

Model2_2 v1 is a portable point-wise road-slope forecasting dataset. It uses
50 known TxDOT road points and 100 planned future road positions. The future
input contains only public Copernicus DEM GLO-30 profile features; OSM road
metadata are not model inputs.

COP30 is a nominal 30 m DSM. Sampling it at every approximately 10 m road point
aligns the DEM profile with the output grid, but adjacent samples are correlated
and are not independent 10 m terrain observations. `dem_z_rel` is measured from
the DEM height at the last known past road point. The primary future target is
the 30 m TxDOT slope residual relative to the 30 m DEM slope.

The existing frozen whole-road train/val/test split is reused. `24_ELP` remains
an external geographic holdout and is not included. Normalization is calculated
from train windows only.

Preview without downloading DEM data or creating datasets:

```powershell
python -m ML.Model2_2.model_v1.prepare_data --dry-run
```

Full preparation and validation:

```powershell
python -m ML.Model2_2.model_v1.prepare_data
python -m ML.Model2_2.model_v1.sanity_check
```

The neural architecture, learned baseline and training loop are intentionally
left for the next stage.
