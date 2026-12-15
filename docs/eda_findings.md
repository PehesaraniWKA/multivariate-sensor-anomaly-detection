# Exploratory Data Analysis Findings

The analysis uses the raw, unlabeled MetroPT-3 CSV before resampling or scaling.
The reproducible script is [`scripts/run_eda.py`](../scripts/run_eda.py); it
writes the full sensor statistics and figures under the local `results/`
directory. The raw dataset and generated figures are not committed to this
repository.

## Dataset profile

- **1,516,948 observations** and **15 sensor features**, from 2020-02-01 through
  2020-09-01.
- No missing values or duplicate timestamps were found in the raw dataset.
- The median sampling interval is **10 seconds**; **88.2%** of intervals are
  exactly 10 seconds. Long recording gaps exist, so later preprocessing and
  evaluation preserve recording segments rather than interpolating across them.
- Eight signals are binary state/operating indicators; the remaining features
  are continuous measurements.

## Sensor patterns

- `Oil_temperature`, `H1`, and `TP2` have the highest raw variance in this
  dataset. This reflects their observed ranges and units; variance alone is not
  a measure of anomaly importance.
- Several feature pairs have strong linear association: `TP3` / `Reservoirs`
  (**+1.00**), `COMP` / `MPG` (**+0.98**), `DV_eletric` / `MPG` (**-0.98**),
  and `H1` / `COMP` (**+0.97**). These patterns may reflect shared operating
  state or redundant measurements; correlation does not establish cause.
- The features have different scales and operating behavior, motivating the
  later mixed-scaling experiment that standardizes continuous sensors while
  preserving binary state signals.

## Limitations

The CSV has no row-level anomaly labels. The failure intervals come from the
accompanying report and are incomplete, so the EDA does not classify
observations outside those intervals as normal. These findings are descriptive
and do not establish that any sensor pattern caused a failure.

Run `poetry run python scripts/run_eda.py` from the repository root to regenerate
the local correlation matrix, top-variance time series, distributions, and
numeric sensor statistics.
