# count-ts-window-selector

A Python package for rolling selection and modeling of higher-event-rate count time series.

## Overview

The primary API re-estimates a macro horizon `H`, micro-window `W`, and model family at every rolling increment:

1. Screen the timestamp stream and approve its recurring daily active window.
2. Build complete zero-filled hourly counts inside that window.
3. Reset micro-window partitions and same-day autoregressive history at each active-period boundary.
4. Retain equidispersed candidates through the Poisson Fano branch.
5. Fit GPy Poisson-Laplace Gaussian-process candidates with same-day Markov lag features; route residual overdispersion to moment-based NB and underdispersion to GP1.
6. Report underdispersion explicitly instead of forcing an NB fit.
7. Select the narrowest model-valid `W`, then apply the configured H tie-break.
8. Return the model family, GP/AR diagnostics, direct sample variance, within-day and between-days variance, tail-corrected bounds, and daily table.
9. Advance by `roll_step` and refit every component independently.

A previous increment's H, W, model family, Markov order, GP parameters, or dispersion estimate is not carried forward. `no_reliable_pair` occurs only when every candidate fails a required suitability, coverage, model-fit, residual, tail-support, or variance validation gate.

The detailed executable examples for active-window screening, two-increment selection, model-family reporting, largest-valid-W illustration, variance bounds, and daily tables are in [notebooks/api_overview.ipynb](notebooks/api_overview.ipynb). The complete statistical specification is in [documentation/consolidated_doc.md](documentation/consolidated_doc.md).

## Installation

With uv:

```bash
uv sync
```

## Primary API: Rolling H/W Selection

```python
from count_ts_window_selector import (
    CountModelConfig,
    RollingWindowConfig,
    WindowSelectionConfig,
    roll_macro_window,
    select_active_window,
)

data_file = "data/seattle-library-checkouts_timestamp_events_2019_H1.csv"
active = select_active_window(data_file, base_resolution="1h")
active_window = (
    active["active_window"]["start"],
    active["active_window"]["end"],
)

increments = roll_macro_window(
    data_file,
    candidate_windows=[1, 2, 5, 10],
    candidate_horizons=["14 days", "30 days"],
    active_window=active_window,
    start_date="2019-02-16",
    base_resolution="1h",
    config=WindowSelectionConfig(min_windows=30),
    model_config=CountModelConfig(),
    rolling_config=RollingWindowConfig(
        roll_step="1 day",
        max_increments=2,
        prefer_shorter_horizon=True,
    ),
)

for increment in increments:
    print(increment["requested_start_date"])
    print(increment["macro_window"])
    print(increment["recommended_window"])
    print(increment["model_family"])
    print(increment["model_result"])
    print(increment["variance_report"])
    print(increment["daily_table"])
```

The candidate horizons and micro-windows are user-supplied. `roll_step` defaults to one calendar day and must be a positive whole-day duration. Each increment independently returns its audit, selected H/W, model family, GP/AR result, variance report, and daily table.

Useful increment fields are:

- `increment_index` and `requested_start_date`;
- `candidate_audit` for every candidate `H` and W model branch;
- `candidate_pairs` for every model-valid `(H, W)` pair;
- `model_family`: `poisson`, `negative_binomial`, or `generalized_poisson` (`quasi_poisson` remains a planned separately selectable family);
- `model_result`, selected Markov order, and GP diagnostics;
- `variance_report`, including direct sample variance, NB or GP1 estimate, `within_day_variance`, `between_days_variance`, exact tail correction, and conservative bound;
- `macro_window`, `macro_start_date`, and `macro_end_date`;
- `recommended_window` and `daily_table`.

A variance report can be requested for one concrete window directly:

```python
from count_ts_window_selector import WindowSelectionConfig, report_window_variance

variance_report = report_window_variance(
    data=data_file,
    active_window=active_window,
    start_date="2024-01-07",
    horizon_window="7 days",
    window_size=1,
    base_resolution="1h",
    selection_config=WindowSelectionConfig(min_windows=2),
)
print(variance_report["raw_sample"])
print(variance_report["two_component_variance"])
```

For detailed, executable Seattle and Olist examples, including the package-native narrowest-W result and a largest-valid-W illustration, use [notebooks/api_overview.ipynb](notebooks/api_overview.ipynb).

## Standalone GP/AR Count Model

`fit_window_count_model` fits the GPy Poisson-Laplace GP and same-day autoregressive representation for one set of daily active-window counts. It selects the Markov order on held-out complete days and classifies residual dispersion:

```python
from count_ts_window_selector import CountModelConfig, fit_window_count_model

result = fit_window_count_model(
    daily_counts,
    included_dates=dates,
    window_size=10,
    config=CountModelConfig(max_markov_order=2),
)

print(result["status"])
print(result["model_family"])
print(result["markov_order"])
print(result["variance_report"])
```

`daily_counts` contains one equal-length base-resolution array per complete active day. AR history never crosses a day boundary. Fitted candidates report `poisson`, `negative_binomial`, or `generalized_poisson` according to held-out residual dispersion. A separately selectable quasi-Poisson model remains planned.

## Direct Variance Report

`report_window_variance` supports both an already prepared count sample and a concrete source-data H/W request:

```python
from count_ts_window_selector import report_window_variance

report = report_window_variance(
    windowed_counts=[10, 12, 9, 15, 11],
    fitted_means=fitted_means,
    alpha=estimated_alpha,
)

print(report["raw_sample"])
print(report["two_component_variance"])
print(report["finite_sample_decomposition"])
```

The report keeps direct sample variance separate from model-adjusted variance. The primary model-adjusted decomposition has two components:

- `within_day_variance`: conditional count variability plus latent GP uncertainty within the active-day slots.
- `between_days_variance`: variation of fitted daily or bucket trajectories across complete days.

Their sum is `total_variance`. Branch-specific NB and GP1 details, exact empirical tail corrections, tight and conservative bounds, and bootstrap fields remain available in `finite_sample_decomposition` and `uncertainty`. Population-bound fields are `unidentified` unless explicit tail assumptions are supplied.

The older `four_component_variance` field remains available only as a deprecated compatibility alias.

## Count-Series API

For an already aggregated count series, the lower-level interface remains available:

```python
from count_ts_window_selector import WindowSelectionConfig, select_time_window

counts = [
    12, 10, 9, 11, 13, 8, 14, 11, 10, 9,
    12, 10, 11, 13, 9, 10, 8, 12, 13, 11,
    10, 11, 8, 12, 10, 9, 13, 11, 12, 10,
]

config = WindowSelectionConfig(
    min_event_rate=5.0,
    max_zero_window_proportion=0.1,
    min_windows=30,
    confidence_level=0.90,
)
results = select_time_window(counts, [2, 3, 5, 10, 15], config=config)
print(results)
```

## Active-window screening

First screen the timestamp stream for a recurring active period. Review the
reported outside activity before supplying the window to the next API:

```python
from count_ts_window_selector import select_active_window

active = select_active_window(
    "data/london-fire-brigade_timestamp_events.csv",
    base_resolution="1h",
)
print(active["active_window"])
print(active["outside_event_count"])
```

## Lower-Level Horizon Evaluation

For one exploratory horizon, pass the approved active window to `evaluate_horizon`. The primary operational interface remains `roll_macro_window`, which performs fresh H/W/model re-estimation at every increment:

```python
from count_ts_window_selector import WindowSelectionConfig, evaluate_horizon

result = evaluate_horizon(
    "data/london-fire-brigade_timestamp_events.csv",
    [1, 2, 3],
    active_window=("08:00", "20:00"),
    start_date="2024-01-02",
    horizon_window="7 days",
    base_resolution="1h",
    boundary_policy="error",
    config=WindowSelectionConfig(min_windows=2),
)

print(result["suitability_status"])
print(result["accepted_windows"])
```

## Diagnostic full-range analysis

Set `horizon_window=None` to inspect the complete aligned active-period range.
The result's `selected_window` is a diagnostic ranking only. It is not the final
recommendation for the rolling `(H, W)` workflow:

```python
from count_ts_window_selector import (
    build_arrival_intensity_series,
    plot_arrival_intensity,
    plot_scale_dispersion,
    save_tseda_arrival_intensity_series,
)

full_range = evaluate_horizon(
    "data/london-fire-brigade_timestamp_events.csv",
    [1, 2, 3, 4, 6],
    active_window=("08:00", "20:00"),
    horizon_window=None,
    base_resolution="1h",
    config=WindowSelectionConfig(min_event_rate=1.0, min_windows=2),
)

selected = full_range["selected_window"]
if selected is not None:
    intensity = build_arrival_intensity_series(
        "data/london-fire-brigade_timestamp_events.csv",
        window_size=selected["window_size"],
        active_window=("08:00", "20:00"),
        base_resolution="1h",
    )
    plot_arrival_intensity(intensity)
    export = save_tseda_arrival_intensity_series(
        "data/london-fire-brigade_timestamp_events.csv",
        window_size=selected["window_size"],
        active_window=("08:00", "20:00"),
        output_path="data/london_single_window_teseda.csv",
        base_resolution="1h",
        rate_unit="hour",
    )
```

`selected_window` is ranked by dispersion deviation from 1, confidence-band width, and window length. It is a lower-level Fano diagnostic only. The operational rolling API evaluates every supplied H/W, fits retained GP/AR candidates, routes overdispersion through moment-based NB and underdispersion through GP1, and selects the narrowest model-valid W.

The selected-window TSEDA CSV is saved with `window_midpoint` and
`arrival_intensity` columns. The midpoint represents the temporal center of
each complete, non-overlapping selected window.

Plot fitted model scale against held-out Pearson dispersion from a fit result,
or fit candidate widths from complete-day counts:

```python
from count_ts_window_selector import plot_scale_dispersion

# One fitted H/W candidate.
plot_scale_dispersion(
    model_result=fit_result,
    output_path="data/london_scale_dispersion.png",
)

# Compare several fitted H/W candidates or rolling increments.
plot_scale_dispersion(model_results=rolling_increments)

# Convenience mode: rows are complete operating days and columns are base-resolution slots.
plot_scale_dispersion(
    daily_counts=daily_counts,
    candidate_windows=[1, 2, 4],
)
```

The horizontal axis is the fitted conditional mean count (model scale). The
vertical axis is held-out Pearson dispersion, `phi_P`. `phi_P = 1` is the
Poisson equidispersion reference. Points above the line indicate model-scale
overdispersion; points below indicate underdispersion.

For prospective full-day forecasts, the package exposes trajectory sampling and
post-fit evaluation APIs:

```python
from count_ts_window_selector import (
    sample_predictive_trajectories,
    compute_energy_score,
    compute_cumulative_diagnostics,
    report_bias_variance_ledger,
    evaluate_prequential_forecasts,
    export_fit_artifacts,
)

trajectories = sample_predictive_trajectories(
    conditional_means=[12.0, 18.0, 15.0],
    model_family="poisson",
    n_trajectories=1000,
    seed=7,
)
energy = compute_energy_score(trajectories, [13.0, 17.0, 16.0])
cumulative = compute_cumulative_diagnostics(trajectories, [13.0, 17.0, 16.0])
ledger = report_bias_variance_ledger(
    observations,
    fitted_means,
    gp_variances,
    count_variances,
    within_day_variances=within_day_variances,
    between_days_variances=between_days_variances,
)
prequential = evaluate_prequential_forecasts(observations, trajectory_forecasts)
fit_rows = export_fit_artifacts(fit_result, output_path="fit_artifacts.csv")
```

These APIs evaluate and export forecasts without changing the package-selected
`H`, `W`, Markov order, model family, or variance report. The ledger reports
`within_day_variance` and `between_days_variance` alongside squared systematic
bias, empirical residual variance, modeled predictive variance, and an
MSE-to-accounted-MSE diagnostic ratio.

The same export supports two-stage output: supply the selected macro-horizon's
`start_date` and `horizon_window` along with its selected micro-window. Omit
`horizon_window` for a full-range single-stage export.

```python
two_stage_export = save_tseda_arrival_intensity_series(
    "data/london-fire-brigade_timestamp_events.csv",
    window_size=1,
    active_window=("08:00", "20:00"),
    start_date="2024-01-02",
    horizon_window="7 days",
    output_path="data/london_two_stage_teseda.csv",
    base_resolution="1h",
    rate_unit="hour",
)
```

The extracted interval is half-open: `[start_date, start_date + horizon_window)`.
Incomplete requested horizons raise `HorizonBoundaryError` by default. Complete
base-resolution intervals are constructed explicitly, including zero-count
intervals.

## Exploratory Global Horizon Tuning

Candidate horizon lengths can also be compared with the legacy Fano acceptance summaries. This remains exploratory and does not carry a global result into the rolling operation:

```python
from count_ts_window_selector import WindowSelectionConfig, tune_horizon_windows

summaries = tune_horizon_windows(
    "data/london-fire-brigade_timestamp_events.csv",
    candidate_horizons=["7 days", "14 days", "21 days"],
    candidate_windows=[1, 2, 3],
    active_window=("08:00", "20:00"),
    step_size="1 day",
    base_resolution="1h",
    config=WindowSelectionConfig(min_windows=2),
)
```

Each summary reports attempted, suitability-valid, and suitability-failed
horizons alongside the Poisson acceptance rate. The acceptance rate is
conditional on suitability, and is `None` when no suitable horizon exists.

Apply a separate, explicit recommendation rule to the comparison table:

```python
from count_ts_window_selector import (
    HorizonRecommendationConfig,
    MicroWindowRecommendationConfig,
    recommend_optimal_horizon,
    recommend_optimal_micro_window,
)

horizon_recommendation = recommend_optimal_horizon(
    summaries,
    config=HorizonRecommendationConfig(
        min_valid_horizon_proportion=0.80,
        min_valid_horizons=10,
        min_poisson_acceptance_rate=0.80,
        acceptance_rate_tolerance=0.02,
        prefer_shorter_horizon=True,
    ),
)
micro_recommendation = recommend_optimal_micro_window(
    horizon_recommendation,
    config=MicroWindowRecommendationConfig(prefer_shorter_window=True),
)
print(horizon_recommendation["recommended_horizon"])
print(horizon_recommendation["recommended_start_date"])
print(micro_recommendation["recommended_window"])
```

The global recommendation helpers provide an exploratory dataset-level summary. The primary rolling API performs a fresh local pair search at every increment and does not reuse that global result as authority.

## Daily tabular export

```python
from count_ts_window_selector import build_daily_window_table

summary = build_daily_window_table(
    data_file="data/london-fire-brigade_timestamp_events.csv",
    window_size_hours=2,
    active_window=("08:00", "20:00"),
    start_date="2024-01-02",
    horizon_window="21 days",
)
print(summary["output_file"])
print(summary["first_full_day"], summary["last_full_day"])
print(summary["omitted_prefix"])
print(summary["omitted_suffix"])
```

This writes a day-by-day table with one row per complete operational day. Columns use actual active-period labels such as `08:00-10:00`. Partial leading or trailing dates are omitted and reported in the metadata.

## TSEDA-ready export

```python
from count_ts_window_selector import teseda_export

summary = teseda_export(
    data_file="data/london-fire-brigade_timestamp_events.csv",
    window_size_hours=2,
    active_window=("08:00", "20:00"),
    start_date="2024-01-02",
    horizon_window="21 days",
)
print(summary["output_file"])
print(summary["sampling_period"])  # 2 hours
print(summary["intensity_unit"])  # arrivals per hour
```

This writes `window_midpoint,arrival_intensity`. The midpoint is the center of each active-period micro-window. With `start_date` and `horizon_window`, the file is limited to that macro-horizon. Rows form one chronological sequence: the row after the final active-period sample on one date is the first active-period sample on the next date. Inactive overnight periods are omitted and the rollover is recorded in metadata.

## CLI

```bash
uv run count-ts-window-selector 12 10 9 11 13 8 14 11 10 9 --candidate-window 5 --candidate-window 10 --candidate-window 15
```

A fully active calendar day should be supplied as `active_window=("00:00", "24:00")`. The explicit `24:00` end avoids ambiguity with a circular midnight-crossing interval.

## Client-Side Error Profiling

The package performs the minimum model validation required for selection and exports the fit diagnostics and variance accounting. Detailed post-GP residual profiling remains a client responsibility: clients can add residual plots, calibration checks, influence diagnostics, heteroscedasticity tests, nonlinear-dependence analysis, and domain-specific stress tests without rerunning H/W selection.

The authoritative design requires reproducible fitted means, residuals, Pearson residuals, fold masks, uncertainty, AR metadata, and GP kernel metadata to support this work. Full row-level client-profile export is documented and remains an implementation extension; do not treat it as already complete.

The package targets dense, non-hurdle count data. Sparse or zero-heavy streams remain unsuitable and should be addressed with hurdle or zero-inflated models outside this workflow. Poisson acceptance does not prove a homogeneous point process, and NB acceptance does not prove a Gamma-Poisson mechanism.
