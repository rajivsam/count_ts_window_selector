# count-ts-window-selector

A Python package for selecting Poisson-compatible observation windows in higher-event-rate count time series.

## Overview

This package implements the workflow described in the project proposal:

1. Validate series density and zero inflation before any Fano analysis.
2. Filter candidate window sizes to those that retain at least 30 non-overlapping windows.
3. Aggregate counts over each candidate window.
4. Compute the Fano factor and chi-square-based confidence interval around 1.
5. Return only windows whose Fano factor remains inside the configured confidence band.

The package intentionally targets higher-event-rate count series and explicitly rejects sparse, zero-heavy, or hurdle-style data before Fano-factor evaluation.

## Installation

With uv:

```bash
uv sync
```

## Usage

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

## Horizon-scoped analysis

After reviewing the proposed active window, pass it explicitly to the
micro-window evaluator:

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
micro-window recommendation for the macro-first workflow:

```python
from count_ts_window_selector import (
    build_arrival_intensity_series,
    plot_arrival_intensity,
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

`selected_window` is ranked by dispersion deviation from 1, confidence-band
width, and window length. It is diagnostic only. The final recommendation selects
a macro duration and one concrete block first, then batches that block by day and
ranks micro-widths using pooled Fano evidence from those daily batches.

The selected-window TSEDA CSV is saved with `window_midpoint` and
`arrival_intensity` columns. The midpoint represents the temporal center of
each complete, non-overlapping selected window.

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

Candidate horizon lengths can be compared by stepping through the available
dataset:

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

Macro recommendation selects a reliable duration and one concrete block of
that duration. Micro recommendation partitions the block into daily active
batches and pools their complete micro-window counts for one Fano test per
candidate width. No observations from other blocks enter that pooled test. If
either stage fails, its recommended value is `None`; no fallback selection is made.

## Rolling H/W re-estimation

At every start date, evaluate all candidate macro and micro windows. Select the
narrowest Fano-compatible micro-window, then apply the configured horizon
preference among the macro candidates supporting that width:

```python
from count_ts_window_selector import RollingWindowConfig, roll_macro_window

increments = roll_macro_window(
    "data/london-fire-brigade_timestamp_events.csv",
    candidate_windows=[1, 2, 3],
    candidate_horizons=["3 days", "7 days", "14 days"],
    active_window=("08:00", "20:00"),
    start_date="2024-01-07",
    rolling_config=RollingWindowConfig(
        roll_step="1 day",
        max_increments=2,
        prefer_shorter_horizon=True,
    ),
)
```

Each result contains its independently selected macro block, micro-window,
pooled diagnostics, and `daily_table`. Neither H nor W is carried forward as an
authoritative answer. Both are re-estimated from the new data after the configured
roll step. Overlapping increment tables remain separate and are not treated as
independent observations.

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

The package is intended for non-hurdle, Poisson-like count processes. Sparse or zero-heavy data should be addressed with hurdle or zero-inflated models instead.
