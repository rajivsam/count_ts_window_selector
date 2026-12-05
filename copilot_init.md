# Copilot project bootstrap for count_ts_window_selector

## Project purpose
This project selects Poisson-compatible sampling windows for higher-event-rate timestamp streams. The operational interface performs rolling `(H, W)` re-estimation after a user approves the recurring daily active window.

For every rolling increment:

1. Start on the increment's calendar date.
2. Evaluate every user-supplied candidate macro horizon `H`.
3. Evaluate every user-supplied candidate micro-window `W` inside each `H`.
4. Reset micro-windows at the active-period start on every day and pool complete daily-reset counts only inside that concrete `H` block.
5. Retain a pair only after suitability, coverage, and Fano-confidence checks pass.
6. Select the narrowest accepted `W`, then apply the configured horizon tie-break among `H` candidates supporting that `W`.
7. Build that increment's daily representation.
8. Advance by `roll_step` and re-estimate both H and W on the new data.

A prior increment's H or W is not carried forward as authority. If no pair passes, return `no_reliable_pair` rather than forcing a result. Passing Fano diagnostics is evidential compatibility with Poisson equidispersion, not proof that the complete point process is homogeneous Poisson.

The core package is `count_ts_window_selector`, defined in `src/count_ts_window_selector/__init__.py` and `src/count_ts_window_selector/__main__.py`.

## Repository layout
- `src/count_ts_window_selector/` — package implementation
- `data/` — timestamp datasets for analysis
- `notebooks/` — exploratory notebooks for specific datasets
- `README.md` — project overview and usage examples
- `time_window_selection_requirements.md` — authoritative implementation requirements and design document
- `documentation/window_selection_algorithm_desc.md` — current rolling `(H, W)` statistical description
- `documentation/within_horizon_fano_algorithm.tex` — LaTeX source for the rolling selection pseudocode
- `documentation/window_selection_algorithm_process.d2` — D2 source for the rolling process schematic
- `notebooks/api_overview.ipynb` — executable two-increment example of the primary API
- `pyproject.toml` — project metadata and Python dependencies
- `tests/test_requirements.py` — focused requirement and integration tests

## Environment
Use the project virtual environment created by uv:

```bash
cd /home/rajiv/programming/count_ts_window_selector
uv sync
```

For Python commands, prefer:

```bash
./.venv/bin/python
```

For package-run commands:

```bash
uv run python ...
```

## Typical notebook pattern
Use package APIs instead of duplicating timestamp parsing, active-window aggregation, or rolling behavior. Start with the API overview notebook and its root-resolution pattern:

```python
from pathlib import Path
import sys

ROOT = Path.cwd().resolve()
for candidate in [ROOT, *ROOT.parents]:
    if (candidate / "src" / "count_ts_window_selector").exists():
        ROOT = candidate
        break

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DATA_FILE = ROOT / "data" / "<dataset_name>_timestamp_events.csv"
```

## Config and usage
`select_time_window` remains available for an already aggregated count series:

```python
from count_ts_window_selector import WindowSelectionConfig, select_time_window

config = WindowSelectionConfig(
    min_event_rate=5.0,
    max_zero_window_proportion=0.1,
    min_windows=30,
    confidence_level=0.90,
)

results = select_time_window(series, [1, 2, 3, 4, 6, 8, 12, 24], config=config)
```

For timestamp datasets, use active-window screening followed by rolling pair selection:

```python
from count_ts_window_selector import (
    RollingWindowConfig,
    WindowSelectionConfig,
    roll_macro_window,
    select_active_window,
)

active = select_active_window(DATA_FILE, base_resolution="1h")
active_window = (
    active["active_window"]["start"],
    active["active_window"]["end"],
)

increments = roll_macro_window(
    DATA_FILE,
    candidate_windows=[1, 2, 3, 4, 6, 8, 12, 24],
    candidate_horizons=["7 days", "14 days", "30 days"],
    active_window=active_window,
    start_date="2024-02-16",
    base_resolution="1h",
    config=WindowSelectionConfig(min_windows=30),
    rolling_config=RollingWindowConfig(
        roll_step="1 day",
        max_increments=2,
        prefer_shorter_horizon=True,
    ),
)
```

Each increment contains:

- `macro_window`, `macro_start_date`, and `macro_end_date`;
- `recommended_window` and `micro_recommendation`;
- `candidate_audit` for every candidate `H`;
- `candidate_pairs` for every Fano-compatible `(H, W)`;
- `daily_table`, or `None` when no pair passes;
- `status`, including `recommended` or `no_reliable_pair`.

`candidate_horizons` and `candidate_windows` are user-supplied. The default roll step is one whole calendar day. `evaluate_horizon`, `tune_horizon_windows`, `recommend_optimal_horizon`, and `recommend_optimal_micro_window` remain lower-level or exploratory APIs; they are not required to authorize a rolling increment.

## Data conventions
- all timestamp datasets are a single-column CSV named like `*_timestamp_events.csv`
- the column name is usually `timestamp`
- values are full ISO-like timestamps with nanoseconds
- package parsers normalize fractional seconds through microsecond precision
- event data and pre-aggregated count data must be consistently timezone-aware or consistently timezone-naive
- micro-window widths are positive integers in units of the configured base resolution

## Rolling semantics
- candidate H values are whole calendar-day durations supplied by the caller
- evaluation intervals are half-open: `[start_date, start_date + H)`
- the active window is applied separately to every date; micro-windows reset at each daily active-period start
- `boundary_policy="error"` is the default; incomplete horizons are not silently evaluated
- suitability is evaluated before candidate-window coverage or Fano statistics
- base-resolution grids include zero-count intervals
- every `(H, W)` pair is evaluated independently at each increment
- a pair passes when its pooled Fano factor lies inside its confidence interval
- select the narrowest accepted W, then apply `prefer_shorter_horizon` or the explicit longer-horizon preference
- `roll_step` defaults to one day and must be a positive whole number of days
- H and W are both re-estimated after every roll; neither is carried forward as authority
- overlapping increments are not independent statistical replicates

## Expected output interpretation
- `observed_event_rate` must pass `min_event_rate`
- `zero_window_proportion` must pass `max_zero_window_proportion`
- a micro candidate is accepted when its Fano factor lies inside `fano_lower` and `fano_upper`
- inspect `candidate_audit` and `candidate_pairs` for rejected and accepted H values at every increment
- `recommended_window` is the narrowest accepted W, not the candidate closest to a Fano factor of 1
- `macro_window` is selected only among H candidates supporting that W
- a `None` window and `status="no_reliable_pair"` are valid outcomes
- a selected pair is locally compatible with equidispersion for that increment, not a guarantee for future increments or a proof of homogeneous Poisson behavior

## Project-specific guidance
- do not assume the notebook working directory is the repository root
- when running notebooks from a nested folder, walk up parent directories until the root with `src/count_ts_window_selector` is found
- prefer project-local imports over changing the interpreter environment unnecessarily
- keep visual analysis concise: active-slot evidence, per-increment H/W audit, and the selected daily table
- use a base resolution appropriate for the operating process; user-supplied H and W grids must align with it
- do not describe exploratory `tune_horizon_windows` results as the rolling recommendation
- do not carry a previous increment's H or W into the next increment
- keep documentation synchronized with `roll_macro_window`, including day reset, candidate-pair audits, and `no_reliable_pair`
- do not describe `selected_window` from full-range diagnostics as the rolling W recommendation
- any manuscript or documentation wording should focus on whether a homogeneous Poisson assumption is reasonable within the selected nested block
- do not mention downstream application-specific modeling workflows in the statistical algorithm description unless explicitly requested
- use `min_windows=30` as the production default; lower values in short sample notebooks must be documented as exploratory exceptions
- output should focus on the Poisson-like suitability decision and recommended time window, not on raw timestamp dumps
- when exporting daily operational tables, begin at the first full day of data and end at the last full day of data; report any omitted partial leading/trailing day in the metadata
- when exporting a selected single-window TSEDA-style intensity series, use a two-column CSV of `window_midpoint` and `arrival_intensity`, normalized by the selected window width, and explicitly include the sampling period and intensity units in the output metadata

## Quick validation commands
```bash
cd /home/rajiv/programming/count_ts_window_selector
./.venv/bin/python - <<'PY'
from count_ts_window_selector import (
    RollingWindowConfig,
    WindowSelectionConfig,
    roll_macro_window,
    select_active_window,
)

path = 'data/london-fire-brigade_timestamp_events.csv'
active = select_active_window(path, base_resolution='1h')
active_window = (active['active_window']['start'], active['active_window']['end'])
increments = roll_macro_window(
    path,
    candidate_windows=[1, 2, 3],
    candidate_horizons=['3 days', '7 days', '14 days'],
    active_window=active_window,
    start_date='2024-01-07',
    base_resolution='1h',
    config=WindowSelectionConfig(min_windows=2),
    rolling_config=RollingWindowConfig(max_increments=2),
)
assert len(increments) == 2
for item in increments:
    assert [entry['macro_window'] for entry in item['candidate_audit']] == [
        '3 days, 0:00:00', '7 days, 0:00:00', '14 days, 0:00:00'
    ]
    print(item['requested_start_date'], item['macro_window'], item['recommended_window'])
PY

./.venv/bin/python -m pytest -q
```

## Notes for future agents
This project is intentionally about higher-event-rate count data. It is not meant for sparse or hurdle-style series. `tune_horizon_windows` remains an exploratory global comparison. The planned rolling workflow uses `roll_macro_window` with candidate H and W lists. At each start it evaluates every `(H, W)` pair, retains Fano-compatible pairs, selects the narrowest accepted W, and then applies the configured H preference. It returns a separate daily representation for that increment, advances by `RollingWindowConfig.roll_step`, and re-estimates both H and W on the new data. Defaults include `min_event_rate=5.0`, `max_zero_window_proportion=0.1`, `min_windows=30`, `confidence_level=0.90`, and `roll_step="1 day"`.
