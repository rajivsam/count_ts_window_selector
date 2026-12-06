# Copilot project bootstrap for count_ts_window_selector

## Project purpose
This project selects and models observation windows for higher-event-rate timestamp streams. The operational interface performs fresh rolling `(H, W)` estimation after a user approves the recurring daily active window.

For every rolling increment:

1. Start on the requested calendar date.
2. Evaluate every user-supplied candidate macro horizon `H` and micro-window `W` independently.
3. Reset micro-windows and same-day autoregressive history at each active-period boundary.
4. Apply active-window, event-rate, zero-proportion, alignment, boundary, and coverage gates before modeling.
5. Accept equidispersed candidates through the Poisson branch.
6. For rejected Fano candidates, fit a transformed-count scikit-learn GP with same-day Markov lag features.
7. Classify held-out-day residual dispersion as equidispersed, overdispersed, or underdispersed.
8. Route overdispersion through NB moment estimation and finite-sample tail-corrected variance accounting; explicitly report underdispersion without forcing an NB fit.
9. Select the narrowest model-valid `W`, then apply the configured horizon tie-break among supporting `H` candidates.
10. Return the daily representation, model-family result, GP/AR diagnostics, and variance report.
11. Advance by `roll_step` and refit H, W, Markov order, GP parameters, and dispersion independently.

A previous increment's H, W, model family, GP, Markov order, or dispersion estimate is never carried forward as authority. Passing Poisson Fano diagnostics is not proof of a homogeneous Poisson point process or independent increments. The current overdispersion implementation selects `negative_binomial`; a separately selectable quasi-Poisson family, exact count-likelihood GP, mutual-information order selection, and automatic population-tail bounds remain planned extensions.

The core package is `count_ts_window_selector`, defined in `src/count_ts_window_selector/__init__.py` and `src/count_ts_window_selector/__main__.py`. The design distinguishes package-level model validation from optional client-side residual/error profiling; the package must expose fit artifacts so clients can profile residuals independently.

## Repository layout
- `src/count_ts_window_selector/` — package implementation
- `data/` — normalized timestamp datasets and generated operational data
- `documentation/count_data_modeling_design.md` — sole authoritative consolidated statistical, rolling, GP/AR, tail-correction, and variance-accounting design
- `documentation/` — contains only the unified design document; former D2/LaTeX/SVG/PDF design artifacts were removed
- `README.md` — public API and usage overview
- `time_window_selection_requirements.md` — legacy requirements; migrate contradictions to the unified design rather than treating them as newer authority
- `notebooks/retail_download.ipynb` — Olist download/normalization only
- `notebooks/seattle_library_download.ipynb` — Seattle physical-checkout download/normalization only
- `notebooks/api_overview.ipynb` — shared active-window and rolling analysis for Seattle and Olist; illustrates two increments and the largest model-valid W
- `pyproject.toml` — package dependencies, including scipy and scikit-learn
- `uv.lock` — resolved dependency lock
- `tests/test_requirements.py` — focused requirement, rolling, GP/AR, NB, tail-correction, and variance-report tests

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

The GP implementation uses scikit-learn. Do not remove `scikit-learn>=1.4.0` from `pyproject.toml`; update `uv.lock` when dependency metadata changes.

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

For timestamp datasets, use active-window screening followed by rolling model selection:

```python
from count_ts_window_selector import (
    CountModelConfig,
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
```

Each increment contains:

- `macro_window`, `macro_start_date`, and `macro_end_date`;
- `recommended_window` and `micro_recommendation`;
- `model_family`: currently `poisson` or `negative_binomial`;
- `model_result`: Markov order, GP diagnostics, fitted means, and rejection codes;
- `variance_report`: raw sample variance and, for NB candidates, finite-sample tail-corrected bounds;
- `candidate_audit` for every candidate H and W model branch;
- `candidate_pairs` for every model-valid `(H, W)`;
- `daily_table`, or `None` only when no model-valid pair remains;
- `status`, either `recommended` or `no_reliable_pair`.

`candidate_horizons` and `candidate_windows` remain user-supplied. The native rolling API selects the narrowest model-valid W. `notebooks/api_overview.ipynb` separately illustrates selecting the largest valid W without changing package policy.

For one concrete H/W block, use `report_window_variance` with either prepared W counts or source data:

```python
from count_ts_window_selector import report_window_variance

report = report_window_variance(
    data=DATA_FILE,
    active_window=active_window,
    start_date="2019-02-16",
    horizon_window="30 days",
    window_size=10,
    base_resolution="1h",
)
```

`evaluate_horizon`, `tune_horizon_windows`, `recommend_optimal_horizon`, and `recommend_optimal_micro_window` remain lower-level or exploratory APIs. `fit_window_count_model` is the direct GP/AR/NB fitting API for already aggregated daily active-window counts.

## Data conventions
- normalized timestamp datasets are single-column CSV files with a `timestamp` column
- package parsers accept ISO-like fractional timestamps and normalize them through microsecond precision
- Olist source: `data/olist-retail_timestamp_events_2018_H1.csv`, derived from `order_purchase_timestamp` for `[2018-01-01, 2018-07-01)`
- Seattle source: `data/seattle-library-checkouts_timestamp_events_2019_H1.csv`, derived from `CheckoutDateTime` for `[2019-01-01, 2019-07-01)`
- event data and pre-aggregated count data must be consistently timezone-aware or consistently timezone-naive
- micro-window widths are positive integers in units of `base_resolution`; at one-hour resolution, W=10 is ten hours
- download notebooks are acquisition/normalization only; put active-window and rolling analysis in `api_overview.ipynb`

## Rolling and model semantics
- candidate H values are whole calendar-day durations supplied by the caller
- evaluation intervals are half-open: `[start_date, start_date + H)`
- active intervals are separate by date; micro-windows and autoregressive histories reset at each active-period start
- `boundary_policy="error"` is the default; incomplete horizons are not silently evaluated
- active-slot selection requires 80% non-zero-day support by default; the proposed active window must have no more than 10% zero slots
- suitability is evaluated before W coverage, Fano analysis, or GP fitting
- base-resolution grids include explicit zero-count intervals
- every `(H, W)` pair is evaluated independently at each increment
- raw Fano direction is `equidispersed`, `overdispersed`, or `underdispersed`
- equidispersed candidates continue through the Poisson branch
- rejected/overdispersed candidates fit a transformed-count GP with same-day AR lag features; the current residual-overdispersion fallback is NB
- underdispersion is exported explicitly and is not forced through NB
- NB fitting uses held-out-day residual dispersion and reports Markov order, convergence diagnostics, fitted means, uncertainty, and a finite-sample variance report
- native package policy selects the narrowest model-valid W, then applies the configured H tie-break
- `no_reliable_pair` occurs only when every `(H, W)` fails boundary, suitability, coverage, model-fit, residual, tail-support, or variance-validation gates
- `roll_step` defaults to one positive whole calendar day
- H, W, Markov order, GP, model family, and dispersion are freshly estimated after every roll
- overlapping increments are operational observations, not independent statistical replicates

## Expected output interpretation
- `observed_event_rate` must pass `min_event_rate`; `zero_window_proportion` must pass `max_zero_window_proportion`
- inspect `candidate_audit`, `candidate_pairs`, `model_family`, and `model_result` for every increment
- `recommended_window` is the native narrowest model-valid W; it is not a closeness-to-one Fano ranking
- NB increments expose `model_result["markov_order"]`, `model_result["diagnostics"]`, and `variance_report`
- the variance report distinguishes direct sample variance, NB total variance, exact tail-corrected bound, conservative bound, tail counts, and bootstrap status
- a 99th-percentile truncation threshold requires an explicit empirical tail term; do not omit the tail or call a sample-conditional maximum-M bound a population guarantee
- raw sample variance, fitted conditional variance, and tail-corrected bounds are different quantities and must not be interchanged
- `model_family="poisson"` means local equidispersion compatibility, not proof of homogeneity or independence
- `model_family="negative_binomial"` is an operational overdispersion model, not proof of a Gamma-Poisson mechanism
- `status="no_reliable_pair"` is valid only after every candidate is rejected; overdispersion alone must not create it

## Client-side residual profiling
- detailed post-GP error analysis is an independent client responsibility
- the package owns the minimum validation gates required to classify and select a model
- clients may add residual plots, calibration, heteroscedasticity, influence, nonlinear dependence, mutual-information, and domain-specific diagnostics
- package fit artifacts should expose observations, fitted means, uncertainty, residuals, Pearson residuals, fold identifiers, selected AR lags, GP kernel metadata, and thresholds
- client profiling must preserve the original increment identity and must not silently mutate the package-returned H, W, model family, or variance report
- full row-level residual/profile export is a required design extension and should be reported as such until implemented end to end

## Project-specific guidance
- do not assume the notebook working directory is the repository root; walk upward to `src/count_ts_window_selector`
- keep `retail_download.ipynb` and `seattle_library_download.ipynb` download/normalization-only
- keep shared analysis in `api_overview.ipynb`: active-window screen, two increments, model-family audit, largest-valid-W illustration, variance report, and daily representation
- do not duplicate timestamp parsing, hourly aggregation, GP fitting, or daily-table construction in notebooks when package APIs exist
- `api_overview.ipynb` intentionally differs from package policy by choosing the largest model-valid W for illustration; label that distinction clearly
- never treat the previous increment's H, W, Markov order, GP, or dispersion as authority for the next increment
- use `min_windows=30` as the production default; lower values require an explicit exploratory label
- keep documentation synchronized with `roll_macro_window`, `fit_window_count_model`, and `report_window_variance`
- do not describe `selected_window` from full-range diagnostics as the rolling recommendation
- keep `documentation/count_data_modeling_design.md` as the single authoritative design; do not recreate separate D2, LaTeX, SVG, or PDF design artifacts in `documentation/`
- when discussing the statistical interpretation, distinguish conditional distribution, serial dependence, functional mean variation, and residual overdispersion
- do not describe Fano acceptance as proof of homogeneous Poisson behavior, and do not describe NB acceptance as proof of a Gamma-Poisson mechanism
- the current transformed-count scikit-learn GP is an approximation, not an exact Poisson/NB GP likelihood
- daily exports begin at the first full day and end at the last full day in the selected H, with omission metadata retained
- TSEDA exports remain two-column `window_midpoint,arrival_intensity` files with explicit sampling period and units

## Quick validation commands
```bash
cd /home/rajiv/programming/count_ts_window_selector

# Package and integration regressions, including GP/AR, NB fallback,
# tail-correction identities, and underdispersion reporting.
./.venv/bin/python -m pytest -q

# Download notebooks must remain acquisition/normalization-only.
./.venv/bin/python -m jupyter nbconvert --to notebook --execute \
  notebooks/retail_download.ipynb \
  --output /tmp/retail_download.executed.ipynb
./.venv/bin/python -m jupyter nbconvert --to notebook --execute \
  notebooks/seattle_library_download.ipynb \
  --output /tmp/seattle_library_download.executed.ipynb \
  --ExecutePreprocessor.timeout=1200

# Shared active-window, model-selection, largest-valid-W, variance, and
# daily-table analysis for both six-month datasets.
./.venv/bin/python -m jupyter nbconvert --to notebook --execute \
  notebooks/api_overview.ipynb \
  --output /tmp/api_overview.executed.ipynb \
  --ExecutePreprocessor.timeout=1800
```

A successful package run currently reports `49 passed`. The real-data overview currently selects native W=1 hour under the shortest H=14-day NB recommendation for both datasets; the largest-valid-W illustration selects W=10 hours for Seattle and W=17 hours for Olist under H=30 days. Re-estimate these values rather than hard-coding them into tests or API logic.

## Notes for future agents
This project targets higher-event-rate count data. Sparse or zero-heavy series still belong outside the non-hurdle workflow. The current production defaults are `min_event_rate=5.0`, `max_zero_window_proportion=0.1`, `min_windows=30`, `confidence_level=0.90`, and `roll_step="1 day"`.

The implemented rolling workflow evaluates every `(H, W)` independently, tries Poisson-equidispersion first, routes rejected overdispersed candidates through transformed-count GP/AR/NB modeling, reports underdispersion explicitly, and returns `no_reliable_pair` only after all candidates fail. The native selection policy is narrowest model-valid W, then the configured H tie-break.

Current status boundaries:
- implemented: active-window screen, Poisson Fano branch, same-day AR features, Markov-order search, transformed-count scikit-learn GP, NB fallback, explicit underdispersion, finite-sample exact/conservative tail corrections, direct/reportable variance APIs, and complete-day bootstrap in the implemented report path
- planned: exact count-likelihood GP, separately selectable quasi-Poisson family, mutual-information-based nonlinear order selection, automatic population-tail moment estimation, and complete row-level residual/profile export for independent client tooling

Do not claim a planned extension is implemented. Keep [documentation/count_data_modeling_design.md](documentation/count_data_modeling_design.md) as the sole design authority and preserve package/client separation for post-GP residual profiling.
