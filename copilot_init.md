# Copilot project bootstrap for count_ts_window_selector

## Project purpose
This project selects and models observation windows for higher-event-rate timestamp streams. The operational interface performs fresh rolling `(H, W)` estimation after a user approves the recurring daily active window.

For every rolling increment:

1. Start on the requested calendar date.
2. Evaluate every user-supplied candidate macro horizon `H` and micro-window `W` independently.
3. Reset micro-windows and same-day autoregressive history at each active-period boundary.
4. Apply active-window, event-rate, zero-proportion, alignment, boundary, and coverage gates before modeling.
5. Screen valid W candidates per H with the slot-stratified Fano statistic, isolating deterministic within-day shape from between-day drift and excess local dispersion.
6. Retain all equidispersed widths in `W_eq(H)`. If `W_eq(H)` is empty, filter by `F_cond <= max_fano_factor` and retain one fallback: minimum `F_cond`, or minimum `abs(F_cond - 1)` among positive underdispersed candidates.
7. Fit only retained candidates with a GPy Poisson/Laplace GP and same-day Markov lag features.
8. Classify held-out-day residual dispersion as equidispersed, overdispersed, or underdispersed.
9. Route equidispersion to Poisson, overdispersion to moment-estimated NB, and underdispersion to Generalized Poisson GP1.
10. Select the 1-SE base-grid Logarithmic-Score optimum: narrowest model-valid retained `W`, then shortest supporting `H`.
11. Return the daily representation, W selection method, model-family result, GP/AR diagnostics, and variance report.
12. Advance by `roll_step` and refit H, W, Markov order, GP parameters, and dispersion independently.

A previous increment's H, W, model family, GP, Markov order, or dispersion estimate is never carried forward as authority. Stratified Fano acceptance is not proof of a homogeneous Poisson point process or independent increments. Discretization is computationally necessary for routine stateless refitting and operationally native to scheduling blocks; H and W are therefore governed as a count-process variance-bounding problem, not treated as fixed preprocessing.

The implementation uses the GPy Poisson/Laplace GP as a consistent quasi-likelihood estimator of the conditional mean curve. NB remains an operational moment-based residual dispersion fallback rather than exact GPy NB likelihood inference; GP1 is the operational underdispersion likelihood. Held-out `phi_hat_P` and `alpha_hat` must be estimated only on out-of-fold validation days so pre-GP Fano screening cannot introduce optimism into predictive intervals. Mutual-information order selection and exact count-likelihood NB/GP1 fitting remain planned extensions.

The core package is `count_ts_window_selector`, defined in `src/count_ts_window_selector/__init__.py` and `src/count_ts_window_selector/__main__.py`. The design distinguishes package-level model validation from optional client-side residual/error profiling; the package must expose fit artifacts so clients can profile residuals independently.

## Repository layout
- `src/count_ts_window_selector/` — package implementation
- `data/` — normalized timestamp datasets and generated operational data
- `documentation/consolidated_doc.md` — publication-oriented consolidated manuscript and current active design narrative; use Section 2.0 and Figures 1–2 before detailed methodology subsections
- `documentation/diagrams/fig1_pipeline_schematic.pdf/.tex` — pipeline schematic
- `documentation/diagrams/fig2_temporal_mechanics.pdf/.tex/.svg` — rolling, cross-validation, and lag-reset schematic
- `documentation/introduction.md` — manuscript Section 1 introduction draft
- `documentation/methodology.md` — manuscript Section 2 methodology draft
- `documentation/simulation.md` — manuscript Section 3 simulation-study draft
- `documentation/empirical_application_rolling_val.md` — manuscript Section 4 empirical and rolling-validation draft
- `documentation/discussion_and_conclusion.md` — completed manuscript Section 5 practitioner guidance, limitations, conclusion, and software availability
- `documentation/paper_plan.md` — manuscript outline and section plan
- `documentation/` is intentionally ignored by Git; keep manuscript and design files local unless repository policy is deliberately changed
- `README.md` — public API and usage overview
- `time_window_selection_requirements.md` — tracked requirements summary; preserve alignment with the implemented per-H Fano fallback and `w_selection_method` reporting
- `notebooks/retail_download.ipynb` — Olist download/normalization only
- `notebooks/seattle_library_download.ipynb` — Seattle physical-checkout download/normalization only
- `notebooks/rolling_evaluation_example.ipynb` — executed three-dataset, two-increment rolling evidence and W-selection reporting
- `notebooks/api_overview.ipynb` — shared active-window and rolling analysis for Seattle and Olist
- `pyproject.toml` — package dependencies, including GPy, NumPy, and scipy
- `uv.lock` — resolved dependency lock
- `tests/test_requirements.py` — focused requirement, rolling, GP/AR, NB/GP1, bootstrap, and variance-report tests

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

The GP implementation uses GPy 1.13.1 with a Poisson likelihood, Laplace latent-function inference, and an additive covariance: intra-day Matérn-3/2 plus trend, day-of-week, and AR kernels. Boundary-masked lag availability indicators accompany log-count lags. The environment uses NumPy 1.26 and below-2.0 NumPy compatibility for GPy/Paramz; preserve this version constraint and update `uv.lock` when dependency metadata changes.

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
    max_fano_factor=None,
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
- `recommended_window`, `micro_recommendation`, and `w_selection_method` (`equidispersion` or `minimum F(H,W)`);
- `model_family`: `poisson`, `negative_binomial`, or `generalized_poisson`;
- `model_result`: Markov order, GP diagnostics, fitted means, and rejection codes;
- `variance_report`: raw sample variance plus Poisson/NB/GP1 model-adjusted dispersion, two-component variance (`within_day_variance` and `between_days_variance`), and complete-day bootstrap fields;
- `candidate_audit` for every candidate H and W, including screen eligibility, retention, and W selection method;
- `candidate_pairs` for every model-valid `(H, W)`;
- `daily_table`, or `None` only when no model-valid pair remains;
- `status`, either `recommended` or `no_reliable_pair`.

`candidate_horizons` and `candidate_windows` remain user-supplied. For each H, `evaluate_horizon` exposes `retained_windows`, `admissible_window_found`, and `w_selection_method`; `candidate_windows` retains the full audit. The native rolling API fits retained widths only, applies 1-SE base-grid LogS selection across all model-valid retained pairs, then chooses the narrowest valid W and shortest supporting H. `max_fano_factor=None` disables the optional severe-drift ceiling; when supplied, it must be positive and finite.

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

`evaluate_horizon`, `tune_horizon_windows`, `recommend_optimal_horizon`, and `recommend_optimal_micro_window` remain lower-level or exploratory APIs. `fit_window_count_model` is the direct GP/AR fitting API for already aggregated daily active-window counts; it applies held-out residual routing to Poisson, moment-based NB, or Generalized Poisson GP1.

## Data conventions
- normalized timestamp datasets are single-column CSV files with a `timestamp` column
- package parsers accept ISO-like fractional timestamps and normalize them through microsecond precision
- Olist source: `data/olist-retail_timestamp_events_2018_H1.csv`, derived from `order_purchase_timestamp` for `[2018-01-01, 2018-07-01)`
- Seattle source: `data/seattle-library-checkouts_timestamp_events_2019_H1.csv`, derived from `CheckoutDateTime` for `[2019-01-01, 2019-07-01)`
- London source: `data/london-fire-brigade_timestamp_events_2024_H1.csv`, derived from the 2024-onward London Fire Brigade incident workbook; the older `data/london-fire-brigade_timestamp_events.csv` is a 28-day January 2024 example
- event data and pre-aggregated count data must be consistently timezone-aware or consistently timezone-naive
- micro-window widths are positive integers in units of `base_resolution`; at one-hour resolution, W=10 is ten hours
- download notebooks are acquisition/normalization only; put active-window and rolling analysis in `api_overview.ipynb`

## Rolling and model semantics
- candidate H values are whole calendar-day durations supplied by the caller
- evaluation intervals are half-open: `[start_date, start_date + H)`
- active intervals are separate by date; micro-windows and autoregressive histories reset at each active-period start
- `boundary_policy="error"` is the default; incomplete horizons are not silently evaluated
- active-slot selection requires 80% non-zero-day support by default; the proposed active window must have no more than 10% zero slots
- hold an approved active window fixed within a stationary operating season for auditability; rerun `select_active_window` if trailing outside-window leakage exceeds the governance threshold (for example 5%) or operating hours change
- suitability is evaluated before W coverage, Fano analysis, or GP fitting
- base-resolution grids include explicit zero-count intervals
- every `(H, W)` pair is evaluated independently at each increment
- per H, retain all equidispersed W candidates; if none exists, retain exactly one eligible minimum-`F(H,W)` fallback
- underdispersed fallback minimizes `abs(F_cond - 1)` among positive candidates; otherwise fallback minimizes `F_cond`
- slot-stratified Fano and held-out Pearson dispersion are separate diagnostics
- minimizing stratified Fano rather than raw sample variance avoids aggregation-scaling bias across W and removes deterministic diurnal peak shape from the screen
- equidispersed residuals continue through the Poisson branch
- overdispersed residuals use held-out complete-day moment estimation for NB
- underdispersed residuals route to Generalized Poisson GP1, not a rejection branch
- complete-day bootstrap replicates resample held-out `(Y, mu_hat, f_hat, sigma_f2)` tuples
- each bootstrap alpha is clamped at zero; fewer than 5% positive replicates downgrade the candidate to Poisson
- NB fitting reports Markov order, convergence diagnostics, fitted means, uncertainty, the within-day/between-days variance decomposition, and bootstrap status
- native package policy uses 1-SE base-grid LogS: narrowest valid W, then shortest supporting H
- `no_reliable_pair` occurs only when every `(H, W)` fails boundary, suitability, coverage, model-fit, residual, bootstrap, or variance-validation gates
- `roll_step` defaults to one positive whole calendar day
- H, W, Markov order, GP, model family, and dispersion are freshly estimated after every roll
- overlapping increments are operational observations, not independent statistical replicates

## Expected output interpretation
- `observed_event_rate` must pass `min_event_rate`; `zero_window_proportion` must pass `max_zero_window_proportion`
- inspect `candidate_audit`, `candidate_pairs`, `model_family`, and `model_result` for every increment
- `recommended_window` is the native narrowest 1-SE model-valid W; it is not a closeness-to-one Fano ranking
- `w_selection_method` reports `equidispersion` or `minimum F(H,W)` and is required for selected rolling increments
- NB increments expose `model_result["markov_order"]`, `model_result["diagnostics"]`, and `variance_report`
- the primary `variance_report` fields are `two_component_variance` and `finite_sample_decomposition`; they distinguish `within_day_variance` (conditional count variability plus latent fit uncertainty) from `between_days_variance` (variation of fitted daily trajectories), plus branch-specific bounds and bootstrap status
- complete-day bootstrap status is `computed`, `computed_downgraded_to_poisson`, `insufficient_day_groups`, or `observation_day_ids_unavailable`
- positive-alpha fraction is reported for NB bootstrap replicates
- raw sample variance and the two-component model-adjusted variance are separate quantities; `four_component_variance` is retained only as a deprecated compatibility alias
- `model_family="generalized_poisson"` means residual underdispersion is represented operationally, not mechanistically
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
- keep shared Seattle/Olist analysis in `api_overview.ipynb`: active-window screen, two increments, model-family audit, largest-valid-W illustration, variance report, and daily representation
- use `notebooks/rolling_evaluation_example.ipynb` for the shared three-dataset rolling example and W-selection audit
- keep London-specific exploratory analysis in `london_fire_brigade_analysis.ipynb` or a clearly labeled manuscript appendix
- do not duplicate timestamp parsing, hourly aggregation, GP fitting, or daily-table construction in notebooks when package APIs exist
- `api_overview.ipynb` intentionally differs from package policy by choosing the largest model-valid W for illustration; label that distinction clearly
- never treat the previous increment's H, W, Markov order, GP, or dispersion as authority for the next increment
- use `min_windows=30` as the production default; lower values require an explicit exploratory label
- keep documentation synchronized with `roll_macro_window`, `fit_window_count_model`, and `report_window_variance`
- do not describe `selected_window` from full-range diagnostics as the rolling recommendation
- treat `documentation/consolidated_doc.md` plus current implementation/tests as the active design authority; do not recreate separate D2 design artifacts
- when discussing the statistical interpretation, distinguish conditional distribution, serial dependence, functional mean variation, and residual overdispersion
- do not describe Fano acceptance as proof of homogeneous Poisson behavior, and do not describe NB acceptance as proof of a Gamma-Poisson mechanism
- GPy supplies Poisson-Laplace count inference and conditional-mean quasi-likelihood estimation; exact NB/GP1 likelihood inference remains a future extension
- coarse `W > Delta` sub-slot weights are pooled from historical `B_{H*,r}` data and evaluated on the base grid; coarse candidates win only when base-grid likelihood improves, not because they smooth peaks
- daily exports begin at the first full day and end at the last full day in the selected H, with omission metadata retained
- TSEDA exports remain two-column `window_midpoint,arrival_intensity` files with explicit sampling period and units

### Manuscript preparation status

The manuscript work is organized as separate Section drafts under `documentation/`:

- `introduction.md` contains the revised Section 1 and links the paper to the implemented GPy count-GP pipeline.
- `methodology.md` contains Sections 2.1–2.7, including active-window localization, slot-stratified Fano screening, additive GP/AR fitting, Pearson residual classification, GP1/NB routing, law-of-total-variance reporting, and `algorithm2e` Algorithm 1.
- `simulation.md` contains the controlled DGP, boundary-recovery, horizon/window-selection, prequential, Monte Carlo, and reporting plan for Section 3.
- `empirical_application_rolling_val.md` contains Section 4 drafts for Seattle, Olist, and London. It includes two-executed-increment results, separate NB and Poisson variance tables, and the planned $R=30$ daily prequential horizon.
- `discussion_and_conclusion.md` contains completed Section 5 text on practitioner selection of $A$ and $H$, statistically constrained selection of $W$, GPy/NB interpretation, limitations, conclusion, and software availability.

Current empirical manuscript facts:

- The executed `rolling_evaluation_example.ipynb` verifies two increments for each of Seattle, Olist, and London and asserts non-null H/W plus a valid W selection method.
- Current Seattle results select $H=30$ days then $H=14$ days, always $W=1$ hour; both use `minimum F(H,W)`.
- Current Olist results select $H=30$ days and $W=1$ hour in both increments; both use `minimum F(H,W)`.
- Current London 2024 H1 results select $H=14$ days and $W=1$ hour in both increments; both use `equidispersion`.
- London is a full-day `[00:00,24:00)` active period in the H1 screen, with 180 complete days and zero outside-event proportion.
- The largest-valid-$W$ illustration selects $W=10$ hours for Seattle, $W=17$ hours for Olist, and $W=12$ hours for London under $H=30$ days. These are illustrations, not native package recommendations.
- London Poisson variance uses the two-component model-adjusted decomposition: within-day count and latent uncertainty plus between-days trajectory variation, with zero dispersion excess.
- A complete empirical Randomized PIT, log-score, energy-score, Diebold-Mariano, and shape-diagnostics run is not yet executed for all three datasets. Manuscript text must label these as future/required validation until results exist.
- The prequential benchmark plan evaluates $R=30$ consecutive increments with $s_R=1$ day per dataset: 300 hourly observations for Seattle, 510 for Olist, and 720 for London. Consecutive origins overlap, so Energy Score differences use Newey-West HAC variance with the Harvey-Leybourne-Newbold small-sample adjustment. Discrete predictive distributions use GPy Laplace latent-intensity draws followed by Poisson, moment-based NB, or GP1 count sampling according to the active branch.

Keep all manuscript drafts aligned with Section 2's implementation: discretization as a count-process variance-bounding choice, stratified Fano with equidispersion-first per-H minimum-F fallback, additive GPy Poisson-Laplace conditional-mean quasi-likelihood GP, moment-based NB fallback, GP1 underdispersion branch, strictly held-out Pearson dispersion and alpha estimation, complete-day bootstrap with clamped alpha and Poisson downgrade, within-day/between-days variance decomposition, and native 1-SE $W$/$H$ selection. Coarse W candidates must be disaggregated to and scored on the base grid, so smoothing alone cannot justify their selection. Report mean wall-clock runtime per rolling origin, hardware, and software when publishing computational-tractability evidence for \(n_{H,W}\le720\). GPy supplies fitted count-scale means and Laplace posterior uncertainty; do not describe the NB branch as exact GPy NB-likelihood inference or a log-plus-one/sklearn Gaussian regression.

# Quick validation commands
```bash
cd /home/rajiv/programming/count_ts_window_selector

# Package and integration regressions, including GP/AR, NB/GP1 fallback,
# stratified Fano, 1-SE selection, bootstrap, and variance-reporting tests.
./.venv/bin/python -m pytest -q

# Download notebooks must remain acquisition/normalization-only.
./.venv/bin/python -m jupyter nbconvert --to notebook --execute \
  notebooks/retail_download.ipynb \
  --output /tmp/retail_download.executed.ipynb
./.venv/bin/python -m jupyter nbconvert --to notebook --execute \
  notebooks/seattle_library_download.ipynb \
  --output /tmp/seattle_library_download.executed.ipynb \
  --ExecutePreprocessor.timeout=1200

# Shared Seattle/Olist active-window, model-selection, largest-valid-W,
# variance, and daily-table analysis.
./.venv/bin/python -m jupyter nbconvert --to notebook --execute \
  notebooks/api_overview.ipynb \
  --output /tmp/api_overview.executed.ipynb \
  --ExecutePreprocessor.timeout=1800

# Executed three-dataset W-screening and rolling-selection evidence.
./.venv/bin/python -m jupyter nbconvert --to notebook --execute \
  notebooks/rolling_evaluation_example.ipynb \
  --output /tmp/rolling_evaluation_example.executed.ipynb \
  --ExecutePreprocessor.timeout=1800
```

A successful package run reports the current pytest pass count, including GP/AR fitting and deterministic Poisson fixtures. Re-run the suite after implementation changes rather than relying on a fixed historical count. Re-estimate empirical selections rather than hard-coding them into tests or API logic. The Seattle/Olist overview and London H1 run are separate evidence sources and must not be mixed as independent replicates.

## Notes for future agents
This project targets higher-event-rate count data. Sparse or zero-heavy series still belong outside the non-hurdle workflow. The current production defaults are `min_event_rate=5.0`, `max_zero_window_proportion=0.1`, `min_windows=30`, `confidence_level=0.90`, and `roll_step="1 day"`.

The implemented rolling workflow evaluates every `(H, W)` independently, uses slot-stratified Fano to retain all equidispersed widths per H or one minimum-F fallback, fits only retained additive GPy Poisson-Laplace GP/AR candidates, routes residual over/underdispersion through NB/GP1, applies clamped held-out complete-day bootstrap logic, and returns `no_reliable_pair` only after all candidates fail. The native selection policy is 1-SE base-grid LogS across retained model-valid pairs, narrowest valid W, then shortest supporting H. Every recommended increment reports `w_selection_method` as `equidispersion` or `minimum F(H,W)`.

Current status boundaries:
- implemented: active-window screen, slot-stratified Fano, per-H equidispersion-first/minimum-F fallback, W-selection provenance, same-day boundary-masked AR features, Markov-order search, additive GPy 1.13.1 Poisson-Laplace fitting, moment-based NB fallback, Generalized Poisson GP1 routing, held-out complete-day bootstrap with alpha clamping and Poisson downgrade, within-day/between-days variance reports, and 1-SE LogS pair selection
- manuscript Section 5: practitioner guidance for active-window $A$, candidate-horizon $H$, and statistically constrained micro-window $W$, limitations, conclusion, and software availability
- planned: exact count-likelihood GP, separately selectable quasi-Poisson family, mutual-information-based nonlinear order selection, automatic population-tail moment estimation, and complete row-level residual/profile export for independent client tooling

Do not claim a planned extension is implemented. Use [documentation/consolidated_doc.md](documentation/consolidated_doc.md) together with the current implementation and tests as the active design authority, and preserve package/client separation for post-GP residual profiling. Because `documentation/` is ignored by Git, do not silently change tracking or rewrite history for manuscript drafts without an explicit repository-policy decision.
