---
header-includes:
  - \usepackage{amsmath}
  - \usepackage{amssymb}
  - \usepackage{mathtools}
---

# Selecting Time Windows for Count Time Series

This document is the authoritative requirements source for the project. Other
summaries must be derived from it rather than maintaining a parallel
requirements specification.

## Scope of the Current Iteration

The current iteration is limited to higher-event-rate time series for which a Poisson-like approximation can be useful. The primary workflow has two ordered APIs:

1. **Active-window screening API.** It proposes a recurring daily active interval or raises an error recommending hurdle or zero-inflated modeling. The user reviews and explicitly supplies the approved interval.
2. **Rolling pair-selection API.** At each requested start date, it evaluates a grid of candidate macro horizons and micro widths, selects the narrowest Fano-compatible width and a supporting macro horizon, returns that increment's daily representation, advances by `roll_step`, and re-estimates both H and W.

Global macro tuning and concrete-block recommendation remain available as exploratory utilities. They are not carried into the rolling API as fixed answers.

The active window is a half-open time-of-day interval, such as `[08:00, 23:00)`. It may repeat on each calendar date, but one day's analysis must not join an inactive period from the previous or next day. A user-approved active interval constitutes an operational day for this workflow.

Low-event-rate and zero-heavy series need a different model. If a stable, sufficiently active interval cannot be found, the package must direct the user toward hurdle or zero-inflated count modeling. That modeling workflow remains outside the scope of this iteration.

## Overview

Count data arise in many operational settings, including hospital admissions, emergency response demand, and retail transactions. Some settings are active for only part of each day. Including predictable inactive hours can make an otherwise suitable process appear sparse or zero-inflated.

The package therefore separates two operational stages:

1. determine and approve a recurring daily active window; and
2. at every rolling start, jointly evaluate candidate `(H, W)` pairs, select the narrowest accepted W and a supporting H, and export that increment.

The active-window API reports a proposed daily operational period and the events outside it. A seven-day macro candidate means seven calendar dates, each represented by its approved active interval. After the roll advances, neither the previous H nor W is assumed valid; the complete candidate grid is evaluated again.

The sample Fano factor is the primary micro-window diagnostic:

\[
F = \frac{S^2}{\bar{N}}
\]

where \(\bar{N}\) is the mean count and \(S^2\) is the sample variance. Under a Poisson process, the variance is equal to the mean and the Fano factor is approximately 1.

## Problem Statement

Planning systems need event counts at a useful time scale. A dataset may contain many events during operating hours but almost none overnight. If the analysis treats all 24 hours as active, those predictable inactive periods can create excessive zeros and distort a Poisson compatibility test.

The project addresses two distinct questions:

- Is there a recurring, sufficiently dense active period within each day?
- If the user approves that period, what micro-window width is compatible with Poisson-like counts inside it?

The project may also ask over how many calendar dates the micro-window result remains stable. That macro-horizon question is separate from active-window selection.

## Project Objective

This project will provide a modular and reproducible method for:

1. Building a complete base-resolution count profile across the day, including zero intervals.
2. Finding a stable contiguous active period or rejecting the series for this non-hurdle workflow.
3. Reporting event counts and event proportions outside the proposed active period.
4. Accepting a user-approved active window as an explicit input to selection.
5. Screening active intervals for sparsity and zero inflation.
6. Evaluating candidate `(H, W)` pairs at each rolling start date.
7. Per H, retaining all widths whose slot-stratified Fano estimate is inside the configured confidence interval. If none is equidispersed, retain the eligible minimum-F(H,W) width (the closest underdispersed width to 1 when underdispersion is present), then compare retained pairs and apply an explicit H tie-break.
8. Reporting whether the retained W was selected by equidispersion or the minimum-F(H,W) fallback.
9. Repeating the full pair search after each configurable roll step.
10. Exporting active-window-based daily tables and TSEDA-style intensity series for each selected increment pair.

## Architectural Principles

The analysis must use modular, stateless components. Active-window screening, temporal extraction, micro-window evaluation, horizon tuning, and reporting must not depend on hidden state.

The active-window screening API must run before micro-window selection. Its result is advisory. It must not automatically become the active window used by later APIs. The user must explicitly review and supply the approved active window.

The design should distinguish the following terms:

- **Event data:** Individual timestamped arrivals.
- **Count series:** Timestamp-indexed, non-negative counts at a regular base resolution.
- **Base resolution:** The smallest regular sampling interval, such as one hour.
- **Time-of-day slot:** A base-resolution interval measured relative to the calendar date, such as 08:00 to 09:00.
- **Daily active window:** A user-approved, contiguous half-open time-of-day interval repeated on each complete day, such as `[08:00, 23:00)`.
- **Effective operational day:** The daily active interval for one calendar date.
- **Candidate micro-window:** A positive integer number of base-resolution intervals used for sampling within each active window.
- **Macro-horizon:** A number of calendar dates whose daily active intervals are included in one evaluation.
- **Day reset policy:** Every daily active interval starts a new micro-window partition at its own active-window start. No micro-window may carry into another day or span inactive time.
- **Complete day:** A calendar date for which the full approved active window is covered by the source data and can be evaluated.

If an active window crosses midnight, its day assignment and circular behavior must be defined explicitly. The preferred initial implementation rejects ambiguous circular windows. A complete 24-hour operational day is not circular: it must be represented explicitly as `[00:00, 24:00)`.

## Temporal Subset Extraction

### Inputs

The active-window screening API must accept an event dataset or timestamp-indexed count series, the datetime column, the base resolution, and screening configuration. For a count series, it must also accept the count-column name.

The micro-window selection and export APIs must accept the same data inputs plus:

- the user-approved daily `active_window`;
- a first date or start policy;
- a `horizon_window` expressed in whole calendar days, or `None` for all available complete days;
- the base resolution; and
- an explicit boundary policy for incomplete first and last days.

The active window must be validated before extraction. It must align with the configured base-resolution grid and have a positive duration. Ambiguous circular windows are invalid unless circular-window support is explicitly configured. The end time `24:00` is valid when the active window begins at `00:00` and represents the full calendar day.

### Validation and Ordering

The datetime column must exist, contain valid timestamps, and contain no missing or invalid values. The software must establish a consistent timezone policy: values must be either consistently timezone-aware or consistently timezone-naive within an analysis.

All records must be sorted in ascending chronological order before extraction. Duplicate event timestamps are valid. Duplicate timestamps in a pre-aggregated count series must either be combined according to a documented rule or rejected explicitly.

### Evaluation Interval

For an approved active window `[start_time, end_time)`, extraction creates one interval for each included calendar date:

\[
[d + \text{start\_time}, d + \text{end\_time})
\]

A record exactly at the active-window start is included. A record exactly at the end is excluded.

A bounded macro-horizon contains a specified number of consecutive calendar dates. `horizon_window = None` means all complete dates for which the full active window is covered. The active intervals remain separate. They must not be concatenated across the inactive overnight gap in a way that permits a micro-window to span dates.

### Boundary Completeness

An incomplete first or last active interval must never be silently evaluated. The default policy is to exclude incomplete boundary dates and report them. An error policy must instead raise a clear boundary error. A truncation policy must report exactly which dates or active-interval portions were omitted.

Every included date must provide a complete active interval at the configured base resolution. The report must include requested and actual date bounds, included complete-day count, omitted boundary bounds, and any incomplete base interval.

### Base-Resolution Aggregation

The screening API must aggregate events into a complete base-resolution grid for complete calendar days, including explicit zero slots. This full daily profile is needed to detect inactive periods and estimate the proposed active window.

After the user supplies an active window, the micro-window API must extract only the approved slots from each complete day. Zero-count slots inside the active window remain explicit observations. Micro-windows must start at the active-window boundary on every date under the day reset policy.

All resulting counts must be chronological and contain no negative, missing, or non-finite values. Metadata must report the base resolution, event count inside the active window, event count outside it, and the number of active slots per day.

## Active-Window Screening and Data Suitability

The first public API must screen the full daily count profile before any Fano analysis. Its purpose is to determine whether non-zero activity is concentrated in a recurring contiguous part of the day.

The screening sequence is:

1. Build complete, base-resolution counts for each complete calendar day, including zero slots.
2. Group slots by time of day.
3. For every time-of-day slot, calculate the non-zero day proportion and mean event count.
4. Mark a slot as active only when its configured activity criteria pass.
5. Find contiguous runs of active slots. Configured short gaps may be retained inside a run, but the run must remain one contiguous interval.
6. Apply minimum complete-day, activity, and active-window-duration requirements.
7. If one qualifying run remains, return it as the proposed active window. If several qualify, apply an explicit deterministic rule and report all candidates in the audit.
8. If no stable active interval qualifies, or if the proposed interval remains dominated by zeros, raise a domain-specific error recommending investigation of hurdle or zero-inflated models.

The active-window configuration must expose, at minimum:

- the minimum proportion of complete days on which a slot must be non-zero;
- the minimum mean event count for an active slot;
- the maximum number of consecutive inactive slots allowed within an active run;
- the minimum complete-day count;
- the minimum active-window duration; and
- the tie-break rule for multiple candidate runs.

The active-window result must contain:

- proposed `active_window` as a half-open time-of-day interval;
- complete-day count and analyzed date bounds;
- slot-level non-zero proportions, mean counts, and activity decisions;
- all candidate contiguous runs and the selected-run audit;
- event count and proportion inside the proposed active window;
- event count and proportion outside the proposed active window;
- zero-slot proportion inside and outside the active window;
- first and last observed timestamps outside the active window;
- excluded-activity totals by time-of-day slot and by date; and
- exact screening configuration and reason for selection or rejection.

Outside activity is evidence for the user. The active-window API must not hide it, and a successful result must not silently discard it. The user decides whether to approve the proposed window despite that excluded activity. The micro-window API must require the approved window as an explicit argument.

Before Fano analysis, the micro-window API must rerun the standard suitability checks inside the approved active intervals. Use `min_event_rate = 5.0` and `max_zero_window_proportion = 0.1` as existing defaults. It must stop if either condition fails and direct the user toward hurdle or zero-inflated modeling. It must also report the two values for the full daily profile so the localized result can be compared with the unlocalized data.

## Minimum Window Coverage Requirement

Candidate widths must be evaluated independently before Fano analysis. For each complete day, let `m` be the number of base-resolution slots inside the approved active window. For candidate width `w`, the day produces:

\[
k_d = \left\lfloor \frac{m}{w} \right\rfloor
\]

complete micro-windows. The partition starts at that day's active-window boundary. A candidate across a macro-horizon of `D` complete days therefore has:

\[
k = \sum_{d=1}^{D} k_d
\]

A candidate is retained only when:

- `w` is a positive integer;
- `k` is at least the configurable `min_windows`, whose default remains 30; and
- the selected boundary policy handles any remainder within each day consistently.

The default is to reject a width if it does not divide the active-window duration evenly. If an explicit partial-window policy is used, the final partial window must have its actual boundaries and duration in the report and must not be included in Fano statistics.

The day reset policy is mandatory. A window may not continue from the end of one active interval into the next day's active interval. The implementation must report both accepted and rejected candidates. Non-positive widths are invalid input.

If no candidate meets coverage, the API must raise an informative error. It should report the active-window duration, number of complete days, and requested candidate widths.

## Active-Window Fano Factor Evaluation

Each retained candidate window must be processed through the following steps:

1. Aggregate the base-resolution counts into complete, non-overlapping windows.
2. Compute the mean count.
3. Compute the sample variance using \(k-1\) degrees of freedom.
4. Compute the Fano factor \(F = S^2 / \bar{N}\).
5. Compute chi-square confidence bounds around the Poisson reference value of 1.
6. Mark the candidate as accepted when its Fano factor lies inside the confidence bounds.

For a confidence level \(c\), define \(\alpha = 1 - c\). The lower and upper bounds are:

\[
F_{\text{lower}} =
\frac{\chi^2_{\alpha/2,\ k-1}}{k-1}
\]

\[
F_{\text{upper}} =
\frac{\chi^2_{1-\alpha/2,\ k-1}}{k-1}
\]

The default confidence level is 0.90 and must be configurable. The acceptance condition is:

\[
F_{\text{lower}} \leq F \leq F_{\text{upper}}
\]

A candidate with a zero mean cannot support a Fano-factor calculation and must produce an explicit diagnostic rather than a NaN or infinite result.

If no candidate window is accepted, the evaluation is still valid. It should report that no Poisson-compatible window was found rather than treating that outcome as an input error.

## Full-Available-Range Micro-Window Analysis

The package must support micro-window evaluation over all available complete dates by using `horizon_window = None`. This is a full-available-range analysis over repeated daily active intervals, not an analysis of inactive overnight time as one continuous series.

The pipeline must:

1. require the user-approved `active_window`;
2. partition the active interval separately on every complete date;
3. apply suitability and coverage checks across the resulting micro-window observations;
4. evaluate all retained candidate widths with the Fano criterion;
5. return all accepted candidates; and
6. optionally provide a deterministic ranking helper, such as lowest `abs(F - 1)`, then narrowest confidence band, then a configured width preference.

A Fano-accepted width supports the narrower interpretation that counts at that sampling scale are compatible with homogeneous-Poisson equidispersion inside the approved active periods. It does not prove a homogeneous point process across the entire dataset. If overdispersion prevents acceptance, diagnostics may recommend bounded macro-horizons to limit regime mixing.

The time-ordered intensity series must contain real daily active-window timestamps. It must show a break between dates and must never fill inactive overnight gaps with synthetic zeros. Plotting utilities may display the missing inactive periods as gaps rather than connecting across them.

## Structured Evaluation Output

Active-window screening must return the audit fields listed in the preceding screening requirement. It may return them with a proposed window, or attach them to the hurdle-model recommendation error.

Micro-window evaluation must return:

- `evaluation_mode` (`horizon_scoped` or `full_available_range`);
- the user-approved `active_window`;
- requested and actual date bounds;
- `horizon_window` in calendar days, or `None`;
- base resolution and active slots per day;
- day-boundary, completeness, and omission metadata;
- complete-day count and active base-interval count;
- event-rate and zero-slot proportion for the full day and for the active window;
- suitability status and diagnostics;
- candidate micro-window inputs;
- valid and rejected candidates;
- accepted micro-windows;
- day reset policy and partial-window policy; and
- whether at least one Poisson-compatible micro-window was found.

Each candidate result must include `window_size`, total complete windows, complete windows per day, mean count, sample variance, Fano factor, confidence bounds, confidence-band width, actual time labels, and acceptance status.

Serialized timestamps and date-time boundaries must use ISO-8601 formatting. Time-of-day labels must be paired with explicit half-open boundaries, such as `08:00-10:00` for `[08:00, 10:00)`.

## Two-Stage Horizon Hyperparameter Tuning

For two-stage analysis, the duration of `horizon_window`, denoted by \(H\), affects the bias-variance and statistical-power trade-off. A short horizon may better satisfy local stationarity but provide fewer observations. A long horizon may provide more statistical power but may combine different arrival regimes and increase bias.

### Inputs

The tuning component must accept:

- the user-approved daily `active_window`;
- a list of candidate horizon lengths measured in whole calendar days, such as 14, 21, 30, 45, 60, and 90 days;
- candidate micro-window widths;
- a positive `step_size` measured in whole calendar days;
- the suitability and Fano configuration; and
- a boundary policy.

### Sliding Evaluation

For each candidate horizon \(H\), the software must:

1. Select a valid `start_date`.
2. Extract the complete horizon beginning at that date.
3. Run the complete suitability and Fano-evaluation pipeline.
4. Increment `start_date` by `step_size`.
5. Repeat while another complete horizon fits within the dataset.

The selector remains stateless. The tuning utility coordinates repeated calls but does not add persistent state to the underlying selector.

### Summary Diagnostics

For each candidate horizon length, the tuning utility must calculate and return three diagnostics:

1. **Poisson Acceptance Rate**

   The proportion of suitability-valid stepped horizons for which at least one candidate micro-window is accepted:

   \[
   \frac{\text{valid horizons with at least one accepted micro-window}}
   {\text{all suitability-valid horizons}}
   \]

   Suitability-failed horizons are excluded from the denominator, because those horizons did not proceed to Fano evaluation. This conditioning must remain explicit to avoid presenting an acceptance rate over an unrepresentative or small valid sample as if it described every attempted horizon.

   The summary must therefore report the acceptance rate together with the counts from which it was derived:

   - number of attempted horizons;
   - number of suitability-valid horizons, which is the denominator;
   - number of suitability-failed horizons; and
   - number of suitability-valid horizons with at least one accepted micro-window, which is the numerator.

   When there are no suitability-valid horizons, the Poisson acceptance rate must be `null`, not 0, because no valid denominator exists. The output must also identify the zero-denominator condition in the tuning diagnostics. For example, an acceptance rate of 1.0 derived from 2 valid horizons out of 100 attempted horizons must remain distinguishable from 1.0 derived from all 100 horizons.

   A downstream selection rule may require a minimum number or proportion of suitability-valid horizons before treating a candidate horizon length as reliable. Any such threshold must be reported as a separate reliability criterion and must not be hidden by changing the acceptance-rate definition.

2. **Mean Confidence Band Width**

   The mean of `fano_upper - fano_lower` across valid candidate evaluations. The aggregation convention must be documented and consistent.

3. **Median Dispersion Deviation**

   The median of \(|F - 1|\) across valid candidate evaluations.

If a metric has no valid observations, its value must be `null` rather than NaN or a fabricated result. The reason that the metric is unavailable must be retained in the diagnostics.

### Comparison Output

The tuning result should provide one row per candidate horizon length with:

- `horizon_window`;
- `step_size`;
- number of attempted horizons;
- number of suitability-valid horizons;
- number of suitability-failed horizons;
- number of horizons with at least one accepted micro-window;
- Poisson acceptance rate;
- suitability-valid horizon proportion;
- mean confidence-band width; and
- median dispersion deviation.

The suitability-valid horizon proportion is:

\[
\frac{\text{suitability-valid horizons}}
{\text{attempted horizons}}
\]

It complements the conditional Poisson acceptance rate and makes sparse coverage visible to both readers and downstream automation. If no horizons were attempted, this proportion must be `null`.

The tuning output must not itself select an optimal \(H^*\). The comparison table is an intermediate result; recommendation is performed by a separate stateless function.

## Optimal Horizon Recommendation (Two-Stage Mode)

To preserve methodological transparency, the package must expose a separate `recommend_optimal_horizon` function. It accepts the comparison table from `tune_horizon_windows` and applies an explicit, configurable rule. The tuning function must never silently promote one horizon to recommended status.

### Selection Rule Configuration

```python
@dataclass(frozen=True)
class HorizonRecommendationConfig:
    min_valid_horizon_proportion: float = 0.80
    min_valid_horizons: int = 10
    min_poisson_acceptance_rate: float = 0.80
    acceptance_rate_tolerance: float = 0.02
    prefer_shorter_horizon: bool = True
```

`min_poisson_acceptance_rate` is an absolute reliability gate. A horizon that is merely better than other candidates but has weak repeatability must not be recommended.

Configuration validation must reject:

- `min_valid_horizon_proportion` outside \((0, 1]\);
- a non-positive `min_valid_horizons`;
- `min_poisson_acceptance_rate` outside \((0, 1]\); and
- a negative `acceptance_rate_tolerance`.

### Multi-Stage Selection Procedure

The recommendation function applies the following deterministic stages:

1. **Coverage and Sample-Size Gate**

   Retain candidates only when:

   - `poisson_acceptance_rate` is not `null`;
   - `suitability_valid_horizon_proportion >= min_valid_horizon_proportion`;
   - `suitability_valid_horizons >= min_valid_horizons`; and
   - `poisson_acceptance_rate >= min_poisson_acceptance_rate`.

   If no candidate passes, return `recommended_horizon = null` and diagnostics identifying every failed threshold. This prevents a high acceptance rate based on very few valid horizons from being recommended.

2. **Acceptance-Rate Filtering**

   Among reliability-qualified candidates, calculate the maximum acceptance rate \(R_{\max}\) and retain candidates satisfying:

   \[
   R(H) \geq R_{\max} - \text{acceptance\_rate\_tolerance}
   \]

3. **Dispersion and Precision Tie-Breaking**

   Rank retained candidates lexicographically by:

   1. lowest `median_dispersion_deviation`;
   2. narrowest `mean_confidence_band_width`; and
   3. shortest `horizon_window` when `prefer_shorter_horizon=True`, otherwise longest.

   Missing dispersion or precision metrics prevent a candidate from being ranked and must be recorded in the audit.

The final horizon preference is a responsiveness policy: shorter horizons are favored by default because they may adapt more quickly to non-stationary regime shifts.

### Structured Recommendation Output

The function must return:

- `recommended_horizon`: selected \(H^*\), or `null` if no candidate qualifies;
- `recommended_start_date` and `recommended_end_date` for one concrete block of length \(H^*\);
- `selected_block`: the complete evaluation result for that concrete block;
- `rule_config`: the exact parameters applied;
- `selected_metrics`: the complete selected duration-level summary row, or `null`; and
- `candidate_audit`: one audit record per candidate duration.

Among accepted blocks for the recommended duration, the concrete block must be selected deterministically by lowest absolute deviation of its ranked micro candidate from 1, narrowest confidence-band width, then earliest start date. This concrete block is the only block passed to second-stage micro recommendation.

Each audit record must identify the horizon, relevant observed metrics, and one of:

- `selected`;
- `runner_up`; or
- `rejected`.

Rejection records must identify the stage and gate, including observed and required values for reliability or acceptance-rate failures.

## Concrete Macro Block and Micro-Window Recommendation

The horizon-tuning stage first recommends a duration \(H^*\). Before micro-window selection, the recommendation output must also identify one concrete block of that duration. The block has explicit start and end dates and is selected from the evaluated stepped blocks using a deterministic rule. A recommended duration without a concrete block is insufficient because the second-stage pooled sample must be bounded.

For the selected \(H^*\) block, the package must preserve daily batches:

1. partition the block into its complete calendar dates;
2. extract the approved active interval on each date;
3. aggregate each candidate width independently inside every daily active interval;
4. discard only incomplete trailing daily portions according to the documented policy;
5. pool the complete micro-window counts from all dates in that one concrete \(H^*\) block; and
6. compute one Fano factor and one confidence interval for each candidate width over that pooled sample.

No observations outside the concrete selected block may enter the pooled test. Overlapping macro blocks used to recommend \(H^*\) are not additional samples in this second-stage test. A micro-window may not cross an inactive overnight gap, even though its daily counts are later pooled.

For each candidate width \(w\), the second-stage result must report:

- the concrete selected block start and end;
- number of complete days;
- complete pooled observations;
- daily observations and per-day remainder metadata;
- pooled mean, sample variance, Fano factor, and confidence bounds;
- optional per-day Fano diagnostics when enough samples exist; and
- accepted or rejected status.

A configurable `MicroWindowRecommendationConfig` defines width preference after Fano acceptance:

```python
@dataclass(frozen=True)
class MicroWindowRecommendationConfig:
    prefer_shorter_window: bool = True
```

The recommendation sequence is:

1. Require a concrete macro candidate block.
2. Retain candidate widths whose Fano factor is inside the configured confidence interval.
3. Select the narrowest accepted width when `prefer_shorter_window=True`; otherwise select the widest accepted width.
4. Return `recommended_window = null` when no candidate is accepted.

Closeness of the point estimate to 1 is diagnostic, not a substitute for interval acceptance or a reason to choose a wider operational window.

The final \(W^*\) is the recommended sampling width for every daily batch inside the concrete \(H^*\). It must not be selected by how frequently the same width appeared in other overlapping macro blocks.

## Rolling Pair Re-estimation Operation

After the active window is approved, the planned usage operation must re-estimate the `(H, W)` pair at every increment. The macro horizon is not fixed between increments. The caller supplies candidate macro lengths and candidate micro widths.

A configurable `roll_step` controls advancement and defaults to one calendar day. It must contain a positive whole number of calendar days. A separate `max_increments` may bound a run; if omitted, evaluation continues while at least the shortest candidate macro block fits.

For every increment, the operation must:

1. begin at the current calendar date;
2. for every candidate macro length that fits, construct one concrete block from that date;
3. for every candidate micro width, aggregate non-overlapping counts with a daily reset at the active-window start;
4. calculate one Fano factor and configured confidence interval per `(H, W)` pair;
5. retain a pair when the Fano point estimate is inside its confidence interval and suitability and coverage gates pass;
6. for each acceptable macro candidate, identify its narrowest accepted micro width;
7. choose the pair with the narrowest accepted `W`; use the configured shorter- or longer-horizon preference to break ties between equal `W` values;
8. create an in-memory daily representation for the selected pair;
9. return all candidate-pair audits, including a `no_reliable_pair` outcome when no pair qualifies;
10. advance the start by `roll_step`; and
11. repeat the entire `(H,W)` search for the new data.

This is local re-estimation, not carry-over. A previous increment's `W` has no authority in the next increment and may change. Likewise, the selected macro length may change after the roll. The new data must independently satisfy the confidence interval before a pair is reported as recommended.

The daily representation belongs to that increment and contains exactly the dates in its selected macro block. Overlapping increment outputs remain separate and must not be concatenated as independent statistical evidence.

The rolling result must report each increment's index and start, candidate-horizon audit, selected macro bounds and length, selected micro width, roll step, Fano metrics, daily rows, and complete recommendation diagnostics.

### Structured Micro-Window Output

The micro recommendation must return:

- `recommended_macro_window`, concrete `macro_start_date`, `macro_end_date`, and `recommended_window`;
- the applied rule configuration;
- the complete selected pooled micro metrics;
- the daily-batch and pooled observation counts;
- one audit record per candidate width with `selected`, `runner_up`, or `rejected`; and
- explicit pooled Fano rejection or tie-break failures.

### Performance Curves

Consumers may plot the horizon comparison table as performance curves:

- horizon length versus Poisson acceptance rate;
- horizon length versus suitability-valid horizon proportion;
- horizon length versus mean confidence-band width; and
- horizon length versus median dispersion deviation.

These plots are interpretive aids. They must not select or relabel an optimal horizon independently of `recommend_optimal_horizon`. A selection rule should consider the acceptance rate, confidence-band width, dispersion deviation, and adequacy of valid-horizon coverage together; a high acceptance rate based on very few valid horizons must not automatically win.

## Daily Window Table Requirement

A reporting function must export counts only within the user-approved daily active window and use the selected micro-window width.

The function must:

1. identify complete dates for which the entire active window is covered;
2. report and omit incomplete boundary dates according to the boundary policy;
3. reset the partition at the active-window start on every date;
4. aggregate event counts into complete, non-overlapping micro-windows;
5. use `date` as the first column;
6. label every count column with its time-of-day period, such as `08:00-10:00`, instead of `window_00`;
7. represent zero-count windows inside the active period explicitly as zero; and
8. never export inactive-period intervals as daily active-window columns.

Labels must be derived from the active-window start, selected micro-window width, and day reset policy. Each column label must have exact half-open boundaries in metadata. A partial final window, when allowed by an explicit policy, must use its real shorter label, such as `22:00-23:00`, and must be flagged as partial. The default is to reject widths that do not divide the active window evenly.

The returned metadata must identify:

- active-window boundaries;
- selected micro-window size and units;
- a structured list of micro-window boundaries and column labels;
- first and last complete dates;
- omitted boundary dates or portions;
- outside-window event counts and proportions;
- output columns, partial-window policy, and output path; and
- number of exported rows.

This export represents one row per operational day. The approved active interval is treated as the day for sampling purposes.

## TSEDA Export and Intensity Trajectory Requirement

A second export must produce a two-column TSEDA-style intensity series using the same approved active window and selected micro-window width as the daily table. The sampling period is the selected micro-window, and each daily operational period is the active window.

The CSV must contain:

- `window_midpoint`, the midpoint timestamp of the active-period micro-window; and
- `arrival_intensity`, the count divided by the actual window duration in the configured rate unit.

For a selected 2-hour micro-window, the metadata must report `sampling period = 2 hours` and `intensity unit = arrivals per hour`.

The export must:

1. reset at the active-window boundary for every complete date;
2. preserve ascending chronological order;
3. place no samples in inactive hours;
4. avoid synthesizing, shifting, or carrying windows across dates;
5. use the selected micro-window width in base-resolution units;
6. retain zero-count samples inside the active window;
7. report any partial or discarded trailing interval; and
8. expose actual start, end, and midpoint for every exported sample in the structured metadata or companion representation.

Returned metadata must include the output path, active-window bounds, sampling period, intensity unit, selected width, complete date bounds, omitted boundary dates, outside-window event summary, day reset policy, partial-window policy, timestamp-coordinate convention, and exported row count.

The daily table and TSEDA export must be functionally consistent for the same inputs. A value in a daily-table period column must correspond to the count represented by the matching TSEDA intensity sample.

Both exports must support `start_date` and `horizon_window` in whole calendar days. When a macro-horizon is supplied, the output must contain only that sequence of complete active days. The TSEDA long table is a contiguous chronological file: after the final micro-window of one active period, the next row is the first micro-window of the next date's active period. Inactive overnight time is not written, but this day-to-day rollover is assumed. Export metadata must report the macro bounds and `rollover_policy = next_row_starts_at_next_day_active_window`.

### Arrival Intensity Trajectory Visualization

A plotting function must accept the TSEDA midpoint series and plot active-window samples in chronological order. The plot must not visually connect a late sample on one date to an early sample on the next date. Inactive overnight periods must be represented as discontinuities or omitted ranges.

## Processing Logic

Active-window screening must execute first:

1. Validate, normalize, and sort the source timestamps.
2. Find complete calendar-day profiles at the configured base resolution.
3. Add explicit zero-count slots.
4. Calculate time-of-day activity and identify contiguous candidate runs.
5. Return one proposed active window with an audit, or raise the hurdle-model recommendation error.
6. Report events inside and outside the proposed interval.

After the user reviews and supplies an active window, each rolling increment must execute as follows:

1. Validate the approved active window and configuration at the current start date.
2. Evaluate every candidate macro horizon that fits the available data.
3. Within each candidate macro block, evaluate every candidate micro width with daily reset and pooled Fano diagnostics.
4. Reject `(H, W)` pairs that fail suitability, coverage, or the Fano confidence interval.
5. Select the narrowest accepted `W` and then apply the configured macro tie-break among candidates supporting that width.
6. Produce the increment's daily representation from that independently selected pair.
7. Advance the start by `roll_step` and recompute the complete `(H, W)` search; neither `H` nor `W` is carried forward as authority.

The global horizon-tuning APIs remain available for exploratory analysis across a dataset. They are not a prerequisite for rolling pair re-estimation. A rolling increment is statistically evaluated on its own current data and returns `no_reliable_pair` when no candidate pair passes.

## Configuration

Active-window screening configuration must be separate from Fano-selection configuration. It must include the configurable thresholds described in the screening section, including slot activity, complete-day count, allowed internal gap, minimum duration, and candidate tie-break behavior.

Micro-window analysis configuration must expose the existing Fano-selection defaults:

```python
@dataclass(frozen=True)
class WindowSelectionConfig:
    min_event_rate: float = 5.0
    max_zero_window_proportion: float = 0.1
    min_windows: int = 30
    confidence_level: float = 0.90
```

The active window, base resolution, macro-horizon length, step size, roll step, day reset policy, and partial-window policy must be explicit temporal inputs. Horizon lengths, tuning steps, and rolling steps are whole calendar days. The rolling configuration must expose:

```python
@dataclass(frozen=True)
class RollingWindowConfig:
    roll_step: timedelta | str = "1 day"
    max_increments: int | None = None
    prefer_shorter_horizon: bool = True
```

`roll_step="1 day"` is the default. `max_increments` is optional. `prefer_shorter_horizon` breaks ties only after the narrowest accepted micro-window has been identified. Rolling operation requires the micro recommendation policy to prefer the shorter width; passing a wider-width preference is invalid. Every increment receives the candidate macro list and recomputes both H and W. The day reset policy is required and must not be disabled so that a window can cross an inactive overnight gap.

Configuration validation must reject:

- proportions outside `[0, 1]`;
- a non-positive event-rate, complete-day, duration, or coverage threshold;
- an active-window duration that is zero, too short, or unaligned to the base resolution;
- a negative allowed inactivity gap;
- a non-positive micro-window width or `min_windows`;
- a confidence level outside the open interval from 0 to 1;
- a non-positive or fractional-day macro-horizon or step size; and
- unsupported, ambiguous, or circular active-window definitions.

## Error Handling

The package must use explicit domain-specific errors. At minimum, it must distinguish:

- timestamp parsing and validation errors;
- active-window screening and hurdle-model recommendation errors;
- invalid or ambiguous active-window errors;
- incomplete active-interval boundary errors;
- data suitability errors inside the approved active window;
- candidate-window coverage and divisibility errors;
- macro-horizon boundary errors;
- empty or zero-duration input errors; and
- invalid frequency or temporal-resolution errors.

A hurdle-model recommendation error must include the screening audit and the observed evidence that prevented active-window acceptance. Other errors must identify the affected input, date, or horizon and include observed and required values. Invalid input must not silently select another active window, change the user's window, or fall back to a different configuration.

## Expected Contribution

The project provides a practical method for distinguishing a recurring operational period from inactive time and for repeatedly selecting a statistically compatible sampling pair. It separates active-window discovery from the operational rolling search over candidate macro and micro windows.

This approach converts raw timestamps into an auditable proposal for the daily active period, a user-reviewed active window, Poisson-like sampling diagnostics, daily count tables, and TSEDA intensity trajectories.

## Expected Outcomes

- A first-stage API that returns an auditable active window or recommends hurdle or zero-inflated modeling.
- Explicit counts and proportions for activity outside the proposed active window.
- A rolling pair-selection API that requires the approved active window and candidate H/W grids.
- At each increment, a concrete macro and narrowest Fano-compatible micro pair selected from the current data.
- Re-estimation of both H and W after every configured roll step.
- Micro-windows that reset at the start of each daily active interval.
- Candidate macro horizons and roll steps measured in whole calendar days while retaining daily active-period boundaries.
- Daily exports with labels based on real micro-window periods.
- TSEDA exports sampled at the selected micro-window width inside the active interval.
- Explicit handling of incomplete boundary days, partial windows, and inactive gaps.
- Tests for active-window detection and rejection, outside-window reporting, daily reset behavior, suitability, Fano calculations, horizon tuning, exports, and plotting consistency.

## Significance

The method is relevant when demand is concentrated into predictable operating hours. It keeps inactive periods visible in the screening audit, prevents them from inflating zero statistics, and provides a reproducible path from daily activity detection to defensible micro-window sampling.
