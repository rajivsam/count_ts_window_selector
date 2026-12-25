from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import stats

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

__all__ = [
    "DataSuitabilityError",
    "ActiveWindowSelectionError",
    "CandidateWindowError",
    "NoPoissonCompatibleWindowError",
    "HorizonBoundaryError",
    "ActiveWindowConfig",
    "WindowSelectionConfig",
    "HorizonRecommendationConfig",
    "MicroWindowRecommendationConfig",
    "RollingWindowConfig",
    "VarianceReportConfig",
    "CountModelConfig",
    "select_active_window",
    "check_data_suitability",
    "filter_candidate_windows",
    "aggregate_counts_by_window",
    "compute_fano_factor",
    "compute_fano_confidence_interval",
    "compute_stratified_fano_factor",
    "report_window_variance",
    "fit_window_count_model",
    "select_time_window",
    "extract_horizon",
    "extract_active_horizon",
    "evaluate_horizon",
    "rank_accepted_windows",
    "build_arrival_intensity_series",
    "save_tseda_arrival_intensity_series",
    "plot_arrival_intensity",
    "plot_scale_dispersion",
    "sample_predictive_trajectories",
    "compute_energy_score",
    "compute_randomized_pit",
    "compute_cumulative_diagnostics",
    "evaluate_prequential_forecasts",
    "report_bias_variance_ledger",
    "export_fit_artifacts",
    "tune_horizon_windows",
    "recommend_optimal_horizon",
    "recommend_optimal_micro_window",
    "roll_macro_window",
    "build_daily_window_table",
    "teseda_export",
    "main",
]


class DataSuitabilityError(ValueError):
    """Raised when a series is not suitable for the non-hurdle workflow."""


class ActiveWindowSelectionError(DataSuitabilityError):
    """Raised when no defensible recurring active window can be selected."""

    def __init__(self, message: str, report: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = dict(report) if report is not None else {}


class CandidateWindowError(ValueError):
    """Raised when user-provided candidate windows do not meet coverage requirements."""


class NoPoissonCompatibleWindowError(ValueError):
    """Raised when no Poisson-compatible time window remains after filtering."""


class HorizonBoundaryError(ValueError):
    """Raised when a requested horizon is not fully covered by the dataset."""


@dataclass(frozen=True)
class ActiveWindowConfig:
    """Configuration for selecting a recurring contiguous time-of-day block."""

    min_nonzero_day_proportion: float = 0.8
    min_slot_event_rate: float = 1.0
    max_inactive_slots: int = 0
    min_complete_days: int = 2
    min_active_window: timedelta = timedelta(hours=1)
    max_zero_slot_proportion: float = 0.1
    tie_break: str = "longest_then_earliest"

    def __post_init__(self) -> None:
        if not 0.0 < self.min_nonzero_day_proportion <= 1.0:
            raise ValueError("min_nonzero_day_proportion must be in (0, 1].")
        if self.min_slot_event_rate < 0:
            raise ValueError("min_slot_event_rate must be non-negative.")
        if self.max_inactive_slots < 0:
            raise ValueError("max_inactive_slots must be non-negative.")
        if self.min_complete_days <= 0:
            raise ValueError("min_complete_days must be positive.")
        if self.min_active_window <= timedelta(0):
            raise ValueError("min_active_window must be positive.")
        if not 0.0 <= self.max_zero_slot_proportion <= 1.0:
            raise ValueError("max_zero_slot_proportion must be between 0 and 1.")
        if self.tie_break not in {"longest_then_earliest", "earliest"}:
            raise ValueError("tie_break must be 'longest_then_earliest' or 'earliest'.")


@dataclass(frozen=True)
class WindowSelectionConfig:
    """Configuration for suitability checks, feature filtering, and interval tests."""

    min_event_rate: float = 5.0
    max_zero_window_proportion: float = 0.1
    min_windows: int = 30
    confidence_level: float = 0.90
    max_fano_factor: float | None = None

    def __post_init__(self) -> None:
        if self.min_event_rate <= 0:
            raise ValueError("min_event_rate must be positive.")
        if not 0.0 <= self.max_zero_window_proportion <= 1.0:
            raise ValueError("max_zero_window_proportion must be between 0 and 1.")
        if self.min_windows <= 0:
            raise ValueError("min_windows must be positive.")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be between 0 and 1.")
        if self.max_fano_factor is not None and (
            not np.isfinite(self.max_fano_factor) or self.max_fano_factor <= 0
        ):
            raise ValueError("max_fano_factor must be a positive finite value or None.")


@dataclass(frozen=True)
class HorizonRecommendationConfig:
    """Reliability gates and tie-breakers for horizon recommendations."""

    min_valid_horizon_proportion: float = 0.80
    min_valid_horizons: int = 10
    min_poisson_acceptance_rate: float = 0.80
    acceptance_rate_tolerance: float = 0.02
    prefer_shorter_horizon: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.min_valid_horizon_proportion <= 1.0:
            raise ValueError("min_valid_horizon_proportion must be in (0, 1].")
        if self.min_valid_horizons <= 0:
            raise ValueError("min_valid_horizons must be positive.")
        if not 0.0 < self.min_poisson_acceptance_rate <= 1.0:
            raise ValueError("min_poisson_acceptance_rate must be in (0, 1].")
        if self.acceptance_rate_tolerance < 0:
            raise ValueError("acceptance_rate_tolerance must be non-negative.")


@dataclass(frozen=True)
class MicroWindowRecommendationConfig:
    """Policy for choosing among Fano-accepted micro-window candidates."""

    prefer_shorter_window: bool = True


@dataclass(frozen=True)
class RollingWindowConfig:
    """Control advancement and macro tie-breaking for rolling evaluations."""

    roll_step: timedelta | str = "1 day"
    max_increments: int | None = None
    prefer_shorter_horizon: bool = True

    def __post_init__(self) -> None:
        step = _coerce_duration(
            self.roll_step,
            parameter="roll_step",
            numeric_unit="days",
        )
        step_days = step.total_seconds() / 86400.0
        if not step_days.is_integer():
            raise ValueError("roll_step must contain a whole number of calendar days.")
        if self.max_increments is not None and self.max_increments <= 0:
            raise ValueError("max_increments must be positive when supplied.")


@dataclass(frozen=True)
class VarianceReportConfig:
    """Control finite-sample tail correction for variance reports."""

    truncation_quantile: float = 0.99
    min_tail_observations: int = 1
    confidence_level: float = 0.95
    population_tail_upper_bound: float | None = None
    population_tail_second_moment_upper_bound: float | None = None
    bootstrap_replicates: int = 100
    bootstrap_seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.truncation_quantile < 1.0:
            raise ValueError("truncation_quantile must be in (0, 1).")
        if self.min_tail_observations <= 0:
            raise ValueError("min_tail_observations must be positive.")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be in (0, 1).")
        if self.population_tail_upper_bound is not None and not (
            0.0 <= self.population_tail_upper_bound <= 1.0
        ):
            raise ValueError("population_tail_upper_bound must be between 0 and 1.")
        if (
            self.population_tail_second_moment_upper_bound is not None
            and self.population_tail_second_moment_upper_bound < 0
        ):
            raise ValueError("population_tail_second_moment_upper_bound must be non-negative.")
        if self.bootstrap_replicates < 0:
            raise ValueError("bootstrap_replicates must be non-negative.")


@dataclass(frozen=True)
class CountModelConfig:
    """Control increment-local additive GP, Markov, and dispersion routing."""

    max_markov_order: int = 2
    validation_days: int = 2
    minimum_training_days: int = 3
    gp_noise: float = 0.05
    gp_random_state: int = 0
    variance_config: VarianceReportConfig = VarianceReportConfig()

    def __post_init__(self) -> None:
        if self.max_markov_order < 0:
            raise ValueError("max_markov_order must be non-negative.")
        if self.validation_days <= 0:
            raise ValueError("validation_days must be positive.")
        if self.minimum_training_days <= 0:
            raise ValueError("minimum_training_days must be positive.")
        if self.gp_noise <= 0:
            raise ValueError("gp_noise must be positive.")


def _coerce_count_series(series: Sequence[float] | Iterable[float] | np.ndarray) -> np.ndarray:
    counts = np.asarray(list(series), dtype=float)
    if counts.ndim == 0:
        counts = counts.reshape(1)
    if counts.size == 0:
        raise ValueError("The count time series is empty.")
    if np.any(~np.isfinite(counts)):
        raise ValueError("The count time series contains NaN or infinite values.")
    if np.any(counts < 0):
        raise ValueError("The count time series contains negative counts; only non-negative counts are supported.")
    return counts


def check_data_suitability(
    series: Sequence[float] | Iterable[float] | np.ndarray,
    *,
    min_event_rate: float = 5.0,
    max_zero_window_proportion: float = 0.1,
) -> dict[str, float]:
    """Validate that the series is dense enough for a non-hurdle Poisson workflow.

    The method uses the raw observation interval as the zero-window scale before any
    window aggregation is evaluated. This is the required first suitability screen.
    """

    counts = _coerce_count_series(series)
    observed_event_rate = float(np.mean(counts))
    zero_window_proportion = float(np.mean(counts == 0))

    if observed_event_rate < min_event_rate:
        raise DataSuitabilityError(
            "Observed event rate "
            f"({observed_event_rate:.3f}) is below min_event_rate ({min_event_rate}). "
            "The data are too sparse for the current non-hurdle Poisson-based workflow. "
            "Consider sparse, zero-heavy, or hurdle-type count models; hurdle support is forthcoming in this software."
        )

    if zero_window_proportion > max_zero_window_proportion:
        raise DataSuitabilityError(
            "Proportion of zero-count windows "
            f"({zero_window_proportion:.3f}) exceeds max_zero_window_proportion ({max_zero_window_proportion:.3f}). "
            "The data contain an excessive number of zeros for the current non-hurdle Poisson-based workflow. "
            "Consider sparse, zero-heavy, or hurdle-type count models; hurdle support is forthcoming in this software."
        )

    return {
        "observed_event_rate": observed_event_rate,
        "zero_window_proportion": zero_window_proportion,
    }


def filter_candidate_windows(
    series: Sequence[float] | Iterable[float] | np.ndarray,
    candidate_windows: Sequence[int] | Iterable[int],
    *,
    min_windows: int = 30,
) -> list[int]:
    """Keep only candidate window sizes that yield at least min_windows non-overlapping bins."""

    counts = _coerce_count_series(series)
    cleaned = []
    for candidate in candidate_windows:
        try:
            window_size = int(candidate)
        except (TypeError, ValueError) as exc:
            raise CandidateWindowError(
                f"Candidate micro-window {candidate!r} is not an integer."
            ) from exc
        if isinstance(candidate, bool) or float(candidate) != window_size:
            raise CandidateWindowError(
                f"Candidate micro-window {candidate!r} is not an integer."
            )
        if window_size <= 0:
            raise CandidateWindowError(
                f"Candidate micro-window {candidate!r} must be a positive integer."
            )
        if len(counts) // window_size >= min_windows:
            cleaned.append(window_size)

    if not cleaned:
        raise CandidateWindowError(
            f"Requested windows are too long for the available data length ({len(counts)} observations). "
            f"The package requires at least {min_windows} non-overlapping windows for each candidate."
        )

    return sorted(set(cleaned))


def aggregate_counts_by_window(
    series: Sequence[float] | Iterable[float] | np.ndarray,
    window_size: int,
) -> np.ndarray:
    """Aggregate a count series into non-overlapping windows of the requested size."""

    counts = _coerce_count_series(series)
    if window_size <= 0:
        raise ValueError("window_size must be a positive integer.")
    if len(counts) < window_size:
        raise CandidateWindowError(
            f"Window size {window_size} exceeds the data length ({len(counts)} observations)."
        )

    n_windows = len(counts) // window_size
    if n_windows < 1:
        raise CandidateWindowError(
            f"Window size {window_size} leaves no full non-overlapping windows for the input series."
        )

    truncated = counts[: n_windows * window_size]
    grouped = truncated.reshape(n_windows, window_size)
    return grouped.sum(axis=1)


def compute_fano_factor(windowed_counts: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Return the sample Fano factor and the associated mean and variance."""

    counts = np.asarray(windowed_counts, dtype=float).reshape(-1)
    if counts.size == 0:
        raise ValueError("The aggregated count window is empty.")
    if counts.size < 2:
        raise ValueError("At least two aggregated window counts are required for a Fano-factor calculation.")
    if np.any(counts < 0):
        raise ValueError("Aggregated window counts must be non-negative.")

    mean_count = float(np.mean(counts))
    if mean_count <= 0:
        raise ValueError("The mean aggregated count must be positive for a Fano-factor analysis.")

    variance = float(np.var(counts, ddof=1))
    fano_factor = variance / mean_count
    return {
        "mean_count": mean_count,
        "variance": variance,
        "fano_factor": fano_factor,
    }


def compute_fano_confidence_interval(
    windowed_counts: Sequence[float] | np.ndarray,
    *,
    confidence_level: float = 0.90,
) -> dict[str, float]:
    """Compute chi-square-based Fano bounds for a Poisson reference around 1."""

    counts = np.asarray(windowed_counts, dtype=float).reshape(-1)
    if counts.size < 2:
        raise ValueError("At least two aggregated window counts are required for a confidence interval.")

    alpha = 1.0 - confidence_level
    degrees_of_freedom = counts.size - 1
    if degrees_of_freedom <= 0:
        raise ValueError("The number of aggregated windows must exceed 1 to compute a confidence interval.")

    lower_quantile = stats.chi2.ppf(alpha / 2.0, degrees_of_freedom)
    upper_quantile = stats.chi2.ppf(1.0 - alpha / 2.0, degrees_of_freedom)
    lower_bound = float(lower_quantile / degrees_of_freedom)
    upper_bound = float(upper_quantile / degrees_of_freedom)
    return {
        "fano_lower": lower_bound,
        "fano_upper": upper_bound,
    }


def compute_stratified_fano_factor(
    daily_slot_counts: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
    *,
    confidence_level: float = 0.90,
) -> dict[str, Any]:
    """Compute the slot-stratified Fano statistic used to isolate between-day drift."""

    matrix = np.asarray(daily_slot_counts, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("daily_slot_counts must be a two-dimensional day-by-slot array.")
    if matrix.shape[0] < 2:
        raise ValueError("At least two complete days are required.")
    if matrix.shape[1] < 1:
        raise ValueError("At least one micro-window slot is required.")
    if np.any(~np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("Daily slot counts must be finite and non-negative.")

    slot_means = np.mean(matrix, axis=0)
    if np.any(slot_means <= 0):
        raise ValueError("Every micro-window slot must have a positive slot mean.")

    degrees_of_freedom = matrix.shape[1] * (matrix.shape[0] - 1)
    numerator = np.sum(
        np.sum(np.square(matrix - slot_means), axis=0) / slot_means
    )
    fano_conditional = float(numerator / degrees_of_freedom)
    alpha = 1.0 - confidence_level
    lower = float(stats.chi2.ppf(alpha / 2.0, degrees_of_freedom) / degrees_of_freedom)
    upper = float(stats.chi2.ppf(1.0 - alpha / 2.0, degrees_of_freedom) / degrees_of_freedom)
    direction = (
        "equidispersed"
        if lower <= fano_conditional <= upper
        else "overdispersed"
        if fano_conditional > upper
        else "underdispersed"
    )
    return {
        "stratified_fano_factor": fano_conditional,
        "fano_conditional": fano_conditional,
        "fano_lower": lower,
        "fano_upper": upper,
        "degrees_of_freedom": int(degrees_of_freedom),
        "dispersion_direction": direction,
        "slot_means": slot_means.tolist(),
    }


def _retain_fano_screen_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_fano_factor: float | None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Apply the per-horizon equidispersion-first stratified-Fano screen."""

    audited = [dict(candidate) for candidate in candidates]
    eligible: list[dict[str, Any]] = []
    for candidate in audited:
        fano_value = float(candidate["stratified_fano_factor"])
        candidate["screen_eligible"] = (
            max_fano_factor is None or fano_value <= max_fano_factor
        )
        candidate["screen_retained"] = False
        candidate["w_selection_method"] = None
        if candidate["screen_eligible"]:
            eligible.append(candidate)

    equidispersed = [
        candidate
        for candidate in eligible
        if candidate["dispersion_direction"] == "equidispersed"
    ]
    if equidispersed:
        retained = equidispersed
        selection_method = "equidispersion"
    elif eligible:
        underdispersed = [
            candidate
            for candidate in eligible
            if candidate["dispersion_direction"] == "underdispersed"
            and float(candidate["stratified_fano_factor"]) > 0
        ]
        if underdispersed:
            fallback = min(
                underdispersed,
                key=lambda candidate: (
                    abs(float(candidate["stratified_fano_factor"]) - 1.0),
                    int(candidate["window_size"]),
                ),
            )
        else:
            fallback = min(
                eligible,
                key=lambda candidate: (
                    float(candidate["stratified_fano_factor"]),
                    int(candidate["window_size"]),
                ),
            )
        retained = [fallback]
        selection_method = "minimum F(H,W)"
    else:
        retained = []
        selection_method = None

    retained_ids = {id(candidate) for candidate in retained}
    for candidate in audited:
        if id(candidate) in retained_ids:
            candidate["screen_retained"] = True
            candidate["w_selection_method"] = selection_method
    return retained, selection_method


def report_window_variance(
    windowed_counts: Sequence[float] | Iterable[float] | np.ndarray | None = None,
    *,
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]] | None = None,
    active_window: Sequence[time | str] | Mapping[str, time | str] | None = None,
    start_date: datetime | date | str | None = None,
    horizon_window: timedelta | int | float | str | None = None,
    window_size: int | None = None,
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    selection_config: WindowSelectionConfig | None = None,
    fitted_means: Sequence[float] | Iterable[float] | np.ndarray | None = None,
    alpha: float | None = None,
    model_family: str | None = None,
    config: VarianceReportConfig | None = None,
    observation_ids: Sequence[str] | Iterable[str] | None = None,
    window_identity: Mapping[str, Any] | None = None,
    fitted_latent_variances: Sequence[float] | Iterable[float] | np.ndarray | None = None,
    held_out_observations: Sequence[Mapping[str, Any]] | Iterable[Mapping[str, Any]] | None = None,
    pearson_dispersion: float | None = None,
) -> dict[str, Any]:
    """Report raw and tail-corrected finite-sample variance for one micro-window sample."""

    if config is None:
        config = VarianceReportConfig()
    extracted_identity: dict[str, Any] = dict(window_identity or {})
    if windowed_counts is None:
        if data is None or active_window is None or start_date is None or window_size is None:
            raise ValueError(
                "Provide windowed_counts or data, active_window, start_date, and window_size."
            )
        evaluation = evaluate_horizon(
            data,
            [window_size],
            active_window=active_window,
            start_date=start_date,
            horizon_window=horizon_window,
            datetime_column=datetime_column,
            count_column=count_column,
            base_resolution=base_resolution,
            config=selection_config,
        )
        windows_per_day = int(evaluation["active_slots_per_day"]) // int(window_size)
        counts = np.concatenate(
            [
                np.asarray(day_counts, dtype=float)[: windows_per_day * int(window_size)]
                .reshape(windows_per_day, int(window_size))
                .sum(axis=1)
                for day_counts in evaluation["daily_counts"]
            ]
        )
        extracted_identity.update(
            {
                "macro_window": evaluation["horizon_window"],
                "macro_start_date": evaluation["start_date"],
                "macro_end_date": evaluation["end_date"],
                "micro_window": int(window_size),
                "active_window": evaluation["active_window"],
                "complete_day_count": evaluation["complete_day_count"],
                "windows_per_day": windows_per_day,
            }
        )
    else:
        counts = np.asarray(list(windowed_counts), dtype=float).reshape(-1)
    fano = compute_fano_factor(counts)
    interval = compute_fano_confidence_interval(
        counts,
        confidence_level=config.confidence_level,
    )
    raw_sample = {
        **fano,
        "sample_size": int(counts.size),
        "sample_standard_deviation": float(np.sqrt(fano["variance"])),
        "fano_lower": interval["fano_lower"],
        "fano_upper": interval["fano_upper"],
        "dispersion_direction": (
            "equidispersed"
            if interval["fano_lower"] <= fano["fano_factor"] <= interval["fano_upper"]
            else "overdispersed" if fano["fano_factor"] > interval["fano_upper"] else "underdispersed"
        ),
        "zero_observation_proportion": float(np.mean(counts == 0)),
    }
    report: dict[str, Any] = {
        "window_identity": {
            **extracted_identity,
            "sample_size": int(counts.size),
            "observation_ids": list(observation_ids) if observation_ids is not None else None,
        },
        "raw_sample": raw_sample,
        "model_adjusted_status": "not_fitted",
        "finite_sample_decomposition": None,
        "uncertainty": {"bootstrap_status": "not_computed"},
    }
    if fitted_means is None:
        within_day_variance = float(raw_sample["mean_count"])
        between_days_variance = float(raw_sample["variance"] - raw_sample["mean_count"])
        between_days_variance = max(0.0, between_days_variance)
        two_component_variance = {
            "within_day_variance": within_day_variance,
            "between_days_variance": between_days_variance,
            "total_variance": within_day_variance + between_days_variance,
            "interpretation": "within-day combines count variability and latent fit uncertainty; between-days captures variation in the fitted daily trajectory",
        }
        report["two_component_variance"] = two_component_variance
        report["finite_sample_decomposition"] = {
            "within_day_variance": within_day_variance,
            "between_days_variance": between_days_variance,
            "total_variance": two_component_variance["total_variance"],
            "variance_model": "within_day_and_between_days",
            "interpretation": two_component_variance["interpretation"],
        }
        report["four_component_variance"] = {
            "poisson_sampling": float(raw_sample["mean_count"]),
            "dispersion_component": 0.0,
            "gp_epistemic_variance": 0.0,
            "trajectory_variance": between_days_variance,
            "total": two_component_variance["total_variance"],
            "deprecated": True,
        }
        return report

    means = np.asarray(list(fitted_means), dtype=float).reshape(-1)
    if means.size != counts.size:
        raise ValueError("fitted_means must contain one value per windowed count.")
    if np.any(~np.isfinite(means)) or np.any(means <= 0):
        raise ValueError("fitted_means must be finite and strictly positive.")
    residual = counts - means
    alpha_moment = float(
        np.sum(np.square(residual) - means) / np.sum(np.square(means))
    )
    selected_alpha = alpha_moment if alpha is None else float(alpha)
    if (
        model_family == "generalized_poisson"
        or (
            pearson_dispersion is not None
            and pearson_dispersion < 1.0
        )
    ):
        phi_gp1 = float(pearson_dispersion if pearson_dispersion is not None else max(alpha_moment, np.finfo(float).eps))
        gp1_lambda = float(np.clip(1.0 - np.sqrt(max(phi_gp1, 0.0)), 0.0, 1.0))
        gp_epistemic_variance = 0.0
        if fitted_latent_variances is not None:
            latent_variance = np.asarray(list(fitted_latent_variances), dtype=float).reshape(-1)
            if latent_variance.size == means.size:
                gp_epistemic_variance = float(
                    np.mean(means * means * np.expm1(np.maximum(latent_variance, 0.0)))
                )
        trajectory_variance = float(np.var(means, ddof=1)) if means.size > 1 else 0.0
        poisson_sampling = float(np.mean(means))
        dispersion_component = float((phi_gp1 - 1.0) * poisson_sampling)
        within_day_variance = poisson_sampling + dispersion_component + gp_epistemic_variance
        between_days_variance = trajectory_variance
        total = within_day_variance + between_days_variance
        report["model_adjusted_status"] = "estimated"
        report["model_family"] = "generalized_poisson"
        report["gp1_fit"] = {
            "lambda": gp1_lambda,
            "pearson_dispersion": phi_gp1,
            "conditional_variance_factor": phi_gp1,
            "converged": True,
            "identifiability_passed": True,
        }
        two_component_variance = {
            "within_day_variance": within_day_variance,
            "between_days_variance": between_days_variance,
            "total_variance": total,
            "interpretation": "within-day combines count variability and latent fit uncertainty; between-days captures variation in the fitted daily trajectory",
        }
        report["two_component_variance"] = two_component_variance
        report["four_component_variance"] = {
            "poisson_sampling": poisson_sampling,
            "dispersion_component": dispersion_component,
            "gp_epistemic_variance": gp_epistemic_variance,
            "trajectory_variance": trajectory_variance,
            "total": total,
            "deprecated": True,
        }
        report["finite_sample_decomposition"] = {
            "within_day_variance": within_day_variance,
            "between_days_variance": between_days_variance,
            "total_variance": total,
            "variance_model": "within_day_and_between_days",
            "interpretation": two_component_variance["interpretation"],
            "dispersion_component": dispersion_component,
            "poisson_sampling": poisson_sampling,
            "gp_epistemic_variance": gp_epistemic_variance,
            "trajectory_variance": trajectory_variance,
        }
        report["uncertainty"] = {
            "bootstrap_status": "not_computed",
            "bootstrap_replicates_requested": config.bootstrap_replicates,
        }
        return report
    if not np.isfinite(selected_alpha) or selected_alpha <= 0:
        report["model_adjusted_status"] = "underdispersed_or_nonpositive_alpha"
        report["nb_fit"] = {
            "alpha_moment": alpha_moment,
            "alpha": selected_alpha,
            "converged": False,
            "identifiability_passed": False,
            "model_family": model_family,
        }
        return report

    threshold = float(np.quantile(means, config.truncation_quantile))
    bulk = means <= threshold
    tail = ~bulk
    tail_count = int(np.sum(tail))
    mean_fitted = float(np.mean(means))
    intensity_variance = float(np.var(means, ddof=1)) if means.size > 1 else 0.0
    conditional_variances = means + selected_alpha * np.square(means)
    bulk_variance = float(np.mean(conditional_variances[bulk])) * float(np.mean(bulk))
    tail_variance = float(np.mean(conditional_variances[tail])) * float(np.mean(tail)) if tail_count else 0.0
    qp_bulk_dispersion = 1.0 + selected_alpha * threshold
    exact_tail_correction = (
        selected_alpha * float(np.sum(np.square(means[tail]) - threshold * means[tail]))
        / float(means.size)
    )
    conservative_tail_correction = (
        selected_alpha * float(np.sum(np.square(means[tail]))) / float(means.size)
    )
    nb_total = float(np.mean(conditional_variances)) + intensity_variance
    tight_bound = qp_bulk_dispersion * mean_fitted + intensity_variance + exact_tail_correction
    conservative_bound = (
        qp_bulk_dispersion * mean_fitted
        + intensity_variance
        + conservative_tail_correction
    )
    maximum_bound = (
        (1.0 + selected_alpha * float(np.max(means))) * mean_fitted
        + intensity_variance
    )
    plug_in_bound = (
        qp_bulk_dispersion * float(np.mean(counts))
        + intensity_variance
        + exact_tail_correction
    )
    tail_probability = config.population_tail_upper_bound
    tail_second_moment = config.population_tail_second_moment_upper_bound
    gp_epistemic_variance = 0.0
    if fitted_latent_variances is not None:
        latent_variance = np.asarray(list(fitted_latent_variances), dtype=float).reshape(-1)
        if latent_variance.size == means.size:
            gp_epistemic_variance = float(
                np.mean(means * means * np.expm1(np.maximum(latent_variance, 0.0)))
            )
    trajectory_variance = float(np.var(means, ddof=1)) if means.size > 1 else 0.0
    poisson_sampling = mean_fitted
    dispersion_component = float(selected_alpha * np.mean(np.square(means)))

    population_bound = None
    population_bound_status = "unidentified"
    if tail_probability is not None and tail_second_moment is not None:
        population_bound = (
            qp_bulk_dispersion * mean_fitted
            + intensity_variance
            + selected_alpha * tail_probability * tail_second_moment
        )
        population_bound_status = "conservative_assumption_supplied"

    within_day_variance = poisson_sampling + dispersion_component + gp_epistemic_variance
    between_days_variance = trajectory_variance
    decomposition = {
        "within_day_variance": within_day_variance,
        "between_days_variance": between_days_variance,
        "total_variance": within_day_variance + between_days_variance,
        "variance_model": "within_day_and_between_days",
        "interpretation": "within-day combines count variability and latent fit uncertainty; between-days captures variation in the fitted daily trajectory",
        "poisson_sampling": poisson_sampling,
        "dispersion_component": dispersion_component,
        "gp_epistemic_variance": gp_epistemic_variance,
        "trajectory_variance": trajectory_variance,
        "truncation_policy": "empirical_quantile",
        "tail_policy": "exact_empirical",
        "selected_threshold_M": threshold,
        "selected_quantile": config.truncation_quantile,
        "no_observed_tail": tail_count == 0,
        "bulk_observation_count": int(np.sum(bulk)),
        "tail_observation_count": tail_count,
        "bulk_observation_proportion": float(np.mean(bulk)),
        "tail_observation_proportion": float(np.mean(tail)),
        "nominal_tail_fraction": 1.0 - config.truncation_quantile,
        "estimated_population_tail_probability": tail_probability,
        "bulk_intensity_mean": float(np.mean(means[bulk])) if np.any(bulk) else None,
        "tail_intensity_mean": float(np.mean(means[tail])) if tail_count else None,
        "bulk_intensity_mass": float(np.sum(means[bulk])) / float(np.sum(means)),
        "tail_intensity_mass": float(np.sum(means[tail])) / float(np.sum(means)),
        "bulk_conditional_variance": bulk_variance,
        "tail_conditional_variance": tail_variance,
        "qp_bulk_dispersion_factor": qp_bulk_dispersion,
        "exact_tail_correction": exact_tail_correction,
        "conservative_tail_correction": conservative_tail_correction,
        "fitted_intensity_variance": intensity_variance,
        "direct_sample_variance": raw_sample["variance"],
        "nb_conditional_variance_estimate": float(np.mean(conditional_variances)),
        "nb_total_variance_estimate": nb_total,
        "tight_tail_corrected_bound": tight_bound,
        "conservative_tail_corrected_bound": conservative_bound,
        "sample_conditional_maximum_bound": maximum_bound,
        "qp_observed_mean_plugin_bound": plug_in_bound,
        "population_bound": population_bound,
        "population_bound_status": population_bound_status,
    }
    report["model_adjusted_status"] = "estimated"
    report["model_family"] = model_family
    report["nb_fit"] = {
        "alpha_moment": alpha_moment,
        "alpha": selected_alpha,
        "size_r": 1.0 / selected_alpha,
        "fitted_p_summary": {
            "minimum": float(np.min((1.0 / selected_alpha) / (1.0 / selected_alpha + means))),
            "maximum": float(np.max((1.0 / selected_alpha) / (1.0 / selected_alpha + means))),
        },
        "quasi_poisson_phi": float(np.mean(means + selected_alpha * np.square(means)) / mean_fitted),
        "converged": True,
        "identifiability_passed": True,
    }
    report["finite_sample_decomposition"] = decomposition
    report["two_component_variance"] = {
        "within_day_variance": decomposition["within_day_variance"],
        "between_days_variance": decomposition["between_days_variance"],
        "total_variance": decomposition["total_variance"],
        "interpretation": decomposition["interpretation"],
    }
    uncertainty: dict[str, Any] = {
        "bootstrap_method": "complete_observation_day",
        "bootstrap_replicates_requested": config.bootstrap_replicates,
        "bootstrap_status": "not_computed",
        "tail_support_passed": tail_count == 0 or tail_count >= config.min_tail_observations,
        "population_tail_upper_bound": tail_probability,
        "population_tail_second_moment_upper_bound": tail_second_moment,
    }
    held_out_rows = (
        [dict(row) for row in held_out_observations]
        if held_out_observations is not None
        else []
    )
    if held_out_rows:
        bootstrap_counts = np.asarray([float(row["Y"]) for row in held_out_rows], dtype=float)
        bootstrap_means = np.asarray([float(row["mu_hat"]) for row in held_out_rows], dtype=float)
        identifier_values = [
            str(row.get("day_id", row.get("observation_id", index)))
            for index, row in enumerate(held_out_rows)
        ]
        counts_for_bootstrap = bootstrap_counts
        means_for_bootstrap = bootstrap_means
    else:
        identifier_values = list(observation_ids) if observation_ids is not None else []
        counts_for_bootstrap = counts
        means_for_bootstrap = means
    day_groups: dict[str, list[int]] = {}
    for index, identifier in enumerate(identifier_values):
        day_groups.setdefault(str(identifier).split(":", 1)[0], []).append(index)
    if config.bootstrap_replicates and len(day_groups) >= 2:
        rng = np.random.default_rng(config.bootstrap_seed)
        day_names = list(day_groups)
        bootstrap_raw_alpha: list[float] = []
        bootstrap_alpha: list[float] = []
        bootstrap_thresholds: list[float] = []
        bootstrap_tight: list[float] = []
        bootstrap_conservative: list[float] = []
        for _ in range(config.bootstrap_replicates):
            sampled_days = rng.choice(day_names, size=len(day_names), replace=True)
            indices = [index for day_name in sampled_days for index in day_groups[day_name]]
            bootstrap_counts = counts_for_bootstrap[np.asarray(indices, dtype=int)]
            bootstrap_means = means_for_bootstrap[np.asarray(indices, dtype=int)]
            bootstrap_denominator = float(np.sum(np.square(bootstrap_means)))
            bootstrap_alpha_raw = (
                float(
                    np.sum(
                        np.square(bootstrap_counts - bootstrap_means) - bootstrap_means
                    )
                ) / bootstrap_denominator
                if bootstrap_denominator > 0.0
                else 0.0
            )
            if not np.isfinite(bootstrap_alpha_raw):
                bootstrap_alpha_raw = 0.0
            bootstrap_alpha_raw = float(bootstrap_alpha_raw)
            bootstrap_alpha_value = max(0.0, bootstrap_alpha_raw)
            bootstrap_raw_alpha.append(bootstrap_alpha_raw)
            bootstrap_alpha.append(bootstrap_alpha_value)
            bootstrap_threshold = float(
                np.quantile(bootstrap_means, config.truncation_quantile)
            )
            bootstrap_bulk = bootstrap_means <= bootstrap_threshold
            bootstrap_tail = ~bootstrap_bulk
            bootstrap_intensity_variance = (
                float(np.var(bootstrap_means, ddof=1))
                if bootstrap_means.size > 1
                else 0.0
            )
            bootstrap_exact = (
                bootstrap_alpha_value
                * float(
                    np.sum(
                        np.square(bootstrap_means[bootstrap_tail])
                        - bootstrap_threshold * bootstrap_means[bootstrap_tail]
                    )
                )
                / float(bootstrap_means.size)
            )
            bootstrap_conservative_tail = (
                bootstrap_alpha_value
                * float(np.sum(np.square(bootstrap_means[bootstrap_tail])))
                / float(bootstrap_means.size)
            )
            base_bound = (
                (1.0 + bootstrap_alpha_value * bootstrap_threshold)
                * float(np.mean(bootstrap_means))
                + bootstrap_intensity_variance
            )
            bootstrap_thresholds.append(bootstrap_threshold)
            bootstrap_tight.append(base_bound + bootstrap_exact)
            bootstrap_conservative.append(base_bound + bootstrap_conservative_tail)
        positive_alpha_fraction = float(
            np.mean(np.asarray(bootstrap_raw_alpha, dtype=float) > 0.0)
        ) if bootstrap_raw_alpha else 0.0
        uncertainty["positive_alpha_fraction"] = positive_alpha_fraction
        uncertainty["bootstrap_held_out_tuple_source"] = bool(held_out_rows)
        uncertainty["bootstrap_status"] = (
            "computed_downgraded_to_poisson"
            if positive_alpha_fraction < 0.05
            else "computed"
        )
        uncertainty["bootstrap_replicates_completed"] = len(bootstrap_tight)
        if uncertainty["bootstrap_status"] == "computed_downgraded_to_poisson":
            report["model_adjusted_status"] = "estimated"
            report["model_family"] = "poisson"
            report["nb_fit"] = {
                "alpha_moment": alpha_moment,
                "alpha": 0.0,
                "size_r": None,
                "fitted_p_summary": None,
                "quasi_poisson_phi": 1.0,
                "converged": True,
                "identifiability_passed": True,
                "downgraded_by_bootstrap": True,
            }
            clamped_poisson_sampling = float(np.mean(means))
            clamped_trajectory_variance = (
                float(np.var(means, ddof=1)) if means.size > 1 else 0.0
            )
            clamped_total = (
                clamped_poisson_sampling
                + gp_epistemic_variance
                + clamped_trajectory_variance
            )
            clamped_within_day_variance = clamped_poisson_sampling + gp_epistemic_variance
            clamped_two_component_variance = {
                "within_day_variance": clamped_within_day_variance,
                "between_days_variance": clamped_trajectory_variance,
                "total_variance": clamped_within_day_variance + clamped_trajectory_variance,
                "interpretation": "within-day combines count variability and latent fit uncertainty; between-days captures variation in the fitted daily trajectory",
            }
            report["two_component_variance"] = clamped_two_component_variance
            report["four_component_variance"] = {
                "poisson_sampling": clamped_poisson_sampling,
                "dispersion_component": 0.0,
                "gp_epistemic_variance": gp_epistemic_variance,
                "trajectory_variance": clamped_trajectory_variance,
                "total": clamped_total,
                "deprecated": True,
            }
            report["finite_sample_decomposition"].update(
                {
                    "within_day_variance": clamped_within_day_variance,
                    "between_days_variance": clamped_trajectory_variance,
                    "total_variance": clamped_two_component_variance["total_variance"],
                    "variance_model": "within_day_and_between_days",
                    "interpretation": clamped_two_component_variance["interpretation"],
                    "dispersion_component": 0.0,
                    "poisson_sampling": clamped_poisson_sampling,
                    "gp_epistemic_variance": gp_epistemic_variance,
                    "trajectory_variance": clamped_trajectory_variance,
                    "total_variance": clamped_total,
                    "nb_conditional_variance_estimate": clamped_poisson_sampling,
                    "nb_total_variance_estimate": clamped_total,
                    "tight_tail_corrected_bound": clamped_poisson_sampling + gp_epistemic_variance + clamped_trajectory_variance,
                    "conservative_tail_corrected_bound": clamped_poisson_sampling + gp_epistemic_variance + clamped_trajectory_variance,
                    "exact_tail_correction": 0.0,
                    "conservative_tail_correction": 0.0,
                }
            )
        if bootstrap_tight:
            tail_probability = 1.0 - config.confidence_level
            lower_quantile = 100.0 * tail_probability / 2.0
            upper_quantile = 100.0 * (1.0 - tail_probability / 2.0)
            uncertainty.update(
                {
                    "alpha_interval": np.percentile(
                        bootstrap_alpha, [lower_quantile, upper_quantile]
                    ).tolist(),
                    "threshold_interval": np.percentile(
                        bootstrap_thresholds, [lower_quantile, upper_quantile]
                    ).tolist(),
                    "tight_bound_interval": np.percentile(
                        bootstrap_tight, [lower_quantile, upper_quantile]
                    ).tolist(),
                    "conservative_bound_interval": np.percentile(
                        bootstrap_conservative, [lower_quantile, upper_quantile]
                    ).tolist(),
                }
            )
    elif identifier_values:
        uncertainty["bootstrap_status"] = "insufficient_day_groups"
    else:
        uncertainty["bootstrap_status"] = "observation_day_ids_unavailable"
    report["uncertainty"] = uncertainty
    return report


def fit_window_count_model(
    daily_counts: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
    *,
    included_dates: Sequence[date | str] | None = None,
    window_size: int,
    config: CountModelConfig | None = None,
) -> dict[str, Any]:
    """Fit a GPy Poisson Laplace GP and same-day AR structure to one H/W sample."""

    import GPy

    if config is None:
        config = CountModelConfig()
    daily = [np.asarray(values, dtype=float).reshape(-1) for values in daily_counts]
    if len(daily) < config.minimum_training_days + config.validation_days:
        return {
            "status": "rejected",
            "model_family": None,
            "rejection_codes": ["insufficient_gp_training_days"],
            "diagnostics": {
                "complete_day_count": len(daily),
                "minimum_training_days": config.minimum_training_days,
                "validation_days": config.validation_days,
            },
        }
    if any(values.ndim != 1 for values in daily) or not daily:
        raise ValueError("daily_counts must contain a non-empty sequence of one-dimensional arrays.")
    slots_per_day = int(daily[0].size)
    if any(values.size != slots_per_day for values in daily):
        raise ValueError("Every day must contain the same number of base-resolution slots.")
    if window_size <= 0 or slots_per_day % window_size:
        raise CandidateWindowError("window_size must divide the daily active window evenly.")
    aggregated_days = [
        values.reshape(-1, window_size).sum(axis=1)
        for values in daily
    ]
    windows_per_day = aggregated_days[0].size
    if included_dates is None:
        parsed_dates = [date(2000, 1, day_index + 1) for day_index in range(len(daily))]
    else:
        parsed_dates = [
            value
            if isinstance(value, date)
            else date.fromisoformat(str(value).split("T", 1)[0])
            for value in included_dates
        ]
    if len(parsed_dates) != len(aggregated_days):
        raise ValueError("included_dates must contain one entry per day.")

    candidates: list[dict[str, Any]] = []
    maximum_order = min(config.max_markov_order, windows_per_day - 1)
    for order in range(maximum_order + 1):
        feature_rows: list[list[float]] = []
        targets: list[float] = []
        day_ids: list[int] = []
        observation_ids: list[str] = []
        window_counts: list[float] = []
        for day_index, values in enumerate(aggregated_days):
            for window_index in range(windows_per_day):
                position = (window_index + 0.5) / windows_per_day
                day_position = day_index / max(1, len(aggregated_days) - 1)
                weekday = parsed_dates[day_index].weekday()
                weekday_features = [float(weekday == value) for value in range(7)]
                lag_features = []
                lag_masks = []
                for lag in range(1, order + 1):
                    available = window_index >= lag
                    lag_features.append(
                        float(np.log1p(values[window_index - lag])) if available else 0.0
                    )
                    lag_masks.append(float(available))
                feature_rows.append(
                    [
                        position,
                        float(np.sin(2.0 * np.pi * position)),
                        float(np.cos(2.0 * np.pi * position)),
                        day_position,
                        *weekday_features,
                        *lag_features,
                        *lag_masks,
                    ]
                )
                window_counts.append(float(values[window_index]))
                targets.append(float(np.log1p(values[window_index])))
                day_ids.append(day_index)
                observation_ids.append(
                    f"{parsed_dates[day_index].isoformat()}:{window_index}"
                )
        features = np.asarray(feature_rows, dtype=float)
        target = np.asarray(targets, dtype=float)
        day_array = np.asarray(day_ids, dtype=int)
        counts = np.asarray(window_counts, dtype=float)
        validation_indices = np.linspace(
            1,
            len(aggregated_days) - 1,
            num=min(config.validation_days, len(aggregated_days) - 1),
            dtype=int,
        )
        validation_indices = np.unique(validation_indices)
        validation_mask = np.isin(day_array, validation_indices)
        train_mask = ~validation_mask
        if (
            np.unique(day_array[train_mask]).size < config.minimum_training_days
            or features[train_mask].shape[0] < 2
            or features[validation_mask].shape[0] < 2
        ):
            continue
        feature_mean = features[train_mask].mean(axis=0)
        feature_scale = features[train_mask].std(axis=0)
        feature_scale = np.where(feature_scale > 1e-12, feature_scale, 1.0)
        transformed_train = (features[train_mask] - feature_mean) / feature_scale
        transformed_validation = (features[validation_mask] - feature_mean) / feature_scale
        intra_kernel = GPy.kern.Matern32(
            input_dim=3,
            variance=1.0,
            lengthscale=1.0,
            active_dims=list(range(3)),
            ARD=False,
        )
        trend_kernel = GPy.kern.Matern32(
            input_dim=1,
            variance=1.0,
            lengthscale=1.0,
            active_dims=[3],
            ARD=False,
        )
        dow_end = 11
        dow_kernel = GPy.kern.Linear(
            input_dim=7,
            active_dims=list(range(4, dow_end)),
            ARD=False,
        )
        ar_start = dow_end
        ar_width = order * 2
        ar_kernel = (
            GPy.kern.Matern32(
                input_dim=max(1, ar_width),
                variance=1.0,
                lengthscale=1.0,
                active_dims=list(range(ar_start, ar_start + ar_width)) if ar_width else [0],
                ARD=True,
            )
            if ar_width
            else GPy.kern.Bias(input_dim=1, active_dims=[0])
        )
        kernel = intra_kernel + trend_kernel + dow_kernel + ar_kernel
        likelihood = GPy.likelihoods.Poisson()
        inference = GPy.inference.latent_function_inference.Laplace()
        fit_warnings = []
        try:
            validation_model = GPy.core.GP(
                transformed_train,
                counts[train_mask].reshape(-1, 1),
                kernel=kernel,
                likelihood=likelihood,
                inference_method=inference,
                normalizer=False,
            )
        except Exception as error:
            fit_warnings.append(type(error).__name__)
            continue
        try:
            validation_model.optimize(messages=False, max_iters=50)
        except Exception as error:
            fit_warnings.append(type(error).__name__)
        prediction, prediction_var = validation_model.predict(transformed_validation)
        prediction = np.asarray(prediction, dtype=float).reshape(-1)
        prediction_std = np.sqrt(np.maximum(np.asarray(prediction_var, dtype=float).reshape(-1), 0.0))
        validation_rmse = float(np.sqrt(np.mean(np.square(counts[validation_mask] - prediction))))
        validation_predicted_means = np.maximum(prediction, np.finfo(float).eps)
        validation_log_score = float(
            np.mean(-stats.poisson.logpmf(counts[validation_mask], validation_predicted_means))
        )
        validation_day_log_scores = []
        validation_day_ids = np.asarray(day_array[validation_mask], dtype=int)
        for validation_day in np.unique(validation_day_ids):
            day_mask = validation_day_ids == validation_day
            day_scores = -stats.poisson.logpmf(
                counts[validation_mask][day_mask],
                validation_predicted_means[day_mask],
            )
            validation_day_log_scores.append(float(np.mean(day_scores)))
        validation_means = np.maximum(prediction, np.finfo(float).eps)
        validation_latent_variances = np.maximum(
            np.asarray(prediction_var, dtype=float).reshape(-1),
            0.0,
        )
        validation_counts = counts[validation_mask]
        validation_observation_ids = np.asarray(observation_ids, dtype=object)[validation_mask].tolist()
        candidates.append(
            {
                "markov_order": order,
                "validation_rmse": validation_rmse,
                "validation_log_score": validation_log_score,
                "validation_day_log_scores": validation_day_log_scores,
                "convergence_warning_count": len(fit_warnings),
                "validation_means": validation_means,
                "validation_counts": validation_counts,
                "validation_latent_variances": validation_latent_variances,
                "validation_latent_means": np.asarray(prediction, dtype=float).reshape(-1),
                "validation_count_means": validation_means,
                "validation_day_ids": day_array[validation_mask].tolist(),
                "validation_observation_ids": validation_observation_ids,
                "features": features,
                "target": target,
                "counts": counts,
                "observation_ids": observation_ids,
            }
        )
    if not candidates:
        return {
            "status": "rejected",
            "model_family": None,
            "rejection_codes": ["markov_model_not_identifiable"],
        }
    selected = min(
        candidates,
        key=lambda candidate: (
            float(candidate["validation_log_score"]),
            int(candidate["markov_order"]),
        ),
    )
    selected_features = np.asarray(selected["features"], dtype=float)
    selected_target = np.asarray(selected["target"], dtype=float)
    selected_counts = np.asarray(selected["counts"], dtype=float)
    feature_mean = selected_features.mean(axis=0)
    feature_scale = selected_features.std(axis=0)
    feature_scale = np.where(feature_scale > 1e-12, feature_scale, 1.0)
    transformed_features = (selected_features - feature_mean) / feature_scale
    selected_order = int(selected["markov_order"])
    intra_kernel = GPy.kern.Matern32(
        input_dim=3,
        variance=1.0,
        lengthscale=1.0,
        active_dims=list(range(3)),
        ARD=False,
    )
    trend_kernel = GPy.kern.Matern32(
        input_dim=1,
        variance=1.0,
        lengthscale=1.0,
        active_dims=[3],
        ARD=False,
    )
    dow_kernel = GPy.kern.Linear(
        input_dim=7,
        active_dims=list(range(4, 11)),
        ARD=False,
    )
    ar_width = selected_order * 2
    ar_kernel = (
        GPy.kern.Matern32(
            input_dim=ar_width,
            variance=1.0,
            lengthscale=1.0,
            active_dims=list(range(11, 11 + ar_width)),
            ARD=True,
        )
        if ar_width
        else GPy.kern.Bias(input_dim=1, active_dims=[0])
    )
    kernel = intra_kernel + trend_kernel + dow_kernel + ar_kernel
    likelihood = GPy.likelihoods.Poisson()
    inference = GPy.inference.latent_function_inference.Laplace()
    fit_warnings = []
    try:
        model = GPy.core.GP(
            transformed_features,
            selected_counts.reshape(-1, 1),
            kernel=kernel,
            likelihood=likelihood,
            inference_method=inference,
            normalizer=False,
        )
        model.optimize(messages=False, max_iters=50)
    except Exception as error:
        return {
            "status": "rejected",
            "model_family": None,
            "rejection_codes": ["gpy_laplace_initialization_failed"],
            "diagnostics": {
                "gpy_initialization_error": f"{type(error).__name__}: {error}",
                "markov_order": int(selected["markov_order"]),
                "kernel": str(kernel),
            },
        }
    fitted_means, fitted_variance = model.predict(transformed_features)
    fitted_means = np.maximum(
        np.asarray(fitted_means, dtype=float).reshape(-1),
        np.finfo(float).eps,
    )
    fitted_log_std = np.sqrt(
        np.maximum(np.asarray(fitted_variance, dtype=float).reshape(-1), 0.0)
    )
    validation_means = np.asarray(selected["validation_means"], dtype=float)
    validation_counts = np.asarray(selected["validation_counts"], dtype=float)
    residual_df = max(1, validation_counts.size - transformed_features.shape[1] - 1)
    pearson_dispersion = float(
        np.sum(np.square(validation_counts - validation_means) / validation_means)
        / residual_df
    )
    dispersion_lower = float(stats.chi2.ppf(0.05, residual_df) / residual_df)
    dispersion_upper = float(stats.chi2.ppf(0.95, residual_df) / residual_df)
    dispersion_direction = (
        "equidispersed"
        if dispersion_lower <= pearson_dispersion <= dispersion_upper
        else "overdispersed" if pearson_dispersion > dispersion_upper else "underdispersed"
    )
    full_sample_counts = np.concatenate(aggregated_days)
    full_sample_report = report_window_variance(
        full_sample_counts,
        window_identity={"micro_window": window_size},
    )
    common_result = {
        "functional_model": "gpy_poisson_laplace",
        "markov_order": int(selected["markov_order"]),
        "markov_selection_score": float(selected["validation_log_score"]),
        "validation_log_score": float(selected["validation_log_score"]),
        "validation_day_log_scores": list(selected["validation_day_log_scores"]),
        "validation_observation_ids": list(selected["validation_observation_ids"]),
        "validation_day_ids": list(selected["validation_day_ids"]),
        "validation_rmse": float(selected["validation_rmse"]),
        "fitted_means": fitted_means.tolist(),
        "fitted_log_standard_deviation": fitted_log_std.tolist(),
        "counts": selected_counts.tolist(),
        "diagnostics": {
            "pearson_dispersion": pearson_dispersion,
            "pearson_dispersion_lower": dispersion_lower,
            "pearson_dispersion_upper": dispersion_upper,
            "residual_dispersion_direction": dispersion_direction,
            "validation_rmse": float(selected["validation_rmse"]),
            "training_observations": int(selected_counts.size),
            "kernel": str(model.kern),
            "selected_order_validation_convergence_warnings": int(
                selected["convergence_warning_count"]
            ),
            "full_fit_convergence_warning_count": len(fit_warnings),
        },
    }
    if dispersion_direction == "underdispersed":
        gp1_lambda = float(np.clip(1.0 - np.sqrt(max(pearson_dispersion, np.finfo(float).eps)), 0.0, 1.0))
        poisson_sampling = float(np.mean(fitted_means))
        trajectory_variance = float(np.var(fitted_means, ddof=1)) if fitted_means.size > 1 else 0.0
        gp_epistemic_variance = float(
            np.mean(np.square(fitted_means) * np.expm1(np.square(fitted_log_std)))
        )
        dispersion_component = float((pearson_dispersion - 1.0) * poisson_sampling)
        within_day_variance = poisson_sampling + dispersion_component + gp_epistemic_variance
        between_days_variance = trajectory_variance
        total_variance = within_day_variance + between_days_variance
        two_component_variance = {
            "within_day_variance": within_day_variance,
            "between_days_variance": between_days_variance,
            "total_variance": total_variance,
            "interpretation": "within-day combines count variability and latent fit uncertainty; between-days captures variation in the fitted daily trajectory",
        }
        four_component_variance = {
            "poisson_sampling": poisson_sampling,
            "dispersion_component": dispersion_component,
            "gp_epistemic_variance": gp_epistemic_variance,
            "trajectory_variance": trajectory_variance,
            "total": total_variance,
            "deprecated": True,
        }
        underdispersion_report = {
            **full_sample_report,
            "model_sample_size": int(selected_counts.size),
            "model_adjusted_status": "estimated",
            "model_family": "generalized_poisson",
            "two_component_variance": two_component_variance,
            "four_component_variance": four_component_variance,
            "gp1_fit": {
                "lambda": gp1_lambda,
                "pearson_dispersion": pearson_dispersion,
                "conditional_variance_factor": pearson_dispersion,
                "converged": True,
                "identifiability_passed": True,
            },
        }
        underdispersion_report["conditional_mean"] = {
            "estimator": "gpy_poisson_laplace",
            "fitted_mean_summary": {
                "minimum": float(np.min(fitted_means)),
                "mean": float(np.mean(fitted_means)),
                "maximum": float(np.max(fitted_means)),
            },
        }
        underdispersion_report["dispersion_family"] = "generalized_poisson"
        underdispersion_report["law_of_total_variance"] = underdispersion_report.get("two_component_variance")
        underdispersion_report["finite_sample_decomposition"] = {
            "within_day_variance": within_day_variance,
            "between_days_variance": between_days_variance,
            "total_variance": total_variance,
            "variance_model": "within_day_and_between_days",
            "interpretation": two_component_variance["interpretation"],
            "dispersion_component": dispersion_component,
            "poisson_sampling": poisson_sampling,
            "gp_epistemic_variance": gp_epistemic_variance,
            "trajectory_variance": trajectory_variance,
        }
        return {
            "status": "recommended",
            "model_family": "generalized_poisson",
            "rejection_codes": [],
            "dispersion_family": "generalized_poisson",
            "gp1_fit": underdispersion_report["gp1_fit"],
            "variance_report": underdispersion_report,
            **common_result,
        }
    if dispersion_direction == "equidispersed":
        poisson_report = report_window_variance(
            full_sample_counts,
            window_identity={"micro_window": window_size},
        )
        poisson_report["model_sample_size"] = int(selected_counts.size)
        poisson_report["conditional_mean"] = {
            "estimator": "gpy_poisson_laplace",
            "fitted_mean_summary": {
                "minimum": float(np.min(fitted_means)),
                "mean": float(np.mean(fitted_means)),
                "maximum": float(np.max(fitted_means)),
            },
        }
        return {
            "status": "recommended",
            "model_family": "poisson",
            "rejection_codes": [],
            "variance_report": poisson_report,
            **common_result,
        }

    validation_alpha = float(
        np.sum(np.square(validation_counts - validation_means) - validation_means)
        / np.sum(np.square(validation_means))
    )
    held_out_observations = [
        {
            "observation_id": str(selected["validation_observation_ids"][index]),
            "day_id": str(selected["validation_observation_ids"][index]).split(":", 1)[0],
            "Y": float(validation_counts[index]),
            "mu_hat": float(validation_means[index]),
            "f_hat": float(selected["validation_latent_means"][index]),
            "sigma_f2": float(selected["validation_latent_variances"][index]),
        }
        for index in range(validation_counts.size)
    ]
    variance_report = report_window_variance(
        validation_counts,
        fitted_means=validation_means,
        alpha=validation_alpha,
        model_family="negative_binomial",
        config=config.variance_config,
        observation_ids=selected["validation_observation_ids"],
        fitted_latent_variances=selected["validation_latent_variances"],
        held_out_observations=held_out_observations,
        window_identity={"micro_window": window_size},
    )
    alpha = variance_report.get("nb_fit", {}).get("alpha")
    bootstrap_status = variance_report.get("uncertainty", {}).get("bootstrap_status")
    if bootstrap_status == "computed_downgraded_to_poisson":
        return {
            "status": "recommended",
            "model_family": "poisson",
            "rejection_codes": [],
            "dispersion_family": "poisson",
            "variance_report": variance_report,
            **common_result,
        }
    if alpha is None or alpha <= 0 or not variance_report.get("finite_sample_decomposition"):
        return {
            "status": "rejected",
            "model_family": "overdispersed_unidentified",
            "rejection_codes": ["non_positive_nb_dispersion"],
            "variance_report": variance_report,
            **common_result,
        }
    variance_report["raw_sample"] = full_sample_report["raw_sample"]
    variance_report["window_identity"].update(
        {
            "sample_size": int(full_sample_counts.size),
            "model_sample_size": int(selected_counts.size),
            "micro_window": window_size,
        }
    )
    variance_report["finite_sample_decomposition"]["direct_sample_variance"] = full_sample_report[
        "raw_sample"
    ]["variance"]
    decomposition = variance_report["finite_sample_decomposition"]
    tail_supported = decomposition["tail_observation_count"] == 0 or (
        decomposition["tail_observation_count"] >= config.variance_config.min_tail_observations
    )
    if not tail_supported:
        return {
            "status": "rejected",
            "model_family": "negative_binomial",
            "rejection_codes": ["insufficient_tail_support"],
            "variance_report": variance_report,
            **common_result,
        }
    return {
        "status": "recommended",
        "model_family": "negative_binomial",
        "rejection_codes": [],
        "variance_report": variance_report,
        **common_result,
    }


def select_time_window(
    series: Sequence[float] | Iterable[float] | np.ndarray,
    candidate_windows: Sequence[int] | Iterable[int],
    *,
    config: WindowSelectionConfig | None = None,
) -> list[dict[str, float | int]]:
    """Validate the series, filter candidate windows, and return Poisson-compatible windows.

    The result is a list of dictionaries with keys: window_size, fano_factor,
    fano_lower, and fano_upper.
    """

    if config is None:
        config = WindowSelectionConfig()

    counts = _coerce_count_series(series)
    check_data_suitability(
        counts,
        min_event_rate=config.min_event_rate,
        max_zero_window_proportion=config.max_zero_window_proportion,
    )

    valid_windows = filter_candidate_windows(
        counts,
        candidate_windows,
        min_windows=config.min_windows,
    )

    acceptable_windows: list[dict[str, float | int]] = []
    for window_size in valid_windows:
        aggregated = aggregate_counts_by_window(counts, window_size)
        fano_summary = compute_fano_factor(aggregated)
        interval = compute_fano_confidence_interval(
            aggregated,
            confidence_level=config.confidence_level,
        )
        fano_value = float(fano_summary["fano_factor"])
        fano_lower = float(interval["fano_lower"])
        fano_upper = float(interval["fano_upper"])

        if fano_lower <= fano_value <= fano_upper:
            acceptable_windows.append(
                {
                    "window_size": int(window_size),
                    "fano_factor": fano_value,
                    "fano_lower": fano_lower,
                    "fano_upper": fano_upper,
                }
            )

    return acceptable_windows


_DURATION_PATTERN = re.compile(
    r"^\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>d(?:ays?)?|h(?:ours?)?|m(?:in(?:utes?)?)?|s(?:ec(?:onds?)?)?)?\s*$",
    re.IGNORECASE,
)


def _coerce_datetime(value: datetime | date | str, *, parameter: str) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, time.min)
    if not isinstance(value, str):
        raise TypeError(f"{parameter} must be a datetime, date, or ISO-8601 string.")
    return _parse_timestamp(value)


def _coerce_duration(
    value: timedelta | int | float | str,
    *,
    parameter: str,
    numeric_unit: str,
) -> timedelta:
    if isinstance(value, timedelta):
        result = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        multiplier = {"days": 86400.0, "hours": 3600.0, "minutes": 60.0, "seconds": 1.0}[numeric_unit]
        result = timedelta(seconds=float(value) * multiplier)
    elif isinstance(value, str):
        match = _DURATION_PATTERN.fullmatch(value)
        timedelta_match = re.fullmatch(
            r"\s*(?P<days>\d+) days?, (?P<hours>\d{1,2}):(?P<minutes>\d{2}):(?P<seconds>\d{2}(?:\.\d+)?)\s*",
            value,
            re.IGNORECASE,
        )
        if timedelta_match is not None:
            result = timedelta(
                days=int(timedelta_match.group("days")),
                hours=int(timedelta_match.group("hours")),
                minutes=int(timedelta_match.group("minutes")),
                seconds=float(timedelta_match.group("seconds")),
            )
        elif match is not None:
            amount = float(match.group("value"))
            unit_text = (match.group("unit") or numeric_unit).lower()
            if unit_text.startswith("d"):
                result = timedelta(days=amount)
            elif unit_text.startswith("h"):
                result = timedelta(hours=amount)
            elif unit_text.startswith("m"):
                result = timedelta(minutes=amount)
            else:
                result = timedelta(seconds=amount)
        else:
            raise ValueError(
                f"{parameter} must be a timedelta or a value such as '14 days', '2h', or '30m'."
            )
    else:
        raise TypeError(f"{parameter} must be a timedelta, number, or duration string.")

    if result <= timedelta(0):
        raise ValueError(f"{parameter} must be positive.")
    return result


def _iso_datetime(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _load_temporal_records(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]],
    *,
    datetime_column: str,
    count_column: str | None,
) -> tuple[list[datetime], list[float | None]]:
    if isinstance(data, (str, Path)):
        path = _resolve_data_file(data)
        with path.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"The file {path} does not appear to contain a CSV header row.")
            if datetime_column not in reader.fieldnames:
                raise ValueError(
                    f"Expected a '{datetime_column}' column in {path}, found {reader.fieldnames}."
                )
            if count_column is not None and count_column not in reader.fieldnames:
                raise ValueError(
                    f"Expected a '{count_column}' column in {path}, found {reader.fieldnames}."
                )
            raw_records: list[datetime | Mapping[str, Any]] = list(reader)
    else:
        raw_records = list(data)

    timestamps: list[datetime] = []
    values: list[float | None] = []
    for record in raw_records:
        if isinstance(record, datetime):
            raw_timestamp = record
            raw_count = None
        elif isinstance(record, Mapping):
            if datetime_column not in record:
                raise ValueError(f"Record is missing the '{datetime_column}' datetime column.")
            raw_timestamp = record[datetime_column]
            raw_count = record.get(count_column) if count_column is not None else None
            if count_column is not None and raw_count is None:
                raise ValueError(f"Record is missing the '{count_column}' count column.")
        else:
            raise TypeError("Temporal data must contain datetime values or mappings with a datetime column.")

        timestamp = _coerce_datetime(raw_timestamp, parameter=datetime_column)
        timestamps.append(timestamp)
        values.append(float(raw_count) if raw_count is not None else None)

    if not timestamps:
        raise ValueError("The temporal dataset is empty.")
    awareness = [timestamp.utcoffset() is not None for timestamp in timestamps]
    if any(awareness) and not all(awareness):
        raise ValueError("The datetime column mixes timezone-aware and timezone-naive values.")

    ordered = sorted(zip(timestamps, values), key=lambda item: item[0])
    return [item[0] for item in ordered], [item[1] for item in ordered]


def _coerce_time_of_day(value: time | str, *, parameter: str) -> time:
    if isinstance(value, time):
        if value.tzinfo is not None:
            raise ValueError(f"{parameter} must not include a timezone offset.")
        return value
    if isinstance(value, str):
        try:
            parsed = time.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{parameter} must be an ISO time such as '08:00'.") from exc
        if parsed.tzinfo is not None:
            raise ValueError(f"{parameter} must not include a timezone offset.")
        return parsed
    raise TypeError(f"{parameter} must be a datetime.time or ISO time string.")


def _coerce_active_window(
    active_window: Sequence[time | str] | Mapping[str, time | str],
) -> tuple[time, time, float, str]:
    if isinstance(active_window, Mapping):
        if "start" not in active_window or "end" not in active_window:
            raise ValueError("active_window must provide 'start' and 'end' values.")
        raw_start, raw_end = active_window["start"], active_window["end"]
    else:
        if len(active_window) != 2:
            raise ValueError("active_window must contain exactly a start and end time.")
        raw_start, raw_end = active_window
    start = _coerce_time_of_day(raw_start, parameter="active_window start")
    end_is_next_midnight = isinstance(raw_end, str) and raw_end.strip() in {"24:00", "24:00:00"}
    end = time.min if end_is_next_midnight else _coerce_time_of_day(raw_end, parameter="active_window end")
    start_seconds = _time_of_day_seconds(start)
    end_seconds = 86400.0 if end_is_next_midnight else _time_of_day_seconds(end)
    if end_seconds <= start_seconds:
        raise ValueError("Circular active windows that cross midnight are not supported; use 24:00 for a full-day end.")
    return start, end, end_seconds, "24:00" if end_is_next_midnight else _time_label(end)


def _time_label(value: time) -> str:
    return value.strftime("%H:%M:%S" if value.second or value.microsecond else "%H:%M")


def _active_window_mapping(
    active_window: Sequence[time | str] | Mapping[str, time | str],
) -> dict[str, str | bool | float]:
    start, _, end_seconds, end_label = _coerce_active_window(active_window)
    return {
        "start": _time_label(start),
        "end": end_label,
        "duration_seconds": end_seconds - _time_of_day_seconds(start),
        "half_open": True,
    }


def _time_of_day_seconds(value: time) -> float:
    return value.hour * 3600 + value.minute * 60 + value.second + value.microsecond / 1e6


def _period_label(start: datetime, end: datetime) -> str:
    end_label = "24:00" if end.date() > start.date() else end.strftime("%H:%M")
    return f"{start:%H:%M}-{end_label}"


def select_active_window(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]],
    *,
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    config: ActiveWindowConfig | None = None,
) -> dict[str, Any]:
    """Return a recurring daily active block or attach an audit to a hurdle-model error."""

    if config is None:
        config = ActiveWindowConfig()
    resolution = _coerce_duration(
        base_resolution,
        parameter="base_resolution",
        numeric_unit="hours",
    )
    resolution_seconds = resolution.total_seconds()
    if 86400.0 % resolution_seconds != 0:
        raise ValueError("base_resolution must divide a 24-hour day evenly.")

    timestamps, supplied_counts = _load_temporal_records(
        data,
        datetime_column=datetime_column,
        count_column=count_column,
    )
    first_day, last_day, omitted = _find_full_day_bounds(timestamps)
    complete_days = max(0, (last_day - first_day).days + 1)
    report: dict[str, Any] = {
        "first_complete_day": first_day.isoformat() if complete_days else None,
        "last_complete_day": last_day.isoformat() if complete_days else None,
        "complete_day_count": complete_days,
        "base_resolution": str(resolution),
        "base_resolution_seconds": resolution_seconds,
        "omitted_prefix": omitted["prefix"],
        "omitted_suffix": omitted["suffix"],
        "config": asdict(config),
    }
    if complete_days < config.min_complete_days:
        report.update({"reason": "insufficient_complete_days", "candidate_runs": []})
        raise ActiveWindowSelectionError(
            "Too few complete calendar days are available to identify a recurring active window; "
            "investigate a hurdle or zero-inflated model or provide more data.",
            report,
        )

    slots_per_day = int(86400.0 // resolution_seconds)
    profiles = np.zeros((complete_days, slots_per_day), dtype=float)
    for timestamp, supplied_count in zip(timestamps, supplied_counts):
        day_index = (timestamp.date() - first_day).days
        if not 0 <= day_index < complete_days:
            continue
        timestamp_seconds = (
            timestamp.hour * 3600
            + timestamp.minute * 60
            + timestamp.second
            + timestamp.microsecond / 1e6
        )
        slot_index = int(timestamp_seconds // resolution_seconds)
        increment = 1.0 if supplied_count is None else float(supplied_count)
        if not np.isfinite(increment) or increment < 0:
            raise ValueError("Count values must be finite and non-negative.")
        profiles[day_index, slot_index] += increment

    nonzero_proportions = np.mean(profiles > 0, axis=0)
    mean_counts = np.mean(profiles, axis=0)
    active_slots = (
        (nonzero_proportions >= config.min_nonzero_day_proportion)
        & (mean_counts >= config.min_slot_event_rate)
    )
    active_indices = np.flatnonzero(active_slots).tolist()
    runs: list[tuple[int, int]] = []
    if active_indices:
        run_start = active_indices[0]
        run_end = active_indices[0]
        for slot_index in active_indices[1:]:
            if slot_index - run_end - 1 <= config.max_inactive_slots:
                run_end = slot_index
            else:
                runs.append((run_start, run_end + 1))
                run_start = run_end = slot_index
        runs.append((run_start, run_end + 1))

    candidate_runs: list[dict[str, Any]] = []
    qualified_runs: list[dict[str, Any]] = []
    for run_index, (start_slot, end_slot) in enumerate(runs):
        duration_seconds = (end_slot - start_slot) * resolution_seconds
        candidate = {
            "start": _time_label((datetime.min + timedelta(seconds=start_slot * resolution_seconds)).time()),
            "end": "24:00" if end_slot == slots_per_day else _time_label((datetime.min + timedelta(seconds=end_slot * resolution_seconds)).time()),
            "start_slot": start_slot,
            "end_slot_exclusive": end_slot,
            "duration_seconds": duration_seconds,
            "meets_minimum_duration": timedelta(seconds=duration_seconds) >= config.min_active_window,
            "inside_zero_slot_proportion": float(np.mean(profiles[:, start_slot:end_slot] == 0)),
            "event_count": float(np.sum(profiles[:, start_slot:end_slot])),
            "candidate_index": run_index,
        }
        candidate_runs.append(candidate)
        if candidate["meets_minimum_duration"] and candidate["inside_zero_slot_proportion"] <= config.max_zero_slot_proportion:
            qualified_runs.append(candidate)

    slot_audit = []
    for slot_index in range(slots_per_day):
        slot_start = (datetime.min + timedelta(seconds=slot_index * resolution_seconds)).time()
        slot_end = (datetime.min + timedelta(seconds=(slot_index + 1) * resolution_seconds)).time()
        slot_audit.append(
            {
                "start": _time_label(slot_start),
                "end": _time_label(slot_end),
                "nonzero_day_proportion": float(nonzero_proportions[slot_index]),
                "mean_event_count": float(mean_counts[slot_index]),
                "active": bool(active_slots[slot_index]),
            }
        )
    report["slot_audit"] = slot_audit
    report["candidate_runs"] = candidate_runs

    if not qualified_runs:
        report.update(
            {
                "reason": "no_qualifying_contiguous_active_window",
                "recommended_model": "hurdle or zero-inflated count model",
                "full_day_zero_slot_proportion": float(np.mean(profiles == 0)),
                "full_day_event_rate": float(np.mean(profiles)),
            }
        )
        raise ActiveWindowSelectionError(
            "No stable, sufficiently dense contiguous daily active window was found. "
            "Investigate a hurdle or zero-inflated count model for this series.",
            report,
        )

    if config.tie_break == "earliest":
        selected = min(qualified_runs, key=lambda candidate: candidate["start_slot"])
    else:
        selected = min(
            qualified_runs,
            key=lambda candidate: (
                -float(candidate["duration_seconds"]),
                int(candidate["start_slot"]),
            ),
        )
    start_slot = int(selected["start_slot"])
    end_slot = int(selected["end_slot_exclusive"])
    inside = profiles[:, start_slot:end_slot]
    outside = np.concatenate((profiles[:, :start_slot], profiles[:, end_slot:]), axis=1)
    outside_by_date = outside.sum(axis=1)
    outside_by_slot = outside.sum(axis=0) if outside.shape[1] else np.asarray([], dtype=float)
    outside_slot_indices = list(range(start_slot)) + list(range(end_slot, slots_per_day))
    report.update(
        {
            "active_window": {
                "start": selected["start"],
                "end": selected["end"],
                "duration_seconds": selected["duration_seconds"],
                "half_open": True,
            },
            "selected_candidate_index": selected["candidate_index"],
            "selection_reason": config.tie_break,
            "inside_event_count": float(np.sum(inside)),
            "inside_event_proportion": float(np.sum(inside) / np.sum(profiles)) if np.sum(profiles) else 0.0,
            "outside_event_count": float(np.sum(outside)),
            "outside_event_proportion": float(np.sum(outside) / np.sum(profiles)) if np.sum(profiles) else 0.0,
            "inside_zero_slot_proportion": float(np.mean(inside == 0)),
            "outside_zero_slot_proportion": float(np.mean(outside == 0)) if outside.size else None,
            "outside_event_count_by_date": {
                (first_day + timedelta(days=index)).isoformat(): float(value)
                for index, value in enumerate(outside_by_date)
            },
            "outside_event_count_by_time_slot": {
                slot_audit[slot_index]["start"]: float(count)
                for slot_index, count in zip(outside_slot_indices, outside_by_slot)
            },
            "first_outside_timestamp": None,
            "last_outside_timestamp": None,
        }
    )
    outside_timestamps = [
        timestamp
        for timestamp in timestamps
        if first_day <= timestamp.date() <= last_day
        and not (
            start_slot * resolution_seconds
            <= _time_of_day_seconds(timestamp.time())
            < end_slot * resolution_seconds
        )
    ]
    if outside_timestamps:
        report["first_outside_timestamp"] = _iso_datetime(outside_timestamps[0])
        report["last_outside_timestamp"] = _iso_datetime(outside_timestamps[-1])
    return report


def extract_horizon(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]],
    *,
    start_date: datetime | date | str | None = None,
    horizon_window: timedelta | int | float | str | None = None,
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    boundary_policy: str = "error",
) -> dict[str, Any]:
    """Extract a complete half-open horizon and aggregate it to a regular count grid."""

    if boundary_policy not in {"error", "truncate"}:
        raise ValueError("boundary_policy must be either 'error' or 'truncate'.")

    resolution = _coerce_duration(
        base_resolution,
        parameter="base_resolution",
        numeric_unit="hours",
    )
    timestamps, supplied_counts = _load_temporal_records(
        data,
        datetime_column=datetime_column,
        count_column=count_column,
    )
    source_start = timestamps[0]
    source_end = timestamps[-1]
    is_full_range = horizon_window is None
    inferred_full_start = is_full_range and start_date is None
    if start_date is None:
        requested_start = source_start
        if is_full_range:
            day_start = requested_start.replace(hour=0, minute=0, second=0, microsecond=0)
            elapsed = (requested_start - day_start).total_seconds()
            requested_start = day_start + timedelta(
                seconds=(int(elapsed // resolution.total_seconds()) * resolution.total_seconds())
            )
    else:
        requested_start = _coerce_datetime(start_date, parameter="start_date")
    horizon = (
        None
        if horizon_window is None
        else _coerce_duration(horizon_window, parameter="horizon_window", numeric_unit="days")
    )
    if is_full_range:
        source_day_start = source_end.replace(hour=0, minute=0, second=0, microsecond=0)
        elapsed_to_source_end = (source_end - source_day_start).total_seconds()
        requested_end = source_day_start + timedelta(
            seconds=(
                int(elapsed_to_source_end // resolution.total_seconds()) + 1
            )
            * resolution.total_seconds()
        )
    else:
        requested_end = requested_start + horizon  # type: ignore[operator]

    starts_before_source = requested_start < source_start and not inferred_full_start
    ends_after_source = (
        False
        if is_full_range
        else requested_end > source_end
    )
    if (starts_before_source or ends_after_source) and boundary_policy == "error":
        raise HorizonBoundaryError(
            f"Requested horizon [{_iso_datetime(requested_start)}, {_iso_datetime(requested_end)}) "
            f"is not fully covered by the available bounds [{_iso_datetime(source_start)}, "
            f"{_iso_datetime(source_end)}]."
        )

    actual_start = (
        requested_start
        if inferred_full_start
        else max(requested_start, source_start)
    )
    available_end = requested_end if is_full_range else source_end
    actual_end = min(requested_end, available_end)
    if actual_end <= actual_start:
        raise HorizonBoundaryError("The requested horizon does not overlap the available dataset.")

    available_seconds = (actual_end - actual_start).total_seconds()
    resolution_seconds = resolution.total_seconds()
    complete_intervals = int(available_seconds // resolution_seconds)
    remainder_seconds = available_seconds - complete_intervals * resolution_seconds
    aggregated_end = actual_start + timedelta(seconds=complete_intervals * resolution_seconds)
    if complete_intervals < 1:
        raise HorizonBoundaryError(
            "The requested horizon contains fewer than one complete base-resolution interval."
        )

    counts = np.zeros(complete_intervals, dtype=float)
    selected_event_count = 0
    for timestamp, supplied_count in zip(timestamps, supplied_counts):
        if not (actual_start <= timestamp < aggregated_end):
            continue
        index = int((timestamp - actual_start).total_seconds() // resolution_seconds)
        if index >= complete_intervals:
            continue
        increment = 1.0 if supplied_count is None else supplied_count
        if not np.isfinite(increment) or increment < 0:
            raise ValueError("Count values must be finite and non-negative.")
        counts[index] += increment
        selected_event_count += 1 if supplied_count is None else int(supplied_count)

    boundary_metadata = {
        "requested_start": _iso_datetime(requested_start),
        "requested_end": _iso_datetime(requested_end),
        "actual_start": _iso_datetime(actual_start),
        "actual_end": _iso_datetime(aggregated_end),
        "source_start": _iso_datetime(source_start),
        "source_end": _iso_datetime(source_end),
        "is_complete": is_full_range or not (starts_before_source or ends_after_source),
        "truncated_prefix": (
            _iso_datetime(source_start)
            if starts_before_source and boundary_policy == "truncate"
            else None
        ),
        "truncated_suffix": (
            _iso_datetime(aggregated_end)
            if ends_after_source and boundary_policy == "truncate"
            else None
        ),
        "remainder_seconds": remainder_seconds,
    }
    interval_starts = [
        actual_start + timedelta(seconds=index * resolution_seconds)
        for index in range(complete_intervals)
    ]
    return {
        "evaluation_mode": "full_range" if is_full_range else "horizon_scoped",
        "start_date": boundary_metadata["actual_start"],
        "end_date": boundary_metadata["actual_end"],
        "requested_start_date": boundary_metadata["requested_start"],
        "requested_end_date": boundary_metadata["requested_end"],
        "horizon_window": str(horizon) if horizon is not None else None,
        "evaluation_duration": str(aggregated_end - actual_start),
        "base_resolution": str(resolution),
        "base_resolution_seconds": resolution_seconds,
        "is_complete": boundary_metadata["is_complete"],
        "boundary_metadata": boundary_metadata,
        "number_of_events": selected_event_count,
        "number_of_base_intervals": complete_intervals,
        "interval_starts": interval_starts,
        "counts": counts.tolist(),
    }


def extract_active_horizon(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]],
    *,
    active_window: Sequence[time | str] | Mapping[str, time | str],
    start_date: datetime | date | str | None = None,
    horizon_window: timedelta | int | float | str | None = None,
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    boundary_policy: str = "error",
) -> dict[str, Any]:
    """Extract one approved active interval per complete calendar date."""

    if boundary_policy not in {"error", "truncate"}:
        raise ValueError("boundary_policy must be either 'error' or 'truncate'.")
    active_start, active_end, active_end_seconds, active_end_label = _coerce_active_window(active_window)
    resolution = _coerce_duration(
        base_resolution,
        parameter="base_resolution",
        numeric_unit="hours",
    )
    resolution_seconds = resolution.total_seconds()
    active_start_seconds = _time_of_day_seconds(active_start)
    duration_seconds = active_end_seconds - active_start_seconds
    if duration_seconds % resolution_seconds != 0:
        raise ValueError("active_window must align to whole base-resolution intervals.")
    if active_start_seconds % resolution_seconds != 0:
        raise ValueError("active_window start must align to the base-resolution grid.")
    slots_per_day = int(duration_seconds // resolution_seconds)

    timestamps, supplied_counts = _load_temporal_records(
        data,
        datetime_column=datetime_column,
        count_column=count_column,
    )
    available_start, available_last, omitted = _find_full_day_bounds(timestamps)
    if available_start > available_last:
        raise HorizonBoundaryError("The dataset contains no complete calendar days.")
    available_end = available_last + timedelta(days=1)
    requested_start_date = (
        _coerce_datetime(start_date, parameter="start_date").date()
        if start_date is not None
        else available_start
    )
    horizon = None
    if horizon_window is None:
        requested_end_date = available_end
    else:
        horizon = _coerce_duration(
            horizon_window,
            parameter="horizon_window",
            numeric_unit="days",
        )
        horizon_days = horizon.total_seconds() / 86400.0
        if not horizon_days.is_integer():
            raise ValueError("horizon_window must contain a whole number of calendar days.")
        requested_end_date = requested_start_date + timedelta(days=int(horizon_days))

    starts_before = requested_start_date < available_start
    ends_after = requested_end_date > available_end
    if (starts_before or ends_after) and boundary_policy == "error":
        raise HorizonBoundaryError(
            "Requested active-day horizon is not fully covered by the available complete-day "
            f"bounds [{available_start.isoformat()}, {available_end.isoformat()})."
        )
    actual_start_date = max(requested_start_date, available_start)
    actual_end_date = min(requested_end_date, available_end)
    if actual_end_date <= actual_start_date:
        raise HorizonBoundaryError("The requested active-day horizon overlaps no complete dates.")
    included_dates = [
        actual_start_date + timedelta(days=offset)
        for offset in range((actual_end_date - actual_start_date).days)
    ]
    daily_counts = np.zeros((len(included_dates), slots_per_day), dtype=float)
    full_day_counts = np.zeros((len(included_dates), int(86400.0 // resolution_seconds)), dtype=float)
    date_indices = {day_value: index for index, day_value in enumerate(included_dates)}
    inside_event_count = 0.0
    outside_event_count = 0.0
    for timestamp, supplied_count in zip(timestamps, supplied_counts):
        day_index = date_indices.get(timestamp.date())
        if day_index is None:
            continue
        increment = 1.0 if supplied_count is None else float(supplied_count)
        if not np.isfinite(increment) or increment < 0:
            raise ValueError("Count values must be finite and non-negative.")
        timestamp_seconds = _time_of_day_seconds(timestamp.time())
        full_slot_index = min(int(timestamp_seconds // resolution_seconds), full_day_counts.shape[1] - 1)
        full_day_counts[day_index, full_slot_index] += increment
        if active_start_seconds <= timestamp_seconds < active_end_seconds:
            active_slot_index = int((timestamp_seconds - active_start_seconds) // resolution_seconds)
            daily_counts[day_index, active_slot_index] += increment
            inside_event_count += increment
        else:
            outside_event_count += increment

    interval_starts = [
        datetime.combine(day_value, active_start) + timedelta(seconds=slot * resolution_seconds)
        for day_value in included_dates
        for slot in range(slots_per_day)
    ]
    active_duration = timedelta(seconds=duration_seconds)
    boundary_metadata = {
        "requested_start_date": requested_start_date.isoformat(),
        "requested_end_date": requested_end_date.isoformat(),
        "actual_start_date": actual_start_date.isoformat(),
        "actual_end_date": actual_end_date.isoformat(),
        "available_start_date": available_start.isoformat(),
        "available_end_date": available_end.isoformat(),
        "is_complete": not (starts_before or ends_after),
        "omitted_boundary_prefix": omitted["prefix"],
        "omitted_boundary_suffix": omitted["suffix"],
        "truncated_prefix_dates": max(0, (actual_start_date - requested_start_date).days),
        "truncated_suffix_dates": max(0, (requested_end_date - actual_end_date).days),
    }
    flat_counts = daily_counts.reshape(-1).tolist()
    return {
        "evaluation_mode": "full_available_range" if horizon is None else "horizon_scoped",
        "active_window": {
            "start": _time_label(active_start),
            "end": active_end_label,
            "duration_seconds": duration_seconds,
            "half_open": True,
        },
        "start_date": datetime.combine(actual_start_date, active_start).isoformat(timespec="seconds"),
        "end_date": (
            datetime.combine(actual_end_date - timedelta(days=1), active_end).isoformat(timespec="seconds")
            if active_end_seconds < 86400
            else datetime.combine(actual_end_date, time.min).isoformat(timespec="seconds")
        ),
        "requested_start_date": datetime.combine(requested_start_date, active_start).isoformat(timespec="seconds"),
        "requested_end_date": datetime.combine(requested_end_date, active_end).isoformat(timespec="seconds") if active_end_seconds < 86400 else datetime.combine(requested_end_date + timedelta(days=1), time.min).isoformat(timespec="seconds"),
        "horizon_window": str(horizon) if horizon is not None else None,
        "horizon_window_days": len(included_dates),
        "evaluation_duration": str(active_duration * len(included_dates)),
        "active_window_duration": str(active_duration),
        "base_resolution": str(resolution),
        "base_resolution_seconds": resolution_seconds,
        "active_slots_per_day": slots_per_day,
        "complete_day_count": len(included_dates),
        "included_dates": [day_value.isoformat() for day_value in included_dates],
        "is_complete": boundary_metadata["is_complete"],
        "boundary_metadata": boundary_metadata,
        "number_of_events": inside_event_count,
        "inside_event_count": inside_event_count,
        "outside_event_count": outside_event_count,
        "number_of_base_intervals": len(flat_counts),
        "interval_starts": interval_starts,
        "counts": flat_counts,
        "daily_counts": daily_counts.tolist(),
        "full_day_observed_event_rate": float(np.mean(full_day_counts)),
        "full_day_zero_window_proportion": float(np.mean(full_day_counts == 0)),
        "outside_event_proportion": (
            outside_event_count / (inside_event_count + outside_event_count)
            if inside_event_count + outside_event_count
            else 0.0
        ),
        "day_reset_policy": "reset_at_active_window_start",
    }


def evaluate_horizon(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]],
    candidate_windows: Sequence[int] | Iterable[int],
    *,
    active_window: Sequence[time | str] | Mapping[str, time | str],
    start_date: datetime | date | str | None = None,
    horizon_window: timedelta | int | float | str | None = None,
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    boundary_policy: str = "error",
    partial_window_policy: str = "error",
    config: WindowSelectionConfig | None = None,
) -> dict[str, Any]:
    """Evaluate candidate widths inside a user-approved daily active window."""

    if config is None:
        config = WindowSelectionConfig()
    if partial_window_policy not in {"error", "discard"}:
        raise ValueError("partial_window_policy must be either 'error' or 'discard'.")
    horizon = extract_active_horizon(
        data,
        active_window=active_window,
        start_date=start_date,
        horizon_window=horizon_window,
        datetime_column=datetime_column,
        count_column=count_column,
        base_resolution=base_resolution,
        boundary_policy=boundary_policy,
    )
    daily_counts = np.asarray(horizon["daily_counts"], dtype=float)
    counts = daily_counts.reshape(-1)
    try:
        suitability = check_data_suitability(
            counts,
            min_event_rate=config.min_event_rate,
            max_zero_window_proportion=config.max_zero_window_proportion,
        )
    except DataSuitabilityError as exc:
        mode = "Full available-range" if horizon["evaluation_mode"] == "full_available_range" else "Horizon-scoped"
        raise DataSuitabilityError(
            f"{mode} evaluation of the approved active window failed suitability screening: {exc}"
        ) from exc

    requested_candidates: list[int] = []
    for candidate in candidate_windows:
        try:
            window_size = int(candidate)
        except (TypeError, ValueError) as exc:
            raise CandidateWindowError(
                f"Candidate micro-window {candidate!r} is not an integer."
            ) from exc
        if isinstance(candidate, bool) or float(candidate) != window_size or window_size <= 0:
            raise CandidateWindowError(
                f"Candidate micro-window {candidate!r} must be a positive integer."
            )
        requested_candidates.append(window_size)

    slots_per_day = int(horizon["active_slots_per_day"])
    active_start, _, _, _ = _coerce_active_window(active_window)
    resolution_seconds = float(horizon["base_resolution_seconds"])
    valid_candidates: list[int] = []
    rejected_candidates: list[dict[str, Any]] = []
    candidate_aggregates: dict[int, np.ndarray] = {}
    candidate_daily_aggregates: dict[int, np.ndarray] = {}
    for candidate in sorted(set(requested_candidates)):
        windows_per_day = slots_per_day // candidate
        total_windows = windows_per_day * int(horizon["complete_day_count"])
        remainder_slots = slots_per_day % candidate
        rejection_reason = None
        if remainder_slots and partial_window_policy == "error":
            rejection_reason = "active_window_not_evenly_divisible"
        elif total_windows < config.min_windows:
            rejection_reason = "insufficient_coverage"
        if rejection_reason is not None:
            rejected_candidates.append(
                {
                    "window_size": candidate,
                    "number_of_windows": total_windows,
                    "complete_windows_per_day": windows_per_day,
                    "required_windows": config.min_windows,
                    "remainder_base_intervals_per_day": remainder_slots,
                    "partial_window_policy": partial_window_policy,
                    "reason": rejection_reason,
                }
            )
            continue
        if windows_per_day == 0:
            rejected_candidates.append(
                {
                    "window_size": candidate,
                    "number_of_windows": 0,
                    "required_windows": config.min_windows,
                    "remainder_base_intervals_per_day": slots_per_day,
                    "reason": "window_exceeds_active_window",
                }
            )
            continue
        aggregated_by_day = [
            day[: windows_per_day * candidate].reshape(windows_per_day, candidate).sum(axis=1)
            for day in daily_counts
        ]
        aggregated = np.concatenate(aggregated_by_day)
        valid_candidates.append(candidate)
        candidate_aggregates[candidate] = aggregated
        candidate_daily_aggregates[candidate] = np.asarray(
            aggregated_by_day, dtype=float
        )

    if not valid_candidates:
        raise CandidateWindowError(
            "No candidate micro-window satisfies daily divisibility and coverage requirements "
            f"for {slots_per_day} active slots per day and min_windows={config.min_windows}."
        )

    candidates: list[dict[str, Any]] = []
    for window_size in valid_candidates:
        aggregated = candidate_aggregates[window_size]
        marginal_fano = compute_fano_factor(aggregated)
        marginal_interval = compute_fano_confidence_interval(
            aggregated,
            confidence_level=config.confidence_level,
        )
        try:
            stratified = compute_stratified_fano_factor(
                candidate_daily_aggregates[window_size],
                confidence_level=config.confidence_level,
            )
        except ValueError as exc:
            rejected_candidates.append(
                {
                    "window_size": window_size,
                    "reason": "stratified_fano_unavailable",
                    "error": str(exc),
                }
            )
            continue
        lower = float(stratified["fano_lower"])
        upper = float(stratified["fano_upper"])
        fano_value = float(stratified["stratified_fano_factor"])
        labels = []
        for index in range(slots_per_day // window_size):
            label_start = datetime.combine(date.min, active_start) + timedelta(
                seconds=index * window_size * resolution_seconds
            )
            label_end = label_start + timedelta(seconds=window_size * resolution_seconds)
            labels.append(_period_label(label_start, label_end))
        candidates.append(
            {
                "window_size": int(window_size),
                "coarse_width": bool(window_size > 1),
                "base_resolution_units": int(window_size),
                "disaggregation_policy": "sum_coarse_slot_from_historical_base_grid"
                if window_size > 1 else "native_base_grid",
                "sampling_period_seconds": window_size * resolution_seconds,
                "number_of_windows": int(len(aggregated)),
                "complete_windows_per_day": slots_per_day // window_size,
                "remainder_base_intervals_per_day": slots_per_day % window_size,
                "time_period_labels": labels,
                "mean_count": float(marginal_fano["mean_count"]),
                "sample_variance": float(marginal_fano["variance"]),
                "variance": float(marginal_fano["variance"]),
                "fano_factor": fano_value,
                "stratified_fano_factor": fano_value,
                "marginal_fano_factor": float(marginal_fano["fano_factor"]),
                "marginal_fano_lower": float(
                    marginal_interval["fano_lower"]
                ),
                "marginal_fano_upper": float(
                    marginal_interval["fano_upper"]
                ),
                "fano_lower": lower,
                "fano_upper": upper,
                "confidence_band_width": upper - lower,
                "confidence_level": config.confidence_level,
                "base_grid_scoring": True,
                "dispersion_direction": str(stratified["dispersion_direction"]),
                "accepted": lower <= fano_value <= upper,
                "degrees_of_freedom": int(stratified["degrees_of_freedom"]),
            }
        )

    retained_candidates, w_selection_method = _retain_fano_screen_candidates(
        candidates,
        max_fano_factor=config.max_fano_factor,
    )
    retained_by_width = {
        int(candidate["window_size"]): candidate for candidate in retained_candidates
    }
    candidates_with_screen = []
    for candidate in candidates:
        candidate = retained_by_width.get(
            int(candidate["window_size"]),
            candidate,
        )
        candidate.setdefault(
            "screen_eligible",
            config.max_fano_factor is None
            or float(candidate["stratified_fano_factor"])
            <= config.max_fano_factor,
        )
        candidate.setdefault("screen_retained", False)
        candidate.setdefault("w_selection_method", None)
        candidates_with_screen.append(candidate)
    candidates = candidates_with_screen
    accepted_candidates = [candidate for candidate in candidates if candidate["accepted"]]
    retained_candidates = [
        candidate for candidate in candidates if candidate["screen_retained"]
    ]
    ranked_candidates = rank_accepted_windows(retained_candidates)
    diagnostics: dict[str, Any] = {"global_non_stationarity_suspected": False}
    if (
        horizon["evaluation_mode"] == "full_available_range"
        and not accepted_candidates
        and any(float(candidate["fano_factor"]) > float(candidate["fano_upper"]) for candidate in candidates)
    ):
        diagnostics = {
            "global_non_stationarity_suspected": True,
            "message": (
                "No full available-range active-period candidate was accepted because dispersion "
                "exceeded the upper bound. Evaluate bounded macro-horizons with the two-stage workflow "
                "to limit regime mixing."
            ),
        }
    return {
        **horizon,
        "observed_event_rate": suitability["observed_event_rate"],
        "zero_window_proportion": suitability["zero_window_proportion"],
        "suitability_status": "suitable",
        "suitability_diagnostics": suitability,
        "min_windows": config.min_windows,
        "confidence_level": config.confidence_level,
        "partial_window_policy": partial_window_policy,
        "requested_candidate_windows": requested_candidates,
        "candidate_windows": candidates,
        "valid_candidate_windows": valid_candidates,
        "rejected_candidate_windows": rejected_candidates,
        "accepted_windows": accepted_candidates,
        "retained_windows": retained_candidates,
        "ranked_accepted_windows": ranked_candidates,
        "selected_window": ranked_candidates[0] if ranked_candidates else None,
        "poisson_compatible_window_found": bool(accepted_candidates),
        "admissible_window_found": bool(retained_candidates),
        "w_selection_method": w_selection_method,
        "max_fano_factor": config.max_fano_factor,
        "diagnostics": diagnostics,
    }


def rank_accepted_windows(
    accepted_windows: Sequence[Mapping[str, Any]] | Iterable[Mapping[str, Any]],
    *,
    prefer_shorter_window: bool = True,
) -> list[dict[str, Any]]:
    """Rank accepted candidates by dispersion, precision, and window-width policy."""

    ranked = [dict(candidate) for candidate in accepted_windows]
    for candidate in ranked:
        missing = {
            key
            for key in (
                "window_size",
                "fano_factor",
                "confidence_band_width",
            )
            if key not in candidate
        }
        if missing:
            raise ValueError(
                "Accepted-window diagnostics are missing required fields: "
                + ", ".join(sorted(missing))
                + "."
            )

    direction = 1 if prefer_shorter_window else -1
    ranked.sort(
        key=lambda candidate: (
            abs(float(candidate["fano_factor"]) - 1.0),
            float(candidate["confidence_band_width"]),
            direction * int(candidate["window_size"]),
        )
    )
    return ranked


def build_arrival_intensity_series(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]],
    *,
    window_size: int,
    active_window: Sequence[time | str] | Mapping[str, time | str],
    start_date: datetime | date | str | None = None,
    horizon_window: timedelta | int | float | str | None = None,
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    boundary_policy: str = "error",
    partial_window_policy: str = "error",
    rate_unit: str = "hour",
) -> dict[str, Any]:
    """Build active-period arrival intensities with a daily reset."""

    if isinstance(window_size, bool) or not isinstance(window_size, (int, np.integer)) or window_size <= 0:
        raise ValueError("window_size must be a positive integer.")
    if partial_window_policy not in {"error", "discard"}:
        raise ValueError("partial_window_policy must be either 'error' or 'discard'.")

    horizon = extract_active_horizon(
        data,
        active_window=active_window,
        start_date=start_date,
        horizon_window=horizon_window,
        datetime_column=datetime_column,
        count_column=count_column,
        base_resolution=base_resolution,
        boundary_policy=boundary_policy,
    )
    slots_per_day = int(horizon["active_slots_per_day"])
    remainder = slots_per_day % int(window_size)
    if remainder and partial_window_policy == "error":
        raise CandidateWindowError(
            f"window_size {window_size} does not divide the active window evenly; "
            f"it leaves {remainder} base-resolution intervals per day."
        )
    windows_per_day = slots_per_day // int(window_size)
    if windows_per_day == 0:
        raise CandidateWindowError("window_size exceeds the approved active window.")

    window_duration_seconds = float(horizon["base_resolution_seconds"]) * int(window_size)
    rate_units = {"second": 1.0, "minute": 60.0, "hour": 3600.0, "day": 86400.0}
    if rate_unit not in rate_units:
        raise ValueError("rate_unit must be one of: second, minute, hour, day.")
    normalizer = window_duration_seconds / rate_units[rate_unit]
    daily_counts = np.asarray(horizon["daily_counts"], dtype=float)
    rows: list[dict[str, Any]] = []
    active_start, _, _, _ = _coerce_active_window(active_window)
    for date_index, day_value in enumerate(horizon["included_dates"]):
        day = date.fromisoformat(day_value)
        complete_counts = daily_counts[date_index, : windows_per_day * int(window_size)].reshape(
            windows_per_day, int(window_size)
        ).sum(axis=1)
        for window_index, count in enumerate(complete_counts):
            start = datetime.combine(day, active_start) + timedelta(
                seconds=window_index * window_duration_seconds
            )
            rows.append(
                {
                    "window_start": start.isoformat(timespec="seconds"),
                    "window_end": (start + timedelta(seconds=window_duration_seconds)).isoformat(timespec="seconds"),
                    "window_midpoint": (start + timedelta(seconds=window_duration_seconds / 2.0)).isoformat(timespec="seconds"),
                    "arrival_intensity": float(count / normalizer),
                    "active_period_label": _period_label(start, start + timedelta(seconds=window_duration_seconds)),
                }
            )
    return {
        "evaluation_mode": horizon["evaluation_mode"],
        "start_date": horizon["start_date"],
        "end_date": horizon["end_date"],
        "active_window": horizon["active_window"],
        "window_size": int(window_size),
        "base_resolution": horizon["base_resolution"],
        "sampling_period_seconds": window_duration_seconds,
        "sampling_period": str(timedelta(seconds=window_duration_seconds)),
        "intensity_unit": f"arrivals per {rate_unit}",
        "number_of_complete_windows": len(rows),
        "complete_windows_per_day": windows_per_day,
        "remainder_base_intervals": remainder * int(horizon["complete_day_count"]),
        "remainder_base_intervals_per_day": remainder,
        "partial_window_policy": partial_window_policy,
        "outside_event_count": horizon["outside_event_count"],
        "outside_event_proportion": horizon["outside_event_proportion"],
        "boundary_metadata": horizon["boundary_metadata"],
        "omitted_prefix": horizon["boundary_metadata"]["omitted_boundary_prefix"],
        "omitted_suffix": horizon["boundary_metadata"]["omitted_boundary_suffix"],
        "day_reset_policy": horizon["day_reset_policy"],
        "rollover_policy": "next_row_starts_at_next_day_active_window",
        "macro_horizon_window": horizon["horizon_window"],
        "rows": rows,
        "columns": ["window_midpoint", "arrival_intensity"],
    }


def save_tseda_arrival_intensity_series(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]],
    *,
    window_size: int,
    active_window: Sequence[time | str] | Mapping[str, time | str],
    output_path: str | Path,
    start_date: datetime | date | str | None = None,
    horizon_window: timedelta | int | float | str | None = None,
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    boundary_policy: str = "error",
    partial_window_policy: str = "error",
    rate_unit: str = "hour",
) -> dict[str, Any]:
    """Save one selected-window intensity trajectory as a TSEDA two-column CSV."""

    summary = build_arrival_intensity_series(
        data,
        window_size=window_size,
        active_window=active_window,
        start_date=start_date,
        horizon_window=horizon_window,
        datetime_column=datetime_column,
        count_column=count_column,
        base_resolution=base_resolution,
        boundary_policy=boundary_policy,
        partial_window_policy=partial_window_policy,
        rate_unit=rate_unit,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["window_midpoint", "arrival_intensity"])
        for row in summary["rows"]:
            writer.writerow([row["window_midpoint"], row["arrival_intensity"]])
    return {
        **summary,
        "output_file": str(destination),
        "timestamp_coordinate": "window_midpoint",
        "columns": ["window_midpoint", "arrival_intensity"],
        "number_of_exported_rows": len(summary["rows"]),
    }


def plot_arrival_intensity(
    intensity_series: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
    show: bool = False,
) -> Any:
    """Plot a chronological arrival-intensity series and optionally save it."""

    if isinstance(intensity_series, Mapping):
        raw_rows = intensity_series.get("rows")
        if raw_rows is None:
            raise ValueError("The intensity-series mapping must contain a 'rows' field.")
        intensity_unit = intensity_series.get("intensity_unit", "arrivals per time unit")
        rows = list(raw_rows)
    else:
        rows = list(intensity_series)
        intensity_unit = "arrivals per time unit"
    if not rows:
        raise ValueError("The arrival-intensity series is empty.")
    try:
        time_coordinate = (
            "window_midpoint"
            if "window_midpoint" in rows[0]
            else "window_start"
        )
        window_starts = [
            datetime.fromisoformat(str(row[time_coordinate])) for row in rows
        ]
        intensities = [float(row["arrival_intensity"]) for row in rows]
    except KeyError as exc:
        raise ValueError(
            "Each intensity row must contain window_start/window_midpoint and arrival_intensity."
        ) from exc

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plot_arrival_intensity requires matplotlib; install the project dev dependencies."
        ) from exc

    figure, axis = plt.subplots(figsize=(12, 4.5))
    segment_starts: list[datetime] = []
    segment_intensities: list[float] = []
    previous_date: date | None = None
    for sample_time, sample_intensity in zip(window_starts, intensities):
        if previous_date is not None and sample_time.date() != previous_date:
            axis.plot(segment_starts, segment_intensities, marker="o", linewidth=1.5, markersize=3)
            segment_starts = []
            segment_intensities = []
        segment_starts.append(sample_time)
        segment_intensities.append(sample_intensity)
        previous_date = sample_time.date()
    if segment_starts:
        axis.plot(segment_starts, segment_intensities, marker="o", linewidth=1.5, markersize=3)
    axis.set_title(title or "Arrival Intensity Variation Over Time")
    axis.set_xlabel(
        "Window midpoint" if time_coordinate == "window_midpoint" else "Window start"
    )
    axis.set_ylabel(str(intensity_unit))
    axis.grid(alpha=0.25)
    figure.autofmt_xdate()
    figure.tight_layout()

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    return figure


def plot_scale_dispersion(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]] | None = None,
    *,
    daily_counts: Sequence[Sequence[float] | np.ndarray] | np.ndarray | None = None,
    candidate_windows: Sequence[int] | Iterable[int] | None = None,
    model_result: Mapping[str, Any] | None = None,
    model_results: Sequence[Mapping[str, Any]] | np.ndarray | None = None,
    active_window: Sequence[time | str] | Mapping[str, time | str] | None = None,
    start_date: datetime | date | str | None = None,
    horizon_window: timedelta | int | float | str | None = None,
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    confidence_level: float = 0.90,
    output_path: str | Path | None = None,
    title: str | None = None,
    show: bool = False,
) -> Any:
    """Plot fitted model scale against held-out Pearson dispersion.

    The horizontal scale is the fitted conditional mean count. The vertical scale
    is the held-out Pearson dispersion estimate, ``phi_P``. The horizontal
    reference line is ``phi_P = 1`` under equidispersion.

    Supply one or more fit results, timestamp data plus candidate windows, or
    already aggregated daily counts plus candidate windows.
    """

    if model_result is not None and model_results is not None:
        raise ValueError("Supply model_result or model_results, not both.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1.")

    widths: list[int] = []
    if candidate_windows is not None:
        for candidate in candidate_windows:
            try:
                width = int(candidate)
            except (TypeError, ValueError) as exc:
                raise ValueError("candidate_windows must contain positive integers.") from exc
            if isinstance(candidate, bool) or float(candidate) != width or width <= 0:
                raise ValueError("candidate_windows must contain positive integers.")
            widths.append(width)
        widths = sorted(set(widths))
    if candidate_windows is not None and not widths:
        raise ValueError("candidate_windows must contain at least one positive width.")

    matrices: dict[int, np.ndarray] = {}
    window_identity: dict[str, Any] = {}
    model_points: list[dict[str, Any]] = []

    supplied_models = []
    if model_result is not None:
        supplied_models = [model_result]
    elif model_results is not None:
        supplied_models = list(model_results)

    if supplied_models:
        for result_index, supplied in enumerate(supplied_models):
            result = supplied.get("model_result", supplied)
            diagnostics = result.get("diagnostics", {})
            pearson_dispersion = diagnostics.get("pearson_dispersion")
            if pearson_dispersion is None:
                pearson_dispersion = result.get("variance_report", {}).get("pearson_dispersion")
            if pearson_dispersion is None:
                continue
            fitted_means = np.asarray(result.get("fitted_means", []), dtype=float)
            conditional_mean = result.get("conditional_mean", {})
            fitted_summary = conditional_mean.get("fitted_mean_summary", {})
            scale = (
                float(fitted_summary["mean"])
                if "mean" in fitted_summary
                else float(np.mean(fitted_means)) if fitted_means.size else 0.0
            )
            width = result.get("window_size")
            if width is None:
                width = result.get("variance_report", {}).get("window_identity", {}).get("micro_window")
            model_points.append({
                "index": result_index,
                "window_size": None if width is None else int(width),
                "scale": scale,
                "pearson_dispersion": float(pearson_dispersion),
                "lower": diagnostics.get("pearson_dispersion_lower"),
                "upper": diagnostics.get("pearson_dispersion_upper"),
                "model_family": result.get("model_family"),
            })
    elif data is not None:
        if active_window is None:
            raise ValueError("active_window is required when data is supplied.")
        evaluation = evaluate_horizon(
            data,
            widths,
            active_window=active_window,
            start_date=start_date,
            horizon_window=horizon_window,
            datetime_column=datetime_column,
            count_column=count_column,
            base_resolution=base_resolution,
        )
        window_identity = {
            "start_date": evaluation["start_date"],
            "end_date": evaluation["end_date"],
            "active_window": evaluation["active_window"],
            "base_resolution": evaluation["base_resolution"],
        }
        base_matrix = np.asarray(evaluation["daily_counts"], dtype=float)
        for width in widths:
            slots_per_day = base_matrix.shape[1]
            if slots_per_day % width:
                continue
            windows_per_day = slots_per_day // width
            matrices[width] = np.asarray([
                np.asarray(day_counts, dtype=float)[:windows_per_day * width]
                .reshape(windows_per_day, width)
                .sum(axis=1)
                for day_counts in base_matrix
            ])
    else:
        if daily_counts is None:
            raise ValueError("Provide either data or daily_counts.")
        base_matrix = np.asarray(daily_counts, dtype=float)
        if base_matrix.ndim != 2:
            raise ValueError("daily_counts must be a two-dimensional day-by-slot array.")
        if base_matrix.shape[0] < 2:
            raise ValueError("At least two complete days are required.")
        if np.any(~np.isfinite(base_matrix)) or np.any(base_matrix < 0):
            raise ValueError("daily_counts must contain finite non-negative values.")
        for width in widths:
            slots_per_day = base_matrix.shape[1]
            if slots_per_day % width:
                continue
            windows_per_day = slots_per_day // width
            matrices[width] = np.asarray([
                np.asarray(day_counts, dtype=float)[:windows_per_day * width]
                .reshape(windows_per_day, width)
                .sum(axis=1)
                for day_counts in base_matrix
            ])

    if not supplied_models:
        if daily_counts is not None and data is None:
            pass
        if not matrices:
            raise CandidateWindowError(
                "No candidate micro-window divides the active-period base grid evenly."
            )
        for width, matrix in matrices.items():
            fitted = fit_window_count_model(
                matrix,
                window_size=1,
            )
            if fitted.get("status") != "recommended":
                continue
            diagnostics = fitted.get("diagnostics", {})
            pearson_dispersion = diagnostics.get("pearson_dispersion")
            fitted_means = np.asarray(fitted.get("fitted_means", []), dtype=float)
            if pearson_dispersion is not None:
                model_points.append({
                    "index": len(model_points),
                    "window_size": width,
                    "scale": float(np.mean(fitted_means)) if fitted_means.size else 0.0,
                    "pearson_dispersion": float(pearson_dispersion),
                    "lower": diagnostics.get("pearson_dispersion_lower"),
                    "upper": diagnostics.get("pearson_dispersion_upper"),
                    "model_family": fitted.get("model_family"),
                })

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plot_scale_dispersion requires matplotlib; install the project dev dependencies."
        ) from exc

    if not model_points:
        raise ValueError("No model-estimated Pearson dispersion values are available.")

    figure, axis = plt.subplots(figsize=(8.5, 6.5))
    palette = plt.colormaps["tab10"]
    confidence_bounds: list[float] = []

    for point in model_points:
        width = point["window_size"]
        label = f"W={width}" if width is not None else str(point["model_family"] or "fit")
        axis.scatter(
            point["scale"],
            point["pearson_dispersion"],
            s=52,
            alpha=0.85,
            color=palette(point["index"] % 10),
            label=label,
        )
        if point["lower"] is not None:
            confidence_bounds.append(float(point["lower"]))
        if point["upper"] is not None:
            confidence_bounds.append(float(point["upper"]))

    dispersion_values = [float(point["pearson_dispersion"]) for point in model_points]
    dispersion_bounds = dispersion_values + confidence_bounds
    axis.axhline(1.0, linestyle="--", linewidth=1.5, color="0.25", label="Equidispersion: phi_P=1")

    if confidence_bounds:
        lower = min(confidence_bounds)
        upper = max(confidence_bounds)
        axis.axhspan(lower, upper, color="0.75", alpha=0.18, label="Pearson dispersion confidence band")

    axis.set_title(title or "Model Scale-Dispersion Plot")
    axis.set_xlabel("Fitted conditional mean count (model scale)")
    axis.set_ylabel("Held-out Pearson dispersion (phi_P)")
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=160, bbox_inches="tight")

    if show:
        plt.show()

    figure._count_ts_window_selector_scale_dispersion = {
        "candidate_windows": widths,
        "confidence_level": confidence_level,
        "identity": window_identity,
        "model_points": model_points,
        "dispersion_statistic": "held_out_pearson_phi_P",
        "scale_statistic": "fitted_conditional_mean",
    }
    return figure


def sample_predictive_trajectories(
    conditional_means: Sequence[float] | np.ndarray,
    *,
    model_family: str = "poisson",
    alpha: float | None = None,
    gp_latent_variances: Sequence[float] | np.ndarray | None = None,
    gp1_conditional_variance_factor: float | None = None,
    n_trajectories: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Sample next-period count trajectories from a fitted conditional-mean law."""

    means = np.asarray(conditional_means, dtype=float).reshape(-1)
    if means.size == 0:
        raise ValueError("conditional_means must not be empty.")
    if np.any(~np.isfinite(means)) or np.any(means < 0):
        raise ValueError("conditional_means must contain finite non-negative values.")
    if n_trajectories <= 0:
        raise ValueError("n_trajectories must be positive.")
    if model_family not in {"poisson", "negative_binomial", "generalized_poisson"}:
        raise ValueError("model_family must be poisson, negative_binomial, or generalized_poisson.")

    rng = np.random.default_rng(seed)
    latent_means = means.copy()
    if gp_latent_variances is not None:
        latent_variances = np.asarray(gp_latent_variances, dtype=float).reshape(-1)
        if latent_variances.size != means.size:
            raise ValueError("gp_latent_variances must contain one value per conditional mean.")
        if np.any(~np.isfinite(latent_variances)) or np.any(latent_variances < 0):
            raise ValueError("gp_latent_variances must be finite and non-negative.")

    trajectories = np.empty((n_trajectories, means.size), dtype=int)
    for trajectory_index in range(n_trajectories):
        if gp_latent_variances is not None:
            latent_means = np.exp(
                np.log(np.maximum(means, np.finfo(float).eps))
                + rng.normal(0.0, np.sqrt(np.maximum(latent_variances, 0.0)))
            )
        if model_family == "poisson":
            trajectories[trajectory_index] = rng.poisson(latent_means)
        elif model_family == "negative_binomial":
            if alpha is None or not np.isfinite(alpha) or alpha < 0:
                raise ValueError("alpha must be finite and non-negative for negative_binomial sampling.")
            if alpha == 0:
                trajectories[trajectory_index] = rng.poisson(latent_means)
            else:
                size = 1.0 / alpha
                probability = size / (size + np.maximum(latent_means, np.finfo(float).eps))
                trajectories[trajectory_index] = rng.negative_binomial(size, probability)
        else:
            factor = gp1_conditional_variance_factor
            if factor is None:
                factor = 1.0
            if not np.isfinite(factor) or factor <= 0:
                raise ValueError("gp1_conditional_variance_factor must be positive and finite.")
            # Operational mean-preserving underdispersed approximation for GP1 routing.
            if factor >= 1.0:
                trajectories[trajectory_index] = rng.poisson(latent_means)
            else:
                scaled = latent_means / factor
                poisson_base = rng.poisson(scaled)
                keep_probability = factor
                trajectories[trajectory_index] = rng.binomial(poisson_base, keep_probability)
    return trajectories


def compute_energy_score(
    trajectories: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
    observations: Sequence[float] | np.ndarray,
    *,
    seed: int = 0,
) -> dict[str, float]:
    """Compute the multivariate Energy Score for full discrete trajectories."""

    forecast = np.asarray(trajectories, dtype=float)
    realized = np.asarray(observations, dtype=float).reshape(-1)
    if forecast.ndim != 2:
        raise ValueError("trajectories must be a two-dimensional trajectory array.")
    if forecast.shape[1] != realized.size:
        raise ValueError("Each trajectory must contain one value per observation.")
    if forecast.shape[0] < 2:
        raise ValueError("At least two forecast trajectories are required.")

    rng = np.random.default_rng(seed)
    second = forecast[rng.integers(0, forecast.shape[0], size=forecast.shape[0])]
    forecast_distance = np.linalg.norm(forecast - realized, axis=1)
    independent_distance = np.linalg.norm(forecast - second, axis=1)
    energy = float(np.mean(forecast_distance) - 0.5 * np.mean(independent_distance))
    return {"energy_score": energy}


def compute_randomized_pit(
    observations: Sequence[float] | np.ndarray,
    predictive_cdf: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
    predictive_cdf_left: Sequence[Sequence[float] | np.ndarray] | np.ndarray | None = None,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute randomized PIT values for discrete predictive distributions."""

    realized = np.asarray(observations, dtype=float).reshape(-1)
    cdf = np.asarray(predictive_cdf, dtype=float)
    if cdf.shape[0] != realized.size:
        raise ValueError("predictive_cdf must contain one CDF row per observation.")
    if predictive_cdf_left is None:
        left = np.column_stack([np.zeros(cdf.shape[0]), cdf[:, :-1]]) if cdf.ndim == 2 else cdf * 0.0
    else:
        left = np.asarray(predictive_cdf_left, dtype=float)
    if left.shape != cdf.shape:
        raise ValueError("predictive CDF and left-CDF arrays must have the same shape.")

    y_indices = np.asarray(realized, dtype=int)
    if np.any(y_indices < 0) or np.any(y_indices >= cdf.shape[1]):
        raise ValueError("An observation is outside the supplied predictive CDF support.")
    rng = np.random.default_rng(seed)
    upper = cdf[np.arange(realized.size), y_indices]
    lower = left[np.arange(realized.size), y_indices]
    pit = lower + rng.random(realized.size) * (upper - lower)
    uniformity = float(np.max(np.abs(np.mean(pit) - 0.5)))
    return {
        "pit_values": pit.tolist(),
        "mean_pit": float(np.mean(pit)),
        "uniformity_distance_from_half": uniformity,
    }


def compute_cumulative_diagnostics(
    trajectories: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
    observations: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Summarize cumulative intra-day mean, variance, and realized totals."""

    forecast = np.asarray(trajectories, dtype=float)
    realized = np.asarray(observations, dtype=float).reshape(-1)
    if forecast.ndim != 2 or forecast.shape[1] != realized.size:
        raise ValueError("trajectories must be a 2-D array matching observations.")
    forecast_cumulative = np.cumsum(forecast, axis=1)
    realized_cumulative = np.cumsum(realized)
    cumulative_mean = np.mean(forecast_cumulative, axis=0)
    cumulative_variance = np.var(forecast_cumulative, axis=0, ddof=1) if forecast.shape[0] > 1 else np.zeros(forecast.shape[1])
    cumulative_error = realized_cumulative - cumulative_mean
    return {
        "checkpoints": list(range(1, realized.size + 1)),
        "observed_cumulative": realized_cumulative.tolist(),
        "predictive_cumulative_mean": cumulative_mean.tolist(),
        "predictive_cumulative_variance": cumulative_variance.tolist(),
        "cumulative_error": cumulative_error.tolist(),
        "cumulative_mse": float(np.mean(np.square(cumulative_error))),
    }


def evaluate_prequential_forecasts(
    observations: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
    trajectory_forecasts: Sequence[Sequence[Sequence[float] | np.ndarray] | np.ndarray] | np.ndarray,
) -> dict[str, Any]:
    """Evaluate rolling full-day trajectories against complete realized days."""

    realized = np.asarray(observations, dtype=float)
    trajectories = np.asarray(trajectory_forecasts, dtype=float)
    if realized.ndim != 2:
        raise ValueError("observations must be a two-dimensional day-by-slot array.")
    if trajectories.ndim != 3:
        raise ValueError("trajectory_forecasts must be a three-dimensional replicate-by-day-by-slot array.")
    if trajectories.shape[1:] != realized.shape:
        raise ValueError("trajectory_forecasts must have shape (replicates, days, slots).")

    daily_energy_scores = []
    cumulative_observed = np.cumsum(realized, axis=1)
    cumulative_means = np.cumsum(np.mean(trajectories, axis=0), axis=1)
    cumulative_variance = np.var(
        np.cumsum(trajectories, axis=2),
        axis=0,
        ddof=1,
    ) if trajectories.shape[0] > 1 else np.zeros_like(realized)
    for day_index in range(realized.shape[0]):
        daily_energy_scores.append(compute_energy_score(
            trajectories[:, day_index, :],
            realized[day_index, :],
        )["energy_score"])

    forecast_means = np.mean(trajectories, axis=0)
    residual = realized - forecast_means
    cumulative_error = cumulative_observed - cumulative_means
    return {
        "number_of_forecast_days": int(realized.shape[0]),
        "number_of_slots_per_day": int(realized.shape[1]),
        "number_of_trajectory_replicates": int(trajectories.shape[0]),
        "daily_energy_scores": daily_energy_scores,
        "mean_energy_score": float(np.mean(daily_energy_scores)),
        "forecast_means": forecast_means.tolist(),
        "bucket_residual_mse": np.mean(np.square(residual), axis=0).tolist(),
        "bucket_systematic_bias": np.mean(residual, axis=0).tolist(),
        "observed_cumulative": cumulative_observed.tolist(),
        "forecast_cumulative_mean": cumulative_means.tolist(),
        "forecast_cumulative_variance": cumulative_variance.tolist(),
        "cumulative_error": cumulative_error.tolist(),
        "cumulative_mse": np.mean(np.square(cumulative_error), axis=0).tolist(),
    }


def report_bias_variance_ledger(
    observations: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
    fitted_means: Sequence[Sequence[float] | np.ndarray] | np.ndarray,
    gp_variances: Sequence[Sequence[float] | np.ndarray] | np.ndarray | None = None,
    count_variances: Sequence[Sequence[float] | np.ndarray] | np.ndarray | None = None,
    within_day_variances: Sequence[Sequence[float] | np.ndarray] | np.ndarray | None = None,
    between_days_variances: Sequence[Sequence[float] | np.ndarray] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Build bucket-level MSE, bias, within-day, and between-days diagnostics."""

    realized = np.asarray(observations, dtype=float)
    means = np.asarray(fitted_means, dtype=float)
    if realized.shape != means.shape:
        raise ValueError("observations and fitted_means must have matching shapes.")
    residual = realized - means
    mse = np.mean(np.square(residual), axis=0)
    bias_squared = np.square(np.mean(residual, axis=0))

    gp = np.asarray(gp_variances, dtype=float) if gp_variances is not None else np.zeros_like(means)
    count = np.asarray(count_variances, dtype=float) if count_variances is not None else np.zeros_like(means)
    if gp.shape != means.shape or count.shape != means.shape:
        raise ValueError("gp_variances and count_variances must match fitted_means.")
    if np.any(~np.isfinite(gp)) or np.any(gp < 0):
        raise ValueError("gp_variances must contain finite non-negative values.")
    if np.any(~np.isfinite(count)) or np.any(count < 0):
        raise ValueError("count_variances must contain finite non-negative values.")

    if within_day_variances is None:
        within_day = gp + count
    else:
        within_day = np.asarray(within_day_variances, dtype=float)
    if within_day.shape != means.shape:
        raise ValueError("within_day_variances must match fitted_means.")
    if np.any(~np.isfinite(within_day)) or np.any(within_day < 0):
        raise ValueError("within_day_variances must contain finite non-negative values.")

    if between_days_variances is None:
        between_days = np.zeros_like(means)
        if means.shape[0] > 1:
            between_days = np.broadcast_to(
                np.var(means, axis=0, ddof=1)[np.newaxis, :],
                means.shape,
            ).copy()
    else:
        between_days = np.asarray(between_days_variances, dtype=float)
    if between_days.shape != means.shape:
        raise ValueError("between_days_variances must match fitted_means.")
    if np.any(~np.isfinite(between_days)) or np.any(between_days < 0):
        raise ValueError("between_days_variances must contain finite non-negative values.")

    within_day_mean = np.mean(within_day, axis=0)
    between_days_mean = np.mean(between_days, axis=0)
    empirical_residual_variance = np.maximum(mse - bias_squared, 0.0)
    modeled_predictive_variance = within_day_mean + between_days_mean
    accounted_mse = bias_squared + modeled_predictive_variance
    variance_ratio = np.divide(
        mse,
        accounted_mse,
        out=np.zeros_like(mse),
        where=accounted_mse > 0,
    )
    within_to_between_ratio = np.divide(
        within_day_mean,
        between_days_mean,
        out=np.zeros_like(within_day_mean),
        where=between_days_mean > 0,
    )
    between_to_within_ratio = np.divide(
        between_days_mean,
        within_day_mean,
        out=np.zeros_like(between_days_mean),
        where=within_day_mean > 0,
    )
    bias_share = np.divide(bias_squared, mse, out=np.zeros_like(mse), where=mse > 0)
    return {
        "bucket_mse": mse.tolist(),
        "bias_squared": bias_squared.tolist(),
        "within_day_variance": within_day_mean.tolist(),
        "between_days_variance": between_days_mean.tolist(),
        "variance_model": "within_day_and_between_days",
        "variance_interpretation": "within-day is conditionally stochastic and latent-uncertainty variance; between-days is fitted mean variation across operating days",
        "gp_variance": np.mean(gp, axis=0).tolist(),
        "count_variance": np.mean(count, axis=0).tolist(),
        "empirical_residual_variance": empirical_residual_variance.tolist(),
        "modeled_predictive_variance": modeled_predictive_variance.tolist(),
        "accounted_variance": modeled_predictive_variance.tolist(),
        "accounted_mse": accounted_mse.tolist(),
        "variance_accounting_ratio": variance_ratio.tolist(),
        "bias_share": bias_share.tolist(),
        "compression_to_estimation_ratio": within_to_between_ratio.tolist(),
        "within_day_to_between_days_ratio": within_to_between_ratio.tolist(),
        "between_days_to_within_day_ratio": between_to_within_ratio.tolist(),
    }


def export_fit_artifacts(
    fit_result: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export stable row-level fit observations and residual diagnostics."""

    if isinstance(fit_result, Mapping):
        fit_results = [fit_result]
    else:
        fit_results = list(fit_result)
    rows: list[dict[str, Any]] = []
    for increment_index, result in enumerate(fit_results):
        counts = list(result.get("counts", []))
        fitted_means = list(result.get("fitted_means", []))
        latent_std = list(result.get("fitted_log_standard_deviation", []))
        for row_index, (count, fitted_mean) in enumerate(zip(counts, fitted_means)):
            residual = float(count) - float(fitted_mean)
            pearson = residual / np.sqrt(max(float(fitted_mean), np.finfo(float).eps))
            rows.append({
                "increment_index": increment_index,
                "observation_index": row_index,
                "observation_id": result.get("validation_observation_ids", [None])[row_index]
                if row_index < len(result.get("validation_observation_ids", [])) else None,
                "count": float(count),
                "fitted_mean": float(fitted_mean),
                "residual": residual,
                "pearson_residual": float(pearson),
                "fitted_log_standard_deviation": float(latent_std[row_index]) if row_index < len(latent_std) else None,
                "markov_order": result.get("markov_order"),
                "model_family": result.get("model_family"),
                "dispersion_family": result.get("dispersion_family", result.get("model_family")),
            })

    report = {
        "rows": rows,
        "number_of_rows": len(rows),
    }
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="") as handle:
            fieldnames = list(rows[0].keys()) if rows else [
                "increment_index", "observation_index", "observation_id", "count",
                "fitted_mean", "residual", "pearson_residual",
                "fitted_log_standard_deviation", "markov_order",
                "model_family", "dispersion_family",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        report["output_file"] = str(destination)
    return report


def tune_horizon_windows(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]],
    candidate_horizons: Sequence[timedelta | int | float | str],
    candidate_windows: Sequence[int] | Iterable[int],
    *,
    active_window: Sequence[time | str] | Mapping[str, time | str],
    step_size: timedelta | int | float | str = "1d",
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    boundary_policy: str = "error",
    partial_window_policy: str = "error",
    config: WindowSelectionConfig | None = None,
) -> list[dict[str, Any]]:
    """Compare calendar-day macro-horizons within one approved active window."""

    if config is None:
        config = WindowSelectionConfig()
    if boundary_policy not in {"error", "truncate"}:
        raise ValueError("boundary_policy must be either 'error' or 'truncate'.")
    timestamps, values = _load_temporal_records(
        data,
        datetime_column=datetime_column,
        count_column=count_column,
    )
    records = [
        (
            timestamp
            if count_column is None
            else {datetime_column: timestamp, count_column: value}
        )
        for timestamp, value in zip(timestamps, values)
    ]
    candidate_micro_windows = list(candidate_windows)
    available_start, available_last, _ = _find_full_day_bounds(timestamps)
    available_end = available_last + timedelta(days=1)
    step = _coerce_duration(step_size, parameter="step_size", numeric_unit="days")
    step_days = step.total_seconds() / 86400.0
    if not step_days.is_integer():
        raise ValueError("step_size must contain a whole number of calendar days.")
    summaries: list[dict[str, Any]] = []

    for raw_horizon in candidate_horizons:
        horizon = _coerce_duration(
            raw_horizon,
            parameter="candidate_horizon",
            numeric_unit="days",
        )
        horizon_days = horizon.total_seconds() / 86400.0
        if not horizon_days.is_integer():
            raise ValueError("candidate_horizon must contain a whole number of calendar days.")
        start = available_start
        attempted = 0
        suitability_valid = 0
        suitability_failed = 0
        coverage_failed = 0
        accepted_horizons = 0
        confidence_widths: list[float] = []
        dispersion_deviations: list[float] = []
        accepted_results: list[dict[str, Any]] = []

        while datetime.combine(start, time.min) + horizon <= datetime.combine(available_end, time.min):
            attempted += 1
            try:
                result = evaluate_horizon(
                    records,
                    candidate_micro_windows,
                    active_window=active_window,
                    start_date=start,
                    horizon_window=horizon,
                    datetime_column=datetime_column,
                    count_column=count_column,
                    base_resolution=base_resolution,
                    boundary_policy=boundary_policy,
                    partial_window_policy=partial_window_policy,
                    config=config,
                )
            except DataSuitabilityError:
                suitability_failed += 1
            except CandidateWindowError:
                suitability_valid += 1
                coverage_failed += 1
            else:
                suitability_valid += 1
                if result["poisson_compatible_window_found"]:
                    accepted_horizons += 1
                    accepted_results.append(result)
                for candidate in result["candidate_windows"]:
                    confidence_widths.append(float(candidate["confidence_band_width"]))
                    dispersion_deviations.append(abs(float(candidate["fano_factor"]) - 1.0))
            start += step

        summaries.append(
            {
                "horizon_window": str(horizon),
                "horizon_window_days": horizon_days,
                "active_window": _active_window_mapping(active_window),
                "step_size": str(step),
                "step_size_days": step_days,
                "attempted_horizons": attempted,
                "suitability_valid_horizons": suitability_valid,
                "suitability_failed_horizons": suitability_failed,
                "candidate_coverage_failed_horizons": coverage_failed,
                "accepted_horizons": accepted_horizons,
                "poisson_acceptance_rate": (
                    accepted_horizons / suitability_valid if suitability_valid else None
                ),
                "suitability_valid_horizon_proportion": (
                    suitability_valid / attempted if attempted else None
                ),
                "mean_confidence_band_width": (
                    float(np.mean(confidence_widths)) if confidence_widths else None
                ),
                "median_dispersion_deviation": (
                    float(np.median(dispersion_deviations))
                    if dispersion_deviations
                    else None
                ),
                "accepted_results": accepted_results,
                "diagnostics": {
                    "zero_suitability_valid_horizons": suitability_valid == 0,
                    "attempted_but_invalid": attempted == 0,
                },
            }
        )

    return summaries


def recommend_optimal_horizon(
    comparison_table: Sequence[Mapping[str, Any]] | Iterable[Mapping[str, Any]],
    *,
    config: HorizonRecommendationConfig | None = None,
) -> dict[str, Any]:
    """Apply an explicit deterministic rule to a horizon tuning comparison table."""

    if config is None:
        config = HorizonRecommendationConfig()
    candidates = [dict(candidate) for candidate in comparison_table]
    audit: list[dict[str, Any]] = []
    qualified: list[tuple[dict[str, Any], dict[str, Any], float]] = []

    for candidate in candidates:
        acceptance_rate = candidate.get("poisson_acceptance_rate")
        valid_proportion = candidate.get("suitability_valid_horizon_proportion")
        valid_count = candidate.get("suitability_valid_horizons")
        try:
            horizon_days = float(candidate["horizon_window_days"])
        except (KeyError, TypeError, ValueError):
            try:
                horizon_days = (
                    _coerce_duration(
                        candidate["horizon_window"],
                        parameter="horizon_window",
                        numeric_unit="days",
                    ).total_seconds()
                    / 86400.0
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Each comparison row must provide horizon_window_days or a valid horizon_window."
                ) from exc

        failures: list[dict[str, Any]] = []
        if acceptance_rate is None:
            failures.append(
                {
                    "gate": "poisson_acceptance_rate_available",
                    "observed": None,
                    "required": "not null",
                }
            )
        elif acceptance_rate < config.min_poisson_acceptance_rate:
            failures.append(
                {
                    "gate": "min_poisson_acceptance_rate",
                    "observed": acceptance_rate,
                    "required": config.min_poisson_acceptance_rate,
                }
            )
        if valid_proportion is None or valid_proportion < config.min_valid_horizon_proportion:
            failures.append(
                {
                    "gate": "min_valid_horizon_proportion",
                    "observed": valid_proportion,
                    "required": config.min_valid_horizon_proportion,
                }
            )
        if valid_count is None or valid_count < config.min_valid_horizons:
            failures.append(
                {
                    "gate": "min_valid_horizons",
                    "observed": valid_count,
                    "required": config.min_valid_horizons,
                }
            )

        audit_entry = {
            "horizon_window": candidate.get("horizon_window"),
            "horizon_window_days": horizon_days,
            "outcome": "rejected" if failures else "qualified",
            "stage": "reliability_gate" if failures else None,
            "failures": failures,
            "metrics": {
                "poisson_acceptance_rate": acceptance_rate,
                "suitability_valid_horizon_proportion": valid_proportion,
                "suitability_valid_horizons": valid_count,
                "median_dispersion_deviation": candidate.get(
                    "median_dispersion_deviation"
                ),
                "mean_confidence_band_width": candidate.get(
                    "mean_confidence_band_width"
                ),
            },
        }
        audit.append(audit_entry)
        if not failures:
            qualified.append((candidate, audit_entry, horizon_days))

    if not qualified:
        return {
            "recommended_horizon": None,
            "rule_config": asdict(config),
            "selected_metrics": None,
            "selected_block": None,
            "recommended_start_date": None,
            "recommended_end_date": None,
            "candidate_audit": audit,
            "diagnostics": {
                "status": "no_reliable_candidate",
                "message": "No candidate passed the coverage and sample-size gate.",
            },
        }

    maximum_acceptance = max(
        float(candidate["poisson_acceptance_rate"])
        for candidate, _, _ in qualified
    )
    acceptance_floor = maximum_acceptance - config.acceptance_rate_tolerance
    retained: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for candidate, audit_entry, horizon_days in qualified:
        acceptance_rate = float(candidate["poisson_acceptance_rate"])
        if acceptance_rate < acceptance_floor:
            audit_entry.update(
                {
                    "outcome": "rejected",
                    "stage": "acceptance_rate_filter",
                    "failures": [
                        {
                            "gate": "acceptance_rate_tolerance",
                            "observed": acceptance_rate,
                            "required": acceptance_floor,
                            "maximum_observed": maximum_acceptance,
                            "tolerance": config.acceptance_rate_tolerance,
                        }
                    ],
                }
            )
        else:
            retained.append((candidate, audit_entry, horizon_days))

    rankable: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for candidate, audit_entry, horizon_days in retained:
        dispersion = candidate.get("median_dispersion_deviation")
        width = candidate.get("mean_confidence_band_width")
        missing_metrics = [
            name
            for name, value in (
                ("median_dispersion_deviation", dispersion),
                ("mean_confidence_band_width", width),
            )
            if value is None
        ]
        if missing_metrics:
            audit_entry.update(
                {
                    "outcome": "rejected",
                    "stage": "dispersion_precision_tie_break",
                    "failures": [
                        {
                            "gate": "tie_break_metrics_available",
                            "observed": missing_metrics,
                            "required": "not null",
                        }
                    ],
                }
            )
        else:
            rankable.append((candidate, audit_entry, horizon_days))

    if not rankable:
        return {
            "recommended_horizon": None,
            "rule_config": asdict(config),
            "selected_metrics": None,
            "selected_block": None,
            "recommended_start_date": None,
            "recommended_end_date": None,
            "candidate_audit": audit,
            "diagnostics": {
                "status": "no_rankable_candidate",
                "maximum_acceptance_rate": maximum_acceptance,
                "acceptance_rate_floor": acceptance_floor,
            },
        }

    horizon_direction = 1.0 if config.prefer_shorter_horizon else -1.0
    ranked = sorted(
        rankable,
        key=lambda item: (
            float(item[0]["median_dispersion_deviation"]),
            float(item[0]["mean_confidence_band_width"]),
            horizon_direction * item[2],
        ),
    )
    selected, selected_audit, _ = ranked[0]
    selected_audit.update(
        {
            "outcome": "selected",
            "stage": "dispersion_precision_tie_break",
            "failures": [],
        }
    )
    for _, audit_entry, _ in ranked[1:]:
        audit_entry.update(
            {
                "outcome": "runner_up",
                "stage": "dispersion_precision_tie_break",
                "failures": [],
            }
        )

    accepted_blocks = list(selected.get("accepted_results") or [])
    ranked_blocks = []
    for block in accepted_blocks:
        ranked_window = block.get("selected_window")
        if ranked_window is None:
            accepted = block.get("accepted_windows") or []
            ranked_accepted = rank_accepted_windows(accepted)
            ranked_window = ranked_accepted[0] if ranked_accepted else None
        if ranked_window is not None:
            ranked_blocks.append(
                (
                    abs(float(ranked_window["fano_factor"]) - 1.0),
                    float(ranked_window["confidence_band_width"]),
                    str(block.get("start_date") or ""),
                    block,
                )
            )
    ranked_blocks.sort(key=lambda item: item[:3])
    selected_block = ranked_blocks[0][3] if ranked_blocks else None

    if selected_block is None:
        selected_audit.update(
            {
                "outcome": "rejected",
                "stage": "concrete_block_selection",
                "failures": [
                    {
                        "gate": "accepted_concrete_block_available",
                        "observed": 0,
                        "required": 1,
                    }
                ],
            }
        )
        return {
            "recommended_horizon": None,
            "recommended_start_date": None,
            "recommended_end_date": None,
            "selected_block": None,
            "rule_config": asdict(config),
            "selected_metrics": None,
            "candidate_audit": audit,
            "diagnostics": {
                "status": "no_concrete_accepted_block",
                "ranked_candidates": [candidate["horizon_window"] for candidate, _, _ in ranked],
            },
        }

    return {
        "recommended_horizon": selected["horizon_window"],
        "recommended_start_date": selected_block["start_date"],
        "recommended_end_date": selected_block["end_date"],
        "selected_block": selected_block,
        "rule_config": asdict(config),
        "selected_metrics": selected,
        "candidate_audit": audit,
        "diagnostics": {
            "status": "recommended",
            "maximum_acceptance_rate": maximum_acceptance,
            "acceptance_rate_floor": acceptance_floor,
            "ranked_candidates": [
                candidate["horizon_window"] for candidate, _, _ in ranked
            ],
        },
    }


def recommend_optimal_micro_window(
    horizon_recommendation: Mapping[str, Any],
    *,
    config: MicroWindowRecommendationConfig | None = None,
) -> dict[str, Any]:
    """Recommend a retained stratified-Fano candidate within one concrete H block."""

    if config is None:
        config = MicroWindowRecommendationConfig()
    recommended_macro_window = horizon_recommendation.get("recommended_horizon")
    selected_block = dict(horizon_recommendation.get("selected_block") or {})
    if recommended_macro_window is None or not selected_block:
        return {
            "recommended_macro_window": recommended_macro_window,
            "macro_start_date": horizon_recommendation.get("recommended_start_date"),
            "macro_end_date": horizon_recommendation.get("recommended_end_date"),
            "recommended_window": None,
            "rule_config": asdict(config),
            "selected_metrics": None,
            "candidate_audit": [],
            "diagnostics": {
                "status": "no_recommended_concrete_macro_block",
                "message": "A micro-window cannot be recommended without one concrete H* block.",
            },
        }

    audit: list[dict[str, Any]] = []
    accepted_metrics: list[tuple[dict[str, Any], dict[str, Any]]] = []
    daily_count = int(selected_block.get("complete_day_count") or 0)
    slots_per_day = int(selected_block.get("active_slots_per_day") or 0)
    for raw_candidate in selected_block.get("candidate_windows", []):
        candidate = dict(raw_candidate)
        width = int(candidate["window_size"])
        candidate["absolute_fano_deviation"] = abs(float(candidate["fano_factor"]) - 1.0)
        candidate["pooled_observation_count"] = int(candidate["number_of_windows"])
        candidate["daily_batch_count"] = daily_count
        candidate["complete_windows_per_day"] = slots_per_day // width
        candidate["remainder_base_intervals_per_day"] = slots_per_day % width
        failures = []
        retained = bool(candidate.get("screen_retained", candidate.get("accepted")))
        if not retained:
            failures.append(
                {
                    "gate": "pooled_fano_acceptance",
                    "observed": candidate.get(
                        "stratified_fano_factor", candidate["fano_factor"]
                    ),
                    "required": [candidate["fano_lower"], candidate["fano_upper"]],
                }
            )
        audit_entry = {
            "window_size": width,
            "outcome": "qualified" if not failures else "rejected",
            "stage": None if not failures else "pooled_fano_gate",
            "failures": failures,
            "metrics": candidate,
        }
        audit.append(audit_entry)
        if not failures:
            accepted_metrics.append((candidate, audit_entry))

    if not accepted_metrics:
        return {
            "recommended_macro_window": recommended_macro_window,
            "macro_start_date": selected_block.get("start_date"),
            "macro_end_date": selected_block.get("end_date"),
            "recommended_window": None,
            "rule_config": asdict(config),
            "selected_metrics": None,
            "candidate_audit": audit,
            "diagnostics": {
                "status": "no_pooled_fano_candidate",
                "daily_batch_count": daily_count,
            },
        }

    minimum_deviation = min(item[0]["absolute_fano_deviation"] for item in accepted_metrics)
    direction = 1 if config.prefer_shorter_window else -1
    ranked = sorted(
        accepted_metrics,
        key=lambda item: (
            direction * int(item[0]["window_size"]),
            float(item[0]["absolute_fano_deviation"]),
            float(item[0]["confidence_band_width"]),
        ),
    )
    selected_metrics, selected_audit = ranked[0]
    selected_audit.update(
        {
            "outcome": "selected",
            "stage": "pooled_fano_tie_break",
            "failures": [],
        }
    )
    for _, audit_entry in ranked[1:]:
        audit_entry.update(
            {
                "outcome": "runner_up",
                "stage": "pooled_fano_tie_break",
                "failures": [],
            }
        )

    return {
        "recommended_macro_window": recommended_macro_window,
        "macro_start_date": selected_block.get("start_date"),
        "macro_end_date": selected_block.get("end_date"),
        "recommended_window": int(selected_metrics["window_size"]),
        "rule_config": asdict(config),
        "selected_metrics": selected_metrics,
        "candidate_audit": audit,
        "diagnostics": {
            "status": "recommended",
            "daily_batch_count": daily_count,
            "pooled_observation_count": int(selected_metrics["number_of_windows"]),
            "minimum_absolute_fano_deviation": minimum_deviation,
            "w_selection_method": selected_metrics.get("w_selection_method"),
        },
    }


def roll_macro_window(
    data: str | Path | Sequence[datetime | Mapping[str, Any]] | Iterable[datetime | Mapping[str, Any]],
    candidate_windows: Sequence[int] | Iterable[int] | None = None,
    *,
    active_window: Sequence[time | str] | Mapping[str, time | str],
    start_date: datetime | date | str,
    candidate_horizons: Sequence[timedelta | int | float | str] | None = None,
    macro_window: timedelta | int | float | str | None = None,
    datetime_column: str = "timestamp",
    count_column: str | None = None,
    base_resolution: timedelta | int | float | str = "1h",
    boundary_policy: str = "error",
    partial_window_policy: str = "error",
    config: WindowSelectionConfig | None = None,
    micro_config: MicroWindowRecommendationConfig | None = None,
    rolling_config: RollingWindowConfig | None = None,
    model_config: CountModelConfig | None = None,
) -> list[dict[str, Any]]:
    """Re-estimate the compatible (H, W) pair after each calendar-day advance."""

    if rolling_config is None:
        rolling_config = RollingWindowConfig()
    if config is None:
        config = WindowSelectionConfig()
    if model_config is None:
        model_config = CountModelConfig()
    if candidate_windows is None:
        candidate_windows = [1]
    if micro_config is None:
        micro_config = MicroWindowRecommendationConfig(prefer_shorter_window=True)
    elif not micro_config.prefer_shorter_window:
        raise ValueError("Rolling pair selection requires prefer_shorter_window=True.")
    raw_horizons = list(candidate_horizons or ([] if macro_window is None else [macro_window]))
    if not raw_horizons:
        raw_horizons = ["14 days", "21 days", "28 days", "42 days", "56 days"]
    horizons = [
        _coerce_duration(value, parameter="candidate_horizon", numeric_unit="days")
        for value in raw_horizons
    ]
    if any((value.total_seconds() / 86400.0) % 1 for value in horizons):
        raise ValueError("candidate_horizons must contain whole calendar days.")
    horizons = sorted(set(horizons), key=lambda value: value.total_seconds())
    shortest_horizon = horizons[0]
    step = _coerce_duration(
        rolling_config.roll_step,
        parameter="roll_step",
        numeric_unit="days",
    )
    step_days = step.total_seconds() / 86400.0
    current_start = _coerce_datetime(start_date, parameter="start_date").date()
    timestamps, values = _load_temporal_records(
        data,
        datetime_column=datetime_column,
        count_column=count_column,
    )
    records = [
        timestamp
        if count_column is None
        else {datetime_column: timestamp, count_column: value}
        for timestamp, value in zip(timestamps, values)
    ]
    available_start, available_last, _ = _find_full_day_bounds(timestamps)
    available_end = available_last + timedelta(days=1)
    increments: list[dict[str, Any]] = []
    increment_index = 0

    while (
        current_start >= available_start
        and current_start + timedelta(days=int(shortest_horizon.total_seconds() / 86400.0)) <= available_end
    ):
        if rolling_config.max_increments is not None and increment_index >= rolling_config.max_increments:
            break
        candidate_pairs: list[dict[str, Any]] = []
        candidate_audit: list[dict[str, Any]] = []
        for horizon in horizons:
            if current_start + timedelta(days=int(horizon.total_seconds() / 86400.0)) > available_end:
                candidate_audit.append(
                    {
                        "macro_window": str(horizon),
                        "outcome": "rejected",
                        "reason": "incomplete_boundary",
                    }
                )
                continue
            try:
                block = evaluate_horizon(
                    records,
                    candidate_windows,
                    active_window=active_window,
                    start_date=datetime.combine(current_start, time.min),
                    horizon_window=horizon,
                    datetime_column=datetime_column,
                    count_column=count_column,
                    base_resolution=base_resolution,
                    boundary_policy=boundary_policy,
                    partial_window_policy=partial_window_policy,
                    config=config,
                )
            except (DataSuitabilityError, CandidateWindowError) as exc:
                candidate_audit.append(
                    {
                        "macro_window": str(horizon),
                        "outcome": "rejected",
                        "reason": "evaluation_failed",
                        "error": str(exc),
                    }
                )
                continue
            micro = recommend_optimal_micro_window(
                {
                    "recommended_horizon": str(horizon),
                    "recommended_start_date": block["start_date"],
                    "recommended_end_date": block["end_date"],
                    "selected_block": block,
                },
                config=micro_config,
            )
            fitted_candidates: list[dict[str, Any]] = []
            model_audit: list[dict[str, Any]] = []
            for candidate in block["candidate_windows"]:
                width = int(candidate["window_size"])
                if not bool(candidate.get("screen_retained")):
                    model_audit.append(
                        {
                            "window_size": width,
                            "stratified_fano": {
                                "stratified_fano_factor": candidate[
                                    "stratified_fano_factor"
                                ],
                                "fano_lower": candidate["fano_lower"],
                                "fano_upper": candidate["fano_upper"],
                                "dispersion_direction": candidate[
                                    "dispersion_direction"
                                ],
                            },
                            "screen_eligible": candidate["screen_eligible"],
                            "screen_retained": False,
                            "w_selection_method": None,
                            "status": "not_retained",
                            "model_family": None,
                            "rejection_codes": ["fano_screen_not_retained"],
                        }
                    )
                    continue
                aggregated_matrix = []
                windows_per_day = int(block["active_slots_per_day"]) // width
                for day_counts in block["daily_counts"]:
                    values = np.asarray(day_counts, dtype=float)[: windows_per_day * width]
                    aggregated_matrix.append(values.reshape(windows_per_day, width).sum(axis=1))
                stratified = compute_stratified_fano_factor(
                    aggregated_matrix,
                    confidence_level=config.confidence_level,
                )
                fitted = fit_window_count_model(
                    block["daily_counts"],
                    included_dates=block["included_dates"],
                    window_size=width,
                    config=model_config,
                )
                audit_entry = {
                    "window_size": width,
                    "raw_fano_factor": float(
                        candidate["marginal_fano_factor"]
                    ),
                    "raw_fano_lower": float(candidate["marginal_fano_lower"]),
                    "raw_fano_upper": float(candidate["marginal_fano_upper"]),
                    "stratified_fano": stratified,
                    "raw_dispersion_direction": stratified["dispersion_direction"],
                    "screen_eligible": candidate["screen_eligible"],
                    "screen_retained": True,
                    "w_selection_method": candidate["w_selection_method"],
                    "status": fitted.get("status"),
                    "model_family": fitted.get("model_family"),
                    "rejection_codes": fitted.get("rejection_codes", []),
                }
                model_audit.append(audit_entry)
                if fitted.get("status") == "recommended":
                    fitted["variance_report"]["window_identity"].update(
                        {
                            "macro_window": str(horizon),
                            "macro_start_date": block["start_date"],
                            "macro_end_date": block["end_date"],
                            "active_window": block["active_window"],
                        }
                    )
                    validation_log_score = float(
                        fitted.get("validation_log_score", fitted.get("markov_selection_score", 0.0))
                    )
                    pair = {
                        "macro_window": str(horizon),
                        "macro_window_days": horizon.total_seconds() / 86400.0,
                        "recommended_window": width,
                        "selected_block": block,
                        "micro_recommendation": micro,
                        "model_family": fitted["model_family"],
                        "model_result": fitted,
                        "variance_report": fitted["variance_report"],
                        "validation_log_score": validation_log_score,
                        "validation_day_log_scores": list(fitted.get("validation_day_log_scores", [])),
                        "w_selection_method": candidate["w_selection_method"],
                    }
                    fitted_candidates.append(pair)
            if not fitted_candidates:
                candidate_audit.append(
                    {
                        "macro_window": str(horizon),
                        "outcome": "rejected",
                        "reason": "no_reliable_model",
                        "micro_recommendation": micro,
                        "model_audit": model_audit,
                    }
                )
                continue
            horizon_selected = min(
                fitted_candidates,
                key=lambda pair: int(pair["recommended_window"]),
            )
            candidate_pairs.extend(fitted_candidates)
            candidate_audit.append(
                {
                    "macro_window": str(horizon),
                    "outcome": "qualified",
                    "recommended_window": horizon_selected["recommended_window"],
                    "model_family": horizon_selected["model_family"],
                    "w_selection_method": horizon_selected["w_selection_method"],
                    "model_audit": model_audit,
                }
            )

        if candidate_pairs:
            scores = np.asarray(
                [float(pair["validation_log_score"])
                 for pair in candidate_pairs],
                dtype=float,
            )
            minimum_score = float(np.min(scores))
            minimum_pairs = [
                pair for pair in candidate_pairs
                if float(pair["validation_log_score"]) == minimum_score
            ]
            winner_replicates = np.asarray([
                score
                for pair in minimum_pairs
                for score in pair.get("validation_day_log_scores", [])
            ], dtype=float)
            standard_error = (
                float(np.std(winner_replicates, ddof=1) / np.sqrt(winner_replicates.size))
                if winner_replicates.size > 1
                else (
                    float(np.std(scores, ddof=1) / np.sqrt(scores.size))
                    if scores.size > 1
                    else 0.0
                )
            )
            admissible_pairs = [
                pair
                for pair in candidate_pairs
                if float(pair["validation_log_score"])
                <= minimum_score + standard_error
            ]
            horizon_direction = 1.0 if rolling_config.prefer_shorter_horizon else -1.0
            selected_pair = min(
                admissible_pairs,
                key=lambda pair: (
                    int(pair["recommended_window"]),
                    horizon_direction * float(pair["macro_window_days"]),
                ),
            )
            selected_pair["one_standard_error_selection"] = {
                "minimum_validation_log_score": minimum_score,
                "standard_error": standard_error,
                "admissible_pair_count": len(admissible_pairs),
            }
            block = selected_pair["selected_block"]
            width = int(selected_pair["recommended_window"])
            active_start, _, _, _ = _coerce_active_window(active_window)
            slots_per_day = int(block["active_slots_per_day"])
            windows_per_day = slots_per_day // width
            labels = [
                _period_label(
                    datetime.combine(date.min, active_start) + timedelta(
                        seconds=index * width * float(block["base_resolution_seconds"])
                    ),
                    datetime.combine(date.min, active_start) + timedelta(
                        seconds=(index + 1) * width * float(block["base_resolution_seconds"])
                    ),
                )
                for index in range(windows_per_day)
            ]
            rows = []
            for day_value, day_counts in zip(block["included_dates"], block["daily_counts"]):
                values = np.asarray(day_counts, dtype=float)[: windows_per_day * width]
                aggregated = values.reshape(windows_per_day, width).sum(axis=1)
                rows.append({"date": day_value, **{label: float(value) for label, value in zip(labels, aggregated)}})
            daily_table = {
                "macro_start_date": block["start_date"],
                "macro_end_date": block["end_date"],
                "active_window": block["active_window"],
                "window_size": width,
                "columns": labels,
                "rows": rows,
                "number_of_rows": len(rows),
                "day_reset_policy": block["day_reset_policy"],
            }
            selected_pair["candidate_audit"] = candidate_audit
            increments.append(
                {
                    "increment_index": increment_index,
                    "requested_start_date": current_start.isoformat(),
                    "macro_window": selected_pair["macro_window"],
                    "macro_window_days": selected_pair["macro_window_days"],
                    "macro_start_date": block["start_date"],
                    "macro_end_date": block["end_date"],
                    "roll_step": str(step),
                    "roll_step_days": step_days,
                    "recommended_window": width,
                    "w_selection_method": selected_pair["w_selection_method"],
                    "micro_recommendation": selected_pair["micro_recommendation"],
                    "model_family": selected_pair["model_family"],
                    "model_result": selected_pair["model_result"],
                    "variance_report": selected_pair["variance_report"],
                    "daily_table": daily_table,
                    "selected_block": block,
                    "candidate_audit": candidate_audit,
                    "candidate_pairs": candidate_pairs,
                    "status": "recommended",
                }
            )
        else:
            increments.append(
                {
                    "increment_index": increment_index,
                    "requested_start_date": current_start.isoformat(),
                    "macro_window": None,
                    "macro_start_date": None,
                    "macro_end_date": None,
                    "roll_step": str(step),
                    "roll_step_days": step_days,
                    "recommended_window": None,
                    "w_selection_method": None,
                    "micro_recommendation": None,
                    "model_family": None,
                    "model_result": None,
                    "variance_report": None,
                    "daily_table": None,
                    "selected_block": None,
                    "candidate_audit": candidate_audit,
                    "candidate_pairs": [],
                    "status": "no_reliable_pair",
                }
            )
        increment_index += 1
        current_start += timedelta(days=int(step_days))

    if not increments:
        raise HorizonBoundaryError(
            f"No complete candidate macro window can start at or after {start_date!s} "
            f"with the configured roll_step={rolling_config.roll_step}."
        )
    return increments


def _resolve_data_file(
    data_file: str | Path | None,
    *,
    data_dir: str | Path | None = None,
) -> Path:
    """Resolve a dataset path, defaulting to the repository data directory when possible."""

    base_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    if data_file is None:
        if base_dir.exists() and base_dir.is_dir():
            csv_files = sorted(base_dir.glob("*.csv"))
            if not csv_files:
                raise FileNotFoundError(f"No CSV files were found in {base_dir}.")
            if len(csv_files) > 1:
                raise ValueError(
                    "Multiple CSV files were found in the default data directory. "
                    "Please pass data_file explicitly."
                )
            return csv_files[0]
        if base_dir.exists() and base_dir.is_file():
            return base_dir
        raise FileNotFoundError(f"No dataset file found at {base_dir}.")

    resolved = Path(data_file)
    if resolved.is_dir():
        csv_files = sorted(resolved.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files were found in {resolved}.")
        if len(csv_files) > 1:
            raise ValueError(
                f"Multiple CSV files were found in {resolved}. Please select a single file to export."
            )
        return csv_files[0]

    return resolved


def _parse_timestamp(raw_value: str) -> datetime:
    """Parse ISO-like timestamps drawn from the repository datasets."""

    text = str(raw_value).strip()
    if not text:
        raise ValueError("Encountered an empty timestamp value.")

    if text.endswith("Z"):
        text = text[:-1] + "+00:00"

    if "." in text:
        base, fraction = text.rsplit(".", 1)
        if len(fraction) > 6 and fraction[-1].isdigit():
            text = base + "." + fraction[:6]

    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass

    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue

    raise ValueError(f"Could not parse timestamp value: {raw_value!r}")


def _find_full_day_bounds(timestamps: Sequence[datetime]) -> tuple[date, date, dict[str, object | None]]:
    """Return the first and last full calendar days in the data and any omitted partial days."""

    first_ts = timestamps[0]
    last_ts = timestamps[-1]

    first_day = first_ts.date()
    last_day = last_ts.date()

    first_full_day = first_day
    if first_ts.time() != time(0, 0):
        first_full_day = first_day + timedelta(days=1)

    last_full_day = last_day
    if last_ts.time() != time(23, 59, 59, 999999):
        last_full_day = last_day - timedelta(days=1)

    omits: dict[str, object | None] = {
        "prefix": None,
        "suffix": None,
    }
    if first_full_day != first_day:
        start_value = datetime.combine(first_day, time.min)
        end_value = datetime.combine(first_day, time.max)
        omits["prefix"] = {
            "start": start_value.isoformat(timespec="microseconds"),
            "end": end_value.isoformat(timespec="microseconds"),
        }
    if last_full_day != last_day:
        start_value = datetime.combine(last_day, time.min)
        end_value = datetime.combine(last_day, time.max)
        omits["suffix"] = {
            "start": start_value.isoformat(timespec="microseconds"),
            "end": end_value.isoformat(timespec="microseconds"),
        }

    return first_full_day, last_full_day, omits


def build_daily_window_table(
    data_file: str | Path | None = None,
    *,
    window_size_hours: int = 1,
    active_window: Sequence[time | str] | Mapping[str, time | str],
    start_date: datetime | date | str | None = None,
    horizon_window: timedelta | int | float | str | None = None,
    data_dir: str | Path | None = None,
    timestamp_column: str = "timestamp",
    output_path: str | Path | None = None,
    boundary_policy: str = "error",
    partial_window_policy: str = "error",
) -> dict[str, object]:
    """Build one daily row of period-labelled counts inside an approved active window."""

    if isinstance(window_size_hours, bool) or not isinstance(window_size_hours, int) or window_size_hours <= 0:
        raise ValueError("window_size_hours must be a positive integer.")
    source_path = _resolve_data_file(data_file, data_dir=data_dir)
    series = build_arrival_intensity_series(
        source_path,
        window_size=window_size_hours,
        active_window=active_window,
        start_date=start_date,
        horizon_window=horizon_window,
        datetime_column=timestamp_column,
        base_resolution="1h",
        boundary_policy=boundary_policy,
        partial_window_policy=partial_window_policy,
    )
    windows_per_day = int(series["complete_windows_per_day"])
    period_labels = list(dict.fromkeys(row["active_period_label"] for row in series["rows"][:windows_per_day]))
    rows_by_date: dict[str, dict[str, object]] = {}
    for row in series["rows"]:
        day = str(row["window_start"])[:10]
        output_row = rows_by_date.setdefault(day, {"date": day})
        output_row[str(row["active_period_label"])] = int(
            round(float(row["arrival_intensity"]) * window_size_hours)
        )
    rows = list(rows_by_date.values())

    if output_path is None:
        output_path = source_path.parent / f"{source_path.stem}_daily_active_window_{window_size_hours}h.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["date", *period_labels])
        for row in rows:
            writer.writerow([row["date"], *[row[column] for column in period_labels]])

    included_dates = [str(row["date"]) for row in rows]
    return {
        "source_file": str(source_path),
        "output_file": str(output_path),
        "active_window": series["active_window"],
        "window_size_hours": int(window_size_hours),
        "windows_per_day": windows_per_day,
        "window_boundaries": [
            (row["active_period_label"], row["window_start"], row["window_end"])
            for row in series["rows"][:windows_per_day]
        ],
        "first_full_day": included_dates[0],
        "last_full_day": included_dates[-1],
        "outside_event_count": series["outside_event_count"],
        "outside_event_proportion": series["outside_event_proportion"],
        "evaluation_mode": series["evaluation_mode"],
        "horizon_window": horizon_window,
        "requested_macro_start": series["boundary_metadata"]["requested_start_date"],
        "requested_macro_end": series["boundary_metadata"]["requested_end_date"],
        "omitted_prefix": series["omitted_prefix"],
        "omitted_suffix": series["omitted_suffix"],
        "day_reset_policy": series["day_reset_policy"],
        "rollover_policy": series["rollover_policy"],
        "partial_window_policy": partial_window_policy,
        "rows": rows,
        "columns": period_labels,
    }


def teseda_export(
    data_file: str | Path | None = None,
    *,
    window_size_hours: int = 1,
    active_window: Sequence[time | str] | Mapping[str, time | str],
    start_date: datetime | date | str | None = None,
    horizon_window: timedelta | int | float | str | None = None,
    data_dir: str | Path | None = None,
    timestamp_column: str = "timestamp",
    output_path: str | Path | None = None,
    boundary_policy: str = "error",
    intensity_unit: str = "arrivals per hour",
    partial_window_policy: str = "error",
) -> dict[str, object]:
    """Create active-period TSEDA samples labelled at each window midpoint."""

    if isinstance(window_size_hours, bool) or not isinstance(window_size_hours, int) or window_size_hours <= 0:
        raise ValueError("window_size_hours must be a positive integer.")
    source_path = _resolve_data_file(data_file, data_dir=data_dir)
    if output_path is None:
        output_path = source_path.parent / f"{source_path.stem}_active_teseda_{window_size_hours}h.csv"
    summary = save_tseda_arrival_intensity_series(
        source_path,
        window_size=window_size_hours,
        active_window=active_window,
        output_path=output_path,
        start_date=start_date,
        horizon_window=horizon_window,
        datetime_column=timestamp_column,
        base_resolution="1h",
        boundary_policy=boundary_policy,
        partial_window_policy=partial_window_policy,
        rate_unit="hour",
    )
    included_dates = [row["window_start"][:10] for row in summary["rows"]]
    return {
        **summary,
        "source_file": str(source_path),
        "sampling_period_hours": int(window_size_hours),
        "sampling_period": f"{window_size_hours} hours",
        "intensity_unit": intensity_unit,
        "first_full_day": included_dates[0],
        "last_full_day": included_dates[-1],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select Poisson-compatible time windows for higher-event-rate count time series."
    )
    parser.add_argument("counts", nargs="+", type=float, help="Observed count values in the time series.")
    parser.add_argument(
        "--candidate-window",
        dest="candidate_windows",
        type=int,
        action="append",
        default=None,
        help="Candidate window size to test. Repeat the flag to test multiple windows.",
    )
    parser.add_argument("--min-event-rate", type=float, default=5.0, help="Minimum average event rate required.")
    parser.add_argument(
        "--max-zero-window-proportion",
        type=float,
        default=0.1,
        help="Maximum allowed proportion of zero-count windows.",
    )
    parser.add_argument("--min-windows", type=int, default=30, help="Minimum number of non-overlapping windows required.")
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.90,
        help="Confidence level used for Fano-factor acceptance bounds.",
    )

    args = parser.parse_args(argv)
    config = WindowSelectionConfig(
        min_event_rate=args.min_event_rate,
        max_zero_window_proportion=args.max_zero_window_proportion,
        min_windows=args.min_windows,
        confidence_level=args.confidence_level,
    )

    candidate_windows = args.candidate_windows or [1, 2, 3, 5, 10, 15, 30, 60]

    try:
        results = select_time_window(args.counts, candidate_windows, config=config)
    except (DataSuitabilityError, CandidateWindowError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    if not results:
        print("No candidate window satisfied the Poisson-compatible Fano criterion.")
        return 0

    print(json.dumps(results, indent=2))
    return 0
