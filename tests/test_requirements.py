from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from count_ts_window_selector import (
    ActiveWindowConfig,
    ActiveWindowSelectionError,
    CandidateWindowError,
    DataSuitabilityError,
    HorizonBoundaryError,
    HorizonRecommendationConfig,
    MicroWindowRecommendationConfig,
    RollingWindowConfig,
    VarianceReportConfig,
    WindowSelectionConfig,
    _retain_fano_screen_candidates,
    build_daily_window_table,
    build_arrival_intensity_series,
    check_data_suitability,
    evaluate_horizon,
    extract_horizon,
    filter_candidate_windows,
    fit_window_count_model,
    compute_cumulative_diagnostics,
    compute_energy_score,
    compute_randomized_pit,
    evaluate_prequential_forecasts,
    export_fit_artifacts,
    plot_scale_dispersion,
    report_bias_variance_ledger,
    sample_predictive_trajectories,
    recommend_optimal_horizon,
    recommend_optimal_micro_window,
    rank_accepted_windows,
    report_window_variance,
    roll_macro_window,
    save_tseda_arrival_intensity_series,
    select_active_window,
    select_time_window,
    teseda_export,
    tune_horizon_windows,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "london-fire-brigade_timestamp_events.csv"


def test_data_suitability_rejects_sparse_series() -> None:
    with pytest.raises(DataSuitabilityError):
        check_data_suitability([0, 0, 0, 0, 1], min_event_rate=5.0, max_zero_window_proportion=0.1)


def test_candidate_windows_are_filtered_by_minimum_coverage() -> None:
    with pytest.raises(CandidateWindowError):
        filter_candidate_windows([1, 2, 3, 4, 5] * 5, [30], min_windows=30)


def test_select_time_window_processes_candidate_windows() -> None:
    counts = [8, 9, 7, 10, 11, 6, 9, 8, 10, 7, 9, 8, 11, 7, 9, 10, 8, 6, 9, 7]
    config = WindowSelectionConfig(min_event_rate=2.0, max_zero_window_proportion=0.5, min_windows=3, confidence_level=0.90)

    results = select_time_window(counts, [1, 2, 3, 4, 5], config=config)

    assert isinstance(results, list)
    assert results
    assert all({"window_size", "fano_factor", "fano_lower", "fano_upper"}.issubset(result) for result in results)


def test_variance_reports_use_two_component_model() -> None:
    report = report_window_variance(
        [1, 2, 20, 21, 80],
        fitted_means=[2, 2, 20, 20, 50],
        model_family="negative_binomial",
    )

    components = report["two_component_variance"]
    assert set(components) >= {
        "within_day_variance",
        "between_days_variance",
        "total_variance",
    }
    assert components["total_variance"] == (
        components["within_day_variance"]
        + components["between_days_variance"]
    )
    assert report["finite_sample_decomposition"]["variance_model"] == "within_day_and_between_days"


def test_report_window_variance_includes_exact_and_conservative_tail_corrections() -> None:
    report = report_window_variance(
        [1, 2, 20, 21, 80],
        fitted_means=[2, 2, 20, 20, 50],
        model_family="negative_binomial",
    )

    decomposition = report["finite_sample_decomposition"]
    assert decomposition["tail_observation_count"] == 1
    assert decomposition["exact_tail_correction"] >= 0
    assert (
        decomposition["conservative_tail_correction"]
        >= decomposition["exact_tail_correction"]
    )
    assert (
        decomposition["conservative_tail_corrected_bound"]
        >= decomposition["tight_tail_corrected_bound"]
    )
    assert decomposition["population_bound_status"] == "unidentified"


def test_report_window_variance_accepts_explicit_population_tail_assumptions() -> None:
    report = report_window_variance(
        [2, 3, 12, 14, 90],
        fitted_means=[3, 3, 12, 12, 55],
        config=VarianceReportConfig(
            population_tail_upper_bound=0.02,
            population_tail_second_moment_upper_bound=5000.0,
        ),
    )

    decomposition = report["finite_sample_decomposition"]
    assert decomposition["population_bound_status"] == "conservative_assumption_supplied"
    assert decomposition["population_bound"] is not None


def test_report_window_variance_bootstraps_complete_observation_days() -> None:
    observation_ids = [
        f"2024-01-{day:02d}:{window}"
        for day in range(1, 7)
        for window in range(4)
    ]
    report = report_window_variance(
        [2, 30, 1, 50] * 6,
        fitted_means=[2, 5, 1, 8] * 6,
        observation_ids=observation_ids,
        model_family="negative_binomial",
        config=VarianceReportConfig(bootstrap_replicates=20),
    )

    uncertainty = report["uncertainty"]
    assert uncertainty["bootstrap_method"] == "complete_observation_day"
    assert uncertainty["bootstrap_status"] in {
        "computed",
        "computed_downgraded_to_poisson",
    }
    assert uncertainty["bootstrap_status"] != "no_positive_dispersion_replicates"
    assert 0.0 <= uncertainty["positive_alpha_fraction"] <= 1.0
    assert uncertainty["bootstrap_replicates_completed"] > 0
    assert len(uncertainty["alpha_interval"]) == 2
    assert len(uncertainty["tight_bound_interval"]) == 2


def test_report_window_variance_clamps_no_positive_held_out_alpha_replicates() -> None:
    held_out_observations = [
        {
            "observation_id": f"2024-01-{day:02d}:{window}",
            "day_id": f"2024-01-{day:02d}",
            "Y": 1.0,
            "mu_hat": 2.0,
            "f_hat": 0.693147,
            "sigma_f2": 0.1,
        }
        for day in range(1, 7)
        for window in range(4)
    ]

    report = report_window_variance(
        [1.0] * 24,
        fitted_means=[2.0] * 24,
        alpha=0.20,
        model_family="negative_binomial",
        observation_ids=[row["observation_id"] for row in held_out_observations],
        held_out_observations=held_out_observations,
        config=VarianceReportConfig(bootstrap_replicates=20, bootstrap_seed=7),
    )

    uncertainty = report["uncertainty"]
    assert uncertainty["bootstrap_status"] == "computed_downgraded_to_poisson"
    assert uncertainty["bootstrap_held_out_tuple_source"] is True
    assert uncertainty["positive_alpha_fraction"] == 0.0
    assert uncertainty["bootstrap_replicates_completed"] == 20
    assert report["model_family"] == "poisson"
    assert report["nb_fit"]["alpha"] == 0.0
    assert report["finite_sample_decomposition"]["dispersion_component"] == 0.0


def test_report_window_variance_accepts_source_data_and_h_w_identity() -> None:
    report = report_window_variance(
        data=DATA_FILE,
        active_window=("08:00", "20:00"),
        start_date="2024-01-07",
        horizon_window="7 days",
        window_size=1,
        selection_config=WindowSelectionConfig(min_windows=2),
    )

    assert report["window_identity"]["macro_window"] == "7 days, 0:00:00"
    assert report["window_identity"]["micro_window"] == 1
    assert report["raw_sample"]["sample_size"] == 84
    assert report["finite_sample_decomposition"] is None


def test_daily_window_table_uses_full_days_only_and_writes_csv(tmp_path: Path) -> None:
    summary = build_daily_window_table(
        data_file=DATA_FILE,
        window_size_hours=2,
        active_window=("08:00", "20:00"),
        output_path=tmp_path / "daily_window_table.csv",
    )

    assert summary["first_full_day"] == "2024-01-02"
    assert summary["last_full_day"] == "2024-01-29"
    assert summary["omitted_prefix"] is not None
    assert summary["omitted_suffix"] is not None
    assert len(summary["rows"]) == 28
    assert Path(summary["output_file"]).exists()
    assert summary["columns"][0] == "08:00-10:00"
    assert summary["rows"][0]["date"] == "2024-01-02"


def test_teseda_export_uses_two_columns_and_reports_sampling_period(tmp_path: Path) -> None:
    summary = teseda_export(
        data_file=DATA_FILE,
        window_size_hours=2,
        active_window=("08:00", "20:00"),
        output_path=tmp_path / "teseda_export.csv",
    )

    assert summary["sampling_period"] == "2 hours"
    assert summary["intensity_unit"] == "arrivals per hour"
    assert summary["first_full_day"] == "2024-01-02"
    assert summary["last_full_day"] == "2024-01-29"
    assert summary["rows"][0]["window_start"].startswith("2024-01-02T08:00:00")
    assert summary["rows"][0]["window_midpoint"].startswith("2024-01-02T09:00:00")
    assert len(summary["rows"]) == 28 * 6
    assert Path(summary["output_file"]).exists()


def test_exports_selected_micro_window_and_macro_horizon_contiguously(tmp_path: Path) -> None:
    output_path = tmp_path / "seven_day_active_period.csv"
    summary = teseda_export(
        DATA_FILE,
        window_size_hours=1,
        active_window=("08:00", "20:00"),
        start_date="2024-01-02",
        horizon_window="7 days",
        output_path=output_path,
    )

    assert summary["first_full_day"] == "2024-01-02"
    assert summary["last_full_day"] == "2024-01-08"
    assert summary["number_of_exported_rows"] == 7 * 12
    assert summary["rows"][11]["window_start"] == "2024-01-02T19:00:00"
    assert summary["rows"][12]["window_start"] == "2024-01-03T08:00:00"
    exported_rows = output_path.read_text().splitlines()
    assert len(exported_rows) == 1 + 7 * 12

    daily = build_daily_window_table(
        DATA_FILE,
        window_size_hours=1,
        active_window=("08:00", "20:00"),
        start_date="2024-01-02",
        horizon_window="7 days",
        output_path=tmp_path / "seven_day_daily_table.csv",
    )
    assert len(daily["rows"]) == 7
    assert daily["horizon_window"] == "7 days"
    assert daily["columns"][0] == "08:00-09:00"
    assert daily["columns"][-1] == "19:00-20:00"


def test_extract_horizon_builds_complete_half_open_hourly_grid() -> None:
    timestamps = [
        datetime(2024, 1, 1, 0, 0),
        datetime(2024, 1, 1, 0, 15),
        datetime(2024, 1, 1, 2, 15),
        datetime(2024, 1, 1, 3, 0),
    ]

    horizon = extract_horizon(
        timestamps,
        start_date=datetime(2024, 1, 1),
        horizon_window=timedelta(hours=3),
        base_resolution="1h",
        boundary_policy="truncate",
    )

    assert horizon["counts"] == [2, 0, 1]
    assert horizon["number_of_base_intervals"] == 3
    assert horizon["number_of_events"] == 3
    assert horizon["boundary_metadata"]["is_complete"] is True


def test_extract_horizon_rejects_incomplete_boundary_by_default() -> None:
    timestamps = [datetime(2024, 1, 1, hour) for hour in range(10)]

    with pytest.raises(HorizonBoundaryError, match="not fully covered"):
        extract_horizon(
            timestamps,
            start_date=datetime(2023, 12, 31, 12),
            horizon_window="2 days",
        )


def test_evaluate_horizon_returns_all_candidate_diagnostics() -> None:
    start = datetime(2024, 1, 1)
    timestamps = [
        start
        + timedelta(hours=hour, minutes=minute)
        for hour in range(72)
        for minute in (5, 20, 35, 50)
    ]
    timestamps = [start, *timestamps, start + timedelta(days=3)]
    config = WindowSelectionConfig(
        min_event_rate=2.0,
        max_zero_window_proportion=0.1,
        min_windows=10,
    )

    result = evaluate_horizon(
        timestamps,
        [1, 2, 8],
        active_window=("00:00", "22:00"),
        start_date=start,
        horizon_window="3 days",
        config=config,
    )

    assert result["suitability_status"] == "suitable"
    assert result["valid_candidate_windows"] == [1, 2]
    assert result["rejected_candidate_windows"][0]["window_size"] == 8
    assert result["candidate_windows"][1]["time_period_labels"][0] == "00:00-02:00"
    assert result["day_reset_policy"] == "reset_at_active_window_start"
    assert all(
        {
            "window_size",
            "number_of_windows",
            "mean_count",
            "sample_variance",
            "fano_factor",
            "fano_lower",
            "fano_upper",
            "confidence_band_width",
            "accepted",
        }.issubset(candidate)
        for candidate in result["candidate_windows"]
    )


def test_full_range_evaluation_reports_mode_and_deterministic_selection() -> None:
    start = datetime(2024, 1, 1, 9, 30)
    daily_counts = [5, 10, 14, 7, 12, 8, 9, 7, 13, 8] * 4
    timestamps = [
        start + timedelta(days=day, minutes=event)
        for day, daily_count in enumerate(daily_counts)
        for event in range(daily_count)
    ]
    result = evaluate_horizon(
        timestamps,
        [1],
        active_window=("09:00", "10:00"),
        horizon_window=None,
        base_resolution="1h",
        config=WindowSelectionConfig(
            min_event_rate=5.0,
            min_windows=10,
            max_zero_window_proportion=0.1,
        ),
    )

    assert result["evaluation_mode"] == "full_available_range"
    assert result["horizon_window"] is None
    assert result["is_complete"] is True
    assert result["start_date"].endswith("T09:00:00")
    assert result["requested_candidate_windows"] == [1]
    assert result["active_slots_per_day"] == 1
    assert result["selected_window"] == result["ranked_accepted_windows"][0]


def test_rank_accepted_windows_prefers_width_after_statistical_ties() -> None:
    candidates = [
        {"window_size": 7, "fano_factor": 1.0, "confidence_band_width": 0.5},
        {"window_size": 1, "fano_factor": 1.0, "confidence_band_width": 0.5},
    ]

    assert rank_accepted_windows(candidates)[0]["window_size"] == 1
    assert rank_accepted_windows(
        candidates, prefer_shorter_window=False
    )[0]["window_size"] == 7


def test_fano_screen_prefers_all_equidispersed_widths() -> None:
    candidates = [
        {
            "window_size": 1,
            "stratified_fano_factor": 1.00,
            "dispersion_direction": "equidispersed",
        },
        {
            "window_size": 2,
            "stratified_fano_factor": 1.05,
            "dispersion_direction": "equidispersed",
        },
        {
            "window_size": 4,
            "stratified_fano_factor": 1.80,
            "dispersion_direction": "overdispersed",
        },
    ]

    retained, method = _retain_fano_screen_candidates(
        candidates, max_fano_factor=3.0
    )

    assert [item["window_size"] for item in retained] == [1, 2]
    assert method == "equidispersion"
    assert all(item["w_selection_method"] == "equidispersion" for item in retained)


def test_fano_screen_falls_back_to_minimum_f_when_no_width_is_equidispersed() -> None:
    retained, method = _retain_fano_screen_candidates(
        [
            {
                "window_size": 1,
                "stratified_fano_factor": 1.80,
                "dispersion_direction": "overdispersed",
            },
            {
                "window_size": 2,
                "stratified_fano_factor": 1.30,
                "dispersion_direction": "overdispersed",
            },
            {
                "window_size": 4,
                "stratified_fano_factor": 4.00,
                "dispersion_direction": "overdispersed",
            },
        ],
        max_fano_factor=3.0,
    )

    assert [item["window_size"] for item in retained] == [2]
    assert method == "minimum F(H,W)"


def test_fano_screen_prefers_closest_underdispersed_fallback() -> None:
    retained, method = _retain_fano_screen_candidates(
        [
            {
                "window_size": 1,
                "stratified_fano_factor": 0.70,
                "dispersion_direction": "underdispersed",
            },
            {
                "window_size": 2,
                "stratified_fano_factor": 0.92,
                "dispersion_direction": "underdispersed",
            },
            {
                "window_size": 4,
                "stratified_fano_factor": 1.40,
                "dispersion_direction": "overdispersed",
            },
        ],
        max_fano_factor=None,
    )

    assert [item["window_size"] for item in retained] == [2]
    assert method == "minimum F(H,W)"


def test_full_range_intensity_series_uses_selected_window_rate() -> None:
    start = datetime(2024, 1, 1)
    timestamps = [
        start + timedelta(hours=hour)
        for hour in range(5 * 24)
    ]

    series = build_arrival_intensity_series(
        timestamps,
        window_size=2,
        active_window=("08:00", "20:00"),
        base_resolution="1h",
    )

    assert series["evaluation_mode"] == "full_available_range"
    assert series["window_size"] == 2
    assert series["intensity_unit"] == "arrivals per hour"
    assert series["remainder_base_intervals"] == 0
    assert series["number_of_complete_windows"] == 24
    assert series["rows"][0]["window_start"] == "2024-01-01T08:00:00"
    assert series["rows"][0]["window_midpoint"] == "2024-01-01T09:00:00"
    assert series["rows"][6]["window_start"] == "2024-01-02T08:00:00"
    assert len(series["rows"]) == 24


def test_save_tseda_selected_window_series_uses_midpoints(tmp_path: Path) -> None:
    start = datetime(2024, 1, 1)
    timestamps = [
        start + timedelta(hours=hour)
        for hour in range(5 * 24)
    ]
    output_path = tmp_path / "selected_window_teseda.csv"

    summary = save_tseda_arrival_intensity_series(
        timestamps,
        window_size=2,
        active_window=("08:00", "20:00"),
        base_resolution="1h",
        rate_unit="hour",
        output_path=output_path,
    )

    assert summary["output_file"] == str(output_path)
    assert summary["timestamp_coordinate"] == "window_midpoint"
    assert summary["columns"] == ["window_midpoint", "arrival_intensity"]
    assert summary["number_of_complete_windows"] == 24
    assert summary["number_of_exported_rows"] == 24
    assert summary["remainder_base_intervals"] == 0
    rows = output_path.read_text().splitlines()
    assert rows[0] == "window_midpoint,arrival_intensity"
    assert rows[1].startswith("2024-01-01T09:00:00,")


def test_save_tseda_selected_window_series_supports_two_stage_horizon(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "two_stage_selected_window_teseda.csv"

    summary = save_tseda_arrival_intensity_series(
        DATA_FILE,
        window_size=1,
        active_window=("08:00", "20:00"),
        start_date="2024-01-02",
        horizon_window="7 days",
        output_path=output_path,
        base_resolution="1h",
        rate_unit="hour",
    )

    assert summary["evaluation_mode"] == "horizon_scoped"
    assert summary["start_date"] == "2024-01-02T08:00:00"
    assert summary["end_date"] == "2024-01-08T20:00:00"
    assert summary["number_of_exported_rows"] == 84
    assert len(output_path.read_text().splitlines()) == 85


def test_full_range_overdispersion_recommends_two_stage_analysis() -> None:
    start = datetime(2024, 1, 1)
    timestamps = [
        start + timedelta(days=day, hours=8, minutes=minute)
        for day in range(20)
        for minute in range((day % 5) * 20 + 10)
    ]
    result = evaluate_horizon(
        timestamps,
        [1],
        active_window=("08:00", "10:00"),
        horizon_window=None,
        base_resolution="1h",
        config=WindowSelectionConfig(
            min_event_rate=0.1,
            max_zero_window_proportion=1.0,
            min_windows=10,
        ),
    )

    assert not result["poisson_compatible_window_found"]
    assert result["diagnostics"]["global_non_stationarity_suspected"] is True
    assert "two-stage workflow" in result["diagnostics"]["message"]


def test_tuning_reports_conditional_acceptance_and_valid_coverage() -> None:
    start = datetime(2024, 1, 1)
    timestamps = [
        start + timedelta(hours=hour, minutes=minute)
        for hour in range(72)
        for minute in (5, 20, 35, 50)
    ]
    timestamps = [start, *timestamps]
    config = WindowSelectionConfig(
        min_event_rate=2.0,
        max_zero_window_proportion=0.1,
        min_windows=6,
    )

    summaries = tune_horizon_windows(
        timestamps,
        candidate_horizons=["1 day", "2 days"],
        candidate_windows=[1, 2],
        active_window=("00:00", "22:00"),
        step_size="1 day",
        config=config,
    )

    one_day = summaries[0]
    assert one_day["attempted_horizons"] == 2
    assert one_day["suitability_valid_horizons"] == 2
    assert one_day["suitability_failed_horizons"] == 0
    assert one_day["poisson_acceptance_rate"] == (
        one_day["accepted_horizons"] / one_day["suitability_valid_horizons"]
    )
    assert one_day["suitability_valid_horizon_proportion"] == 1.0


def test_tuning_uses_null_acceptance_when_no_horizons_are_suitable() -> None:
    start = datetime(2024, 1, 1)
    timestamps = [start + timedelta(hours=hour) for hour in range(30)]
    config = WindowSelectionConfig(
        min_event_rate=5.0,
        max_zero_window_proportion=0.1,
        min_windows=6,
    )

    summary = tune_horizon_windows(
        timestamps,
        candidate_horizons=["1 day"],
        candidate_windows=[1],
        active_window=("00:00", "23:00"),
        step_size="1 day",
        config=config,
    )[0]

    assert summary["suitability_valid_horizons"] == 0
    assert summary["suitability_failed_horizons"] > 0
    assert summary["poisson_acceptance_rate"] is None
    assert summary["diagnostics"]["zero_suitability_valid_horizons"] is True


def _accepted_concrete_block(start_date: str, end_date: str) -> dict[str, object]:
    selected = {
        "window_size": 1,
        "fano_factor": 1.02,
        "fano_lower": 0.8,
        "fano_upper": 1.2,
        "confidence_band_width": 0.4,
        "accepted": True,
        "number_of_windows": 168,
    }
    return {
        "start_date": start_date,
        "end_date": end_date,
        "complete_day_count": 7,
        "active_slots_per_day": 24,
        "selected_window": selected,
        "accepted_windows": [selected],
        "candidate_windows": [selected],
    }


def test_horizon_recommendation_uses_tolerance_then_deterministic_ties() -> None:
    comparison_table = [
        {
            "horizon_window": "14 days, 0:00:00",
            "horizon_window_days": 14.0,
            "poisson_acceptance_rate": 0.96,
            "suitability_valid_horizon_proportion": 0.95,
            "suitability_valid_horizons": 19,
            "median_dispersion_deviation": 0.10,
            "mean_confidence_band_width": 1.20,
            "accepted_results": [_accepted_concrete_block("2024-01-02T08:00:00", "2024-01-15T20:00:00")],
        },
        {
            "horizon_window": "7 days, 0:00:00",
            "horizon_window_days": 7.0,
            "poisson_acceptance_rate": 0.95,
            "suitability_valid_horizon_proportion": 1.0,
            "suitability_valid_horizons": 24,
            "median_dispersion_deviation": 0.10,
            "mean_confidence_band_width": 1.20,
            "accepted_results": [_accepted_concrete_block("2024-01-02T08:00:00", "2024-01-08T20:00:00")],
        },
        {
            "horizon_window": "21 days, 0:00:00",
            "horizon_window_days": 21.0,
            "poisson_acceptance_rate": 0.92,
            "suitability_valid_horizon_proportion": 0.90,
            "suitability_valid_horizons": 10,
            "median_dispersion_deviation": 0.05,
            "mean_confidence_band_width": 0.80,
            "accepted_results": [_accepted_concrete_block("2024-01-02T08:00:00", "2024-01-22T20:00:00")],
        },
    ]

    recommendation = recommend_optimal_horizon(comparison_table)

    assert recommendation["recommended_horizon"] == "7 days, 0:00:00"
    assert recommendation["rule_config"]["prefer_shorter_horizon"] is True
    assert recommendation["selected_metrics"] == comparison_table[1]
    assert recommendation["recommended_start_date"] == "2024-01-02T08:00:00"
    assert recommendation["recommended_end_date"] == "2024-01-08T20:00:00"
    assert recommendation["selected_block"] == comparison_table[1]["accepted_results"][0]
    assert [item["outcome"] for item in recommendation["candidate_audit"]] == [
        "runner_up",
        "selected",
        "rejected",
    ]
    assert recommendation["candidate_audit"][2]["stage"] == "acceptance_rate_filter"
    assert (
        recommendation["candidate_audit"][2]["failures"][0]["observed"]
        == 0.92
    )
    assert recommendation["diagnostics"]["acceptance_rate_floor"] == pytest.approx(0.94)


def test_horizon_recommendation_selects_best_concrete_block() -> None:
    best = _accepted_concrete_block("2024-01-04T08:00:00", "2024-01-10T20:00:00")
    weaker = _accepted_concrete_block("2024-01-02T08:00:00", "2024-01-08T20:00:00")
    weaker["selected_window"]["fano_factor"] = 1.08  # type: ignore[index]
    weaker["selected_window"]["confidence_band_width"] = 0.6  # type: ignore[index]
    row = {
        "horizon_window": "7 days",
        "horizon_window_days": 7.0,
        "poisson_acceptance_rate": 0.9,
        "suitability_valid_horizon_proportion": 1.0,
        "suitability_valid_horizons": 10,
        "median_dispersion_deviation": 0.1,
        "mean_confidence_band_width": 0.5,
        "accepted_results": [weaker, best],
    }

    recommendation = recommend_optimal_horizon([row])

    assert recommendation["selected_block"] == best
    assert recommendation["recommended_start_date"] == "2024-01-04T08:00:00"


def test_horizon_recommendation_returns_null_without_reliable_candidates() -> None:
    recommendation = recommend_optimal_horizon(
        [
            {
                "horizon_window": "3 days",
                "horizon_window_days": 3.0,
                "poisson_acceptance_rate": 1.0,
                "suitability_valid_horizon_proportion": 0.2,
                "suitability_valid_horizons": 2,
                "median_dispersion_deviation": 0.01,
                "mean_confidence_band_width": 1.0,
            }
        ]
    )

    assert recommendation["recommended_horizon"] is None
    assert recommendation["selected_metrics"] is None
    assert recommendation["candidate_audit"][0]["outcome"] == "rejected"
    assert {
        failure["gate"] for failure in recommendation["candidate_audit"][0]["failures"]
    } == {"min_valid_horizon_proportion", "min_valid_horizons"}


def test_horizon_recommendation_rejects_weak_absolute_acceptance() -> None:
    recommendation = recommend_optimal_horizon(
        [
            {
                "horizon_window": "30 days",
                "horizon_window_days": 30.0,
                "poisson_acceptance_rate": 0.318,
                "suitability_valid_horizon_proportion": 1.0,
                "suitability_valid_horizons": 151,
                "median_dispersion_deviation": 0.08,
                "mean_confidence_band_width": 0.50,
            }
        ]
    )

    assert recommendation["recommended_horizon"] is None
    assert recommendation["candidate_audit"][0]["failures"][0]["gate"] == "min_poisson_acceptance_rate"


def test_horizon_recommendation_prefers_longer_when_configured() -> None:
    rows = [
        {
            "horizon_window": "7 days",
            "horizon_window_days": 7.0,
            "poisson_acceptance_rate": 0.95,
            "suitability_valid_horizon_proportion": 1.0,
            "suitability_valid_horizons": 20,
            "median_dispersion_deviation": 0.1,
            "mean_confidence_band_width": 1.0,
            "accepted_results": [_accepted_concrete_block("2024-01-02T08:00:00", "2024-01-08T20:00:00")],
        },
        {
            "horizon_window": "14 days",
            "horizon_window_days": 14.0,
            "poisson_acceptance_rate": 0.95,
            "suitability_valid_horizon_proportion": 1.0,
            "suitability_valid_horizons": 20,
            "median_dispersion_deviation": 0.1,
            "mean_confidence_band_width": 1.0,
            "accepted_results": [_accepted_concrete_block("2024-01-02T08:00:00", "2024-01-15T20:00:00")],
        },
    ]

    recommendation = recommend_optimal_horizon(
        rows,
        config=HorizonRecommendationConfig(prefer_shorter_horizon=False),
    )

    assert recommendation["recommended_horizon"] == "14 days"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"min_valid_horizon_proportion": 0.0}, "min_valid_horizon_proportion"),
        ({"min_valid_horizon_proportion": 1.1}, "min_valid_horizon_proportion"),
        ({"min_valid_horizons": 0}, "min_valid_horizons"),
        ({"min_poisson_acceptance_rate": 0.0}, "min_poisson_acceptance_rate"),
        ({"acceptance_rate_tolerance": -0.01}, "acceptance_rate_tolerance"),
    ],
)
def test_horizon_recommendation_config_validation(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        HorizonRecommendationConfig(**kwargs)  # type: ignore[arg-type]


def test_micro_window_recommendation_pools_daily_batches_inside_concrete_macro() -> None:
    candidates = [
        {
            "window_size": 1,
            "number_of_windows": 84,
            "fano_factor": 1.04,
            "fano_lower": 0.8,
            "fano_upper": 1.2,
            "confidence_band_width": 0.4,
            "accepted": True,
        },
        {
            "window_size": 2,
            "number_of_windows": 42,
            "fano_factor": 1.01,
            "fano_lower": 0.75,
            "fano_upper": 1.25,
            "confidence_band_width": 0.5,
            "accepted": True,
        },
        {
            "window_size": 4,
            "number_of_windows": 21,
            "fano_factor": 1.40,
            "fano_lower": 0.6,
            "fano_upper": 1.4,
            "confidence_band_width": 0.8,
            "accepted": False,
        },
    ]
    selected_block = {
        "start_date": "2024-01-02T08:00:00",
        "end_date": "2024-01-08T20:00:00",
        "complete_day_count": 7,
        "active_slots_per_day": 12,
        "candidate_windows": candidates,
    }
    micro = recommend_optimal_micro_window(
        {
            "recommended_horizon": "7 days",
            "recommended_start_date": selected_block["start_date"],
            "recommended_end_date": selected_block["end_date"],
            "selected_block": selected_block,
        }
    )

    assert micro["recommended_macro_window"] == "7 days"
    assert micro["macro_start_date"] == "2024-01-02T08:00:00"
    assert micro["macro_end_date"] == "2024-01-08T20:00:00"
    assert micro["recommended_window"] == 1
    assert micro["selected_metrics"]["daily_batch_count"] == 7
    assert micro["selected_metrics"]["complete_windows_per_day"] == 12
    assert micro["selected_metrics"]["pooled_observation_count"] == 84
    assert micro["diagnostics"]["pooled_observation_count"] == 84
    assert micro["candidate_audit"][2]["stage"] == "pooled_fano_gate"


def test_micro_window_recommendation_rejects_all_pooled_candidates() -> None:
    selected_block = {
        "start_date": "2024-01-02T08:00:00",
        "end_date": "2024-01-08T20:00:00",
        "complete_day_count": 7,
        "active_slots_per_day": 12,
        "candidate_windows": [
            {
                "window_size": 2,
                "number_of_windows": 42,
                "fano_factor": 1.4,
                "fano_lower": 0.8,
                "fano_upper": 1.2,
                "confidence_band_width": 0.4,
                "accepted": False,
            }
        ],
    }

    result = recommend_optimal_micro_window(
        {
            "recommended_horizon": "7 days",
            "selected_block": selected_block,
            "recommended_start_date": selected_block["start_date"],
            "recommended_end_date": selected_block["end_date"],
        }
    )

    assert result["recommended_window"] is None
    assert result["diagnostics"]["status"] == "no_pooled_fano_candidate"
    assert result["candidate_audit"][0]["stage"] == "pooled_fano_gate"


def test_micro_window_recommendation_reports_fano_fallback() -> None:
    selected_block = {
        "start_date": "2024-01-02T08:00:00",
        "end_date": "2024-01-08T20:00:00",
        "complete_day_count": 7,
        "active_slots_per_day": 12,
        "candidate_windows": [
            {
                "window_size": 2,
                "number_of_windows": 42,
                "fano_factor": 1.4,
                "fano_lower": 0.8,
                "fano_upper": 1.2,
                "confidence_band_width": 0.4,
                "accepted": False,
                "screen_retained": True,
                "w_selection_method": "minimum F(H,W)",
            }
        ],
    }

    result = recommend_optimal_micro_window(
        {
            "recommended_horizon": "7 days",
            "selected_block": selected_block,
            "recommended_start_date": selected_block["start_date"],
            "recommended_end_date": selected_block["end_date"],
        }
    )

    assert result["recommended_window"] == 2
    assert result["selected_metrics"]["accepted"] is False
    assert result["diagnostics"]["w_selection_method"] == "minimum F(H,W)"


def test_rolling_macro_window_defaults_to_one_day_and_rebuilds_tables() -> None:
    increments = roll_macro_window(
        DATA_FILE,
        [1, 2, 3],
        active_window=("08:00", "20:00"),
        start_date="2024-01-07",
        macro_window="7 days",
        config=WindowSelectionConfig(min_event_rate=5.0, min_windows=2),
        rolling_config=RollingWindowConfig(max_increments=2),
    )

    assert len(increments) == 2
    assert [item["requested_start_date"] for item in increments] == [
        "2024-01-07",
        "2024-01-08",
    ]
    assert [item["roll_step_days"] for item in increments] == [1.0, 1.0]
    assert all(item["recommended_window"] in {1, 2, 3} for item in increments)
    assert all(
        item["w_selection_method"]
        in {"equidispersion", "minimum F(H,W)"}
        for item in increments
    )
    assert all(item["macro_window"] == "7 days, 0:00:00" for item in increments)
    assert all(item["daily_table"]["number_of_rows"] == 7 for item in increments)
    assert all(
        len(item["daily_table"]["columns"])
        == 12 // item["recommended_window"]
        for item in increments
    )
    assert all(item["candidate_pairs"] for item in increments)
    assert increments[0]["daily_table"]["rows"][0]["date"] == "2024-01-07"
    assert increments[1]["daily_table"]["rows"][0]["date"] == "2024-01-08"


def test_rolling_reestimates_candidate_macro_horizons_each_increment() -> None:
    increments = roll_macro_window(
        DATA_FILE,
        [1, 2, 3],
        active_window=("08:00", "20:00"),
        start_date="2024-01-07",
        candidate_horizons=["7 days", "14 days"],
        config=WindowSelectionConfig(min_event_rate=5.0, min_windows=2),
        rolling_config=RollingWindowConfig(max_increments=2),
    )

    assert all(item["macro_window"] in {"7 days, 0:00:00", "14 days, 0:00:00"} for item in increments)
    assert all(item["recommended_window"] in {1, 2, 3} for item in increments)
    assert all(item["w_selection_method"] is not None for item in increments)
    assert all(
        {pair["macro_window"] for pair in item["candidate_pairs"]}
        == {"7 days, 0:00:00", "14 days, 0:00:00"}
        for item in increments
    )
    assert increments[0]["requested_start_date"] == "2024-01-07"
    assert increments[1]["requested_start_date"] == "2024-01-08"


def test_rolling_macro_window_accepts_configurable_step() -> None:
    increments = roll_macro_window(
        DATA_FILE,
        [1, 2, 3],
        active_window=("08:00", "20:00"),
        start_date="2024-01-07",
        macro_window="7 days",
        config=WindowSelectionConfig(min_event_rate=5.0, min_windows=2),
        rolling_config=RollingWindowConfig(roll_step="2 days", max_increments=2),
    )

    assert [item["requested_start_date"] for item in increments] == [
        "2024-01-07",
        "2024-01-09",
    ]
    assert all(item["roll_step_days"] == 2.0 for item in increments)


def test_rolling_macro_window_falls_back_to_negative_binomial_model() -> None:
    import numpy as np

    rng = np.random.default_rng(4)
    records = []
    for day in range(10):
        mean = 30 + 5 * np.sin(day / 2)
        size = 1.2
        probability = size / (size + mean)
        daily_counts = rng.negative_binomial(size, probability, size=8)
        for hour, count in enumerate(daily_counts):
            records.append(
                {
                    "timestamp": datetime(2024, 1, day + 1, hour),
                    "count": int(count),
                }
            )
    records.append(
        {
            "timestamp": datetime(2024, 1, 10, 23, 59, 59, 999999),
            "count": 0,
        }
    )

    increments = roll_macro_window(
        records,
        [1],
        active_window=("00:00", "08:00"),
        start_date="2024-01-01",
        macro_window="10 days",
        count_column="count",
        config=WindowSelectionConfig(
            min_event_rate=0.1,
            max_zero_window_proportion=0.5,
            min_windows=10,
        ),
        rolling_config=RollingWindowConfig(max_increments=1),
    )

    increment = increments[0]
    assert increment["status"] == "recommended"
    assert increment["model_family"] == "negative_binomial"
    assert increment["model_result"]["markov_order"] in {0, 1, 2}
    assert increment["variance_report"]["finite_sample_decomposition"] is not None
    assert increment["candidate_pairs"][0]["model_family"] == "negative_binomial"


def test_fit_window_count_model_reports_conditional_poisson_branch() -> None:
    daily_counts = [[9, 10, 11, 10] for _ in range(8)]

    result = fit_window_count_model(daily_counts, window_size=1)

    assert result["status"] == "recommended"
    assert result["model_family"] == "poisson"
    assert result["diagnostics"]["residual_dispersion_direction"] == "equidispersed"


def test_fit_window_count_model_reports_underdispersion() -> None:
    result = fit_window_count_model(
        [[10, 10, 10, 10] for _ in range(8)],
        window_size=1,
    )

    assert result["status"] == "recommended"
    assert result["model_family"] == "generalized_poisson"
    assert result["rejection_codes"] == []
    assert result["diagnostics"]["residual_dispersion_direction"] == "underdispersed"


def test_rolling_macro_window_reports_no_micro_recommendation() -> None:
    records = []
    counts = [1, 1, 1, 20, 1, 20, 1, 1, 1, 20, 20, 1, 1, 1, 20, 1]
    for day in range(1, 5):
        for hour in range(4):
            records.append(
                {
                    "timestamp": datetime(2024, 1, day, hour),
                    "count": counts[(day - 1) * 4 + hour],
                }
            )

    increments = roll_macro_window(
        records,
        [1],
        active_window=("00:00", "04:00"),
        start_date="2024-01-01",
        macro_window="2 days",
        count_column="count",
        config=WindowSelectionConfig(min_event_rate=0.1, max_zero_window_proportion=1.0, min_windows=2),
        rolling_config=RollingWindowConfig(max_increments=1),
    )

    assert increments[0]["status"] == "no_reliable_pair"
    assert increments[0]["recommended_window"] is None
    assert increments[0]["daily_table"] is None


def test_rolling_window_rejects_wider_micro_preference() -> None:
    with pytest.raises(ValueError, match="prefer_shorter_window=True"):
        roll_macro_window(
            DATA_FILE,
            [1, 2, 3],
            active_window=("08:00", "20:00"),
            start_date="2024-01-07",
            candidate_horizons=["7 days"],
            config=WindowSelectionConfig(min_event_rate=5.0, min_windows=2),
            micro_config=MicroWindowRecommendationConfig(prefer_shorter_window=False),
            rolling_config=RollingWindowConfig(max_increments=1),
        )


def test_rolling_window_config_rejects_fractional_day_step() -> None:
    with pytest.raises(ValueError, match="whole number"):
        RollingWindowConfig(roll_step="12 hours")


def test_micro_window_recommendation_requires_a_macro_recommendation() -> None:
    result = recommend_optimal_micro_window(
        {"recommended_horizon": None, "selected_metrics": None}
    )
    assert result["recommended_window"] is None
    assert result["diagnostics"]["status"] == "no_recommended_concrete_macro_block"


def test_london_pipeline_selects_concrete_macro_then_pooled_micro() -> None:
    active = select_active_window(DATA_FILE)
    active_window = (active["active_window"]["start"], active["active_window"]["end"])
    tuning = tune_horizon_windows(
        DATA_FILE,
        ["3 days", "7 days", "14 days", "21 days"],
        [1, 2, 3],
        active_window=active_window,
        config=WindowSelectionConfig(min_windows=2, min_event_rate=5.0),
    )
    macro = recommend_optimal_horizon(
        tuning,
        config=HorizonRecommendationConfig(min_valid_horizons=5),
    )
    micro = recommend_optimal_micro_window(macro)

    assert macro["recommended_horizon"] == "21 days, 0:00:00"
    assert macro["selected_block"] is not None
    assert macro["recommended_start_date"] is not None
    assert macro["recommended_end_date"] is not None
    assert micro["recommended_window"] in {1, 2, 3}
    assert micro["selected_metrics"]["daily_batch_count"] == 21
    assert micro["selected_metrics"]["complete_windows_per_day"] == (
        12 // micro["recommended_window"]
    )
    assert micro["selected_metrics"]["pooled_observation_count"] == (
        21 * 12 // micro["recommended_window"]
    )


def test_active_window_screening_detects_london_operating_block() -> None:
    result = select_active_window(DATA_FILE)

    assert result["active_window"]["start"] == "08:00"
    assert result["active_window"]["end"] == "20:00"
    assert result["complete_day_count"] == 28
    assert result["inside_event_count"] == 6038
    assert result["outside_event_count"] == 0
    assert len(result["slot_audit"]) == 24


def test_predictive_evaluation_and_ledger_api() -> None:
    import numpy as np

    trajectories = sample_predictive_trajectories(
        [9.0, 10.0, 11.0],
        model_family="poisson",
        n_trajectories=20,
        seed=7,
    )
    assert trajectories.shape == (20, 3)
    assert np.all(trajectories >= 0)

    energy = compute_energy_score(trajectories, [10.0, 10.0, 10.0])
    assert energy["energy_score"] >= 0.0

    from scipy import stats

    cdf = np.asarray([
        [stats.poisson.cdf(observation, mean) for observation in range(40)]
        for mean in [9.0, 10.0, 11.0]
    ], dtype=float)
    pit = compute_randomized_pit([9.0, 10.0, 11.0], cdf, seed=3)
    assert len(pit["pit_values"]) == 3

    cumulative = compute_cumulative_diagnostics(trajectories, [9.0, 10.0, 11.0])
    assert len(cumulative["checkpoints"]) == 3

    ledger = report_bias_variance_ledger(
        np.asarray([[9.0, 10.0], [10.0, 12.0]]),
        np.asarray([[9.5, 10.0], [9.5, 11.0]]),
        np.asarray([[0.1, 0.2], [0.1, 0.2]]),
        np.asarray([[9.5, 10.0], [9.5, 11.0]]),
    )
    assert len(ledger["bucket_mse"]) == 2
    assert ledger["variance_model"] == "within_day_and_between_days"
    assert len(ledger["within_day_variance"]) == 2
    assert len(ledger["between_days_variance"]) == 2


def test_bias_variance_ledger_separates_empirical_and_model_components() -> None:
    ledger = report_bias_variance_ledger(
        np.asarray([[10.0], [12.0]]),
        np.asarray([[9.0], [11.0]]),
        within_day_variances=np.asarray([[1.0], [1.0]]),
        between_days_variances=np.asarray([[2.0], [2.0]]),
    )

    assert ledger["bucket_mse"] == [1.0]
    assert ledger["bias_squared"] == [1.0]
    assert ledger["empirical_residual_variance"] == [0.0]
    assert ledger["within_day_variance"] == [1.0]
    assert ledger["between_days_variance"] == [2.0]
    assert ledger["modeled_predictive_variance"] == [3.0]
    assert ledger["accounted_variance"] == [3.0]
    assert ledger["accounted_mse"] == [4.0]
    assert ledger["variance_accounting_ratio"] == [0.25]


def test_prequential_forecast_evaluation() -> None:
    import numpy as np

    observations = np.asarray([[9.0, 10.0], [10.0, 11.0]])
    trajectories = np.asarray([
        [[9.0, 10.0], [10.0, 11.0]],
        [[10.0, 11.0], [9.0, 12.0]],
    ])
    report = evaluate_prequential_forecasts(observations, trajectories)

    assert report["number_of_forecast_days"] == 2
    assert len(report["daily_energy_scores"]) == 2
    assert len(report["cumulative_mse"]) == 2


def test_export_fit_artifacts_writes_row_level_csv(tmp_path: Path) -> None:
    output_path = tmp_path / "fit_artifacts.csv"
    report = export_fit_artifacts(
        {
            "counts": [9.0, 11.0],
            "fitted_means": [10.0, 10.0],
            "fitted_log_standard_deviation": [0.1, 0.2],
            "markov_order": 1,
            "model_family": "poisson",
        },
        output_path=output_path,
    )
    assert report["number_of_rows"] == 2
    assert output_path.exists()


def test_plot_scale_dispersion_accepts_model_result(tmp_path: Path) -> None:
    model_result = {
        "window_size": 2,
        "model_family": "poisson",
        "fitted_means": [8.0, 10.0, 12.0],
        "diagnostics": {
            "pearson_dispersion": 1.05,
            "pearson_dispersion_lower": 0.75,
            "pearson_dispersion_upper": 1.25,
        },
    }
    output_path = tmp_path / "scale_dispersion.png"

    figure = plot_scale_dispersion(
        model_result=model_result,
        output_path=output_path,
    )

    assert output_path.exists()
    assert figure.axes[0].get_xlabel() == "Fitted conditional mean count (model scale)"
    assert figure.axes[0].get_ylabel() == "Held-out Pearson dispersion (phi_P)"
    assert len(figure.axes[0].collections) >= 1
    assert figure._count_ts_window_selector_scale_dispersion["dispersion_statistic"] == "held_out_pearson_phi_P"


def test_active_window_rejection_recommends_hurdle_model_with_audit() -> None:
    timestamps = [
        datetime(2024, 1, day, hour=8, minute=30)
        for day in range(1, 4)
    ]
    timestamps = [datetime(2024, 1, 1), *timestamps, datetime(2024, 1, 3, 23, 59, 59, 999999)]

    with pytest.raises(ActiveWindowSelectionError, match="hurdle or zero-inflated") as caught:
        select_active_window(
            timestamps,
            config=ActiveWindowConfig(min_active_window=timedelta(hours=2)),
        )

    assert caught.value.report["reason"] == "no_qualifying_contiguous_active_window"
    assert caught.value.report["recommended_model"] == "hurdle or zero-inflated count model"
    assert caught.value.report["slot_audit"]


def test_active_window_screening_reports_events_outside_selected_block() -> None:
    timestamps = [datetime(2024, 1, 1)]
    for day in range(1, 4):
        timestamps.extend(
            [
                datetime(2024, 1, day, 8, 15),
                datetime(2024, 1, day, 9, 15),
            ]
        )
    timestamps.extend(
        [
            datetime(2024, 1, 1, 6, 15),
            datetime(2024, 1, 3, 23, 59, 59, 999999),
        ]
    )

    result = select_active_window(timestamps)

    assert result["active_window"] == {
        "start": "08:00",
        "end": "10:00",
        "duration_seconds": 7200.0,
        "half_open": True,
    }
    assert result["inside_event_count"] == 6
    assert result["outside_event_count"] == 3
    assert result["outside_event_proportion"] == pytest.approx(1 / 3)
    assert result["outside_event_count_by_time_slot"]["06:00"] == 1


def test_default_day_reset_rejects_width_that_overflows_active_window() -> None:
    timestamps = [datetime(2024, 1, 1), datetime(2024, 1, 4)]
    for day in range(1, 4):
        for minute in range(0, 60, 10):
            timestamps.append(datetime(2024, 1, day, 8, minute))
            timestamps.append(datetime(2024, 1, day, 9, minute))
            timestamps.append(datetime(2024, 1, day, 10, minute))

    with pytest.raises(CandidateWindowError, match="daily divisibility"):
        evaluate_horizon(
            timestamps,
            [2],
            active_window=("08:00", "11:00"),
            config=WindowSelectionConfig(min_event_rate=1, min_windows=1),
        )


def test_full_day_active_window_uses_explicit_24_hour_end() -> None:
    timestamps = [
        datetime(2024, 1, day, hour)
        for day in range(1, 4)
        for hour in range(24)
    ]
    timestamps.append(datetime(2024, 1, 3, 23, 59, 59, 999999))

    active = select_active_window(timestamps)
    assert active["active_window"]["end"] == "24:00"

    evaluation = evaluate_horizon(
        timestamps,
        [24],
        active_window=("00:00", "24:00"),
        config=WindowSelectionConfig(min_event_rate=1, min_windows=2),
    )
    assert evaluation["candidate_windows"][0]["time_period_labels"] == ["00:00-24:00"]
