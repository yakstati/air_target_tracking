"""Полная серия по ракурсам, paired noise и экспорт агрегированных результатов."""
from dataclasses import replace
from math import atan2, cos, sin
from pathlib import Path

import numpy as np
import pandas as pd

from air_target_tracking.config import load_config
from air_target_tracking.experiments.runner import _orient_scenario, run_series
from air_target_tracking.simulation.scenario import TimeGrid


ROOT = Path(__file__).resolve().parents[1]


def _config():
    cfg = load_config(ROOT / "configs/default.yaml")
    return replace(
        cfg,
        grid=TimeGrid(dt_s=1.0, intervals=2, first_step=0, last_step=2),
        experiment=replace(cfg.experiment, repeats=2, bootstrap_samples=200),
    )


def test_sweep_orients_each_program_to_the_requested_initial_angle() -> None:
    cfg = load_config(ROOT / "configs/default.yaml")
    target = cfg.target.position_at(0.0)
    east = target.east_m - cfg.aircraft.position.east_m
    north = target.north_m - cfg.aircraft.position.north_m
    target_bearing = atan2(east, north)

    for scenario in cfg.scenarios:
        oriented = _orient_scenario(cfg, scenario)
        actual = atan2(
            sin(target_bearing - oriented.program.initial_course_rad),
            cos(target_bearing - oriented.program.initial_course_rad),
        )
        desired = scenario.nominal_rad if scenario.side == "right" else -scenario.nominal_rad
        assert abs(atan2(sin(actual - desired), np.cos(actual - desired))) < 1e-12
        assert len(oriented.program.legs) == len(scenario.program.legs)
        for original, rotated in zip(scenario.program.legs, oriented.program.legs, strict=True):
            assert rotated.first_step == original.first_step
            assert rotated.flight_path_rad == original.flight_path_rad


def test_left_side_is_oriented_with_negative_signed_angle() -> None:
    from dataclasses import replace as dc_replace

    cfg = load_config(ROOT / "configs/default.yaml")
    scenario = dc_replace(cfg.scenarios[3], side="left")
    oriented = _orient_scenario(cfg, scenario)
    target = cfg.target.position_at(0.0)
    actual = atan2(
        sin(atan2(target.east_m, target.north_m) - oriented.program.initial_course_rad),
        np.cos(atan2(target.east_m, target.north_m) - oriented.program.initial_course_rad),
    )
    desired = -scenario.nominal_rad
    assert abs(atan2(sin(actual - desired), np.cos(actual - desired))) < 1e-12


def test_run_series_writes_trials_summary_and_plot(tmp_path: Path) -> None:
    cfg = _config()
    result = run_series(cfg, tmp_path / "sweep")

    assert len(result.per_run) == 10 * cfg.experiment.repeats
    assert len(result.summary) == 10
    assert result.per_run["rmse_accepted"].all()
    assert (result.per_run["estimate_coverage"] == 1.0).all()
    assert (result.summary["valid_repeats"] == cfg.experiment.repeats).all()
    assert result.summary["ci_low_m"].notna().all()
    assert (result.summary["ci_low_m"] <= result.summary["ci_high_m"]).all()

    run_dir = tmp_path / "sweep" / "runs"
    runs = list(run_dir.glob("*.csv"))
    assert len(runs) == 10 * cfg.experiment.repeats
    for nominal_deg in range(0, 181, 20):
        rows = pd.read_csv(run_dir / f"angle_{nominal_deg:03d}_repeat_000.csv")
        actual = float(rows.true_angle_rad.iloc[0])
        desired = np.deg2rad(nominal_deg)
        assert abs(np.arctan2(np.sin(actual - desired), np.cos(actual - desired))) < 1e-10
    metrics_path = tmp_path / "sweep" / "per_run_metrics.csv"
    summary_path = tmp_path / "sweep" / "summary.csv"
    plot_path = tmp_path / "sweep" / "rmse_by_angle.png"
    assert metrics_path.is_file() and summary_path.is_file() and plot_path.is_file()
    pd.testing.assert_frame_equal(pd.read_csv(metrics_path), result.per_run, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(summary_path), result.summary, check_dtype=False)


def test_same_repeat_uses_common_standard_noise_across_scenarios() -> None:
    from air_target_tracking.experiments.angle_sweep import standard_noise
    from air_target_tracking.sensors.measurement_model import RangeAngleSensor
    from air_target_tracking.simulation.simulator import ProgrammedFlightSimulator

    cfg = _config()
    simulator = ProgrammedFlightSimulator()
    noise = standard_noise(cfg, repeat=1)
    for scenario in (cfg.scenarios[0], cfg.scenarios[-1]):
        result = simulator.run(cfg, _orient_scenario(cfg, scenario), repeat=1)
        sensor = RangeAngleSensor(cfg.sensor, np.random.default_rng(42))
        for sample, truth, eps in zip(result.samples, result.reference, noise, strict=True):
            expected = sensor.sample(sample.step, truth, cfg.target.ground_up_m,
                                      sample.aircraft.position, eps)
            assert sample.measurement == expected


def test_series_is_reproducible_for_fixed_seed(tmp_path: Path) -> None:
    cfg = _config()
    first = run_series(cfg, tmp_path / "first", make_plot=False)
    second = run_series(cfg, tmp_path / "second", make_plot=False)
    pd.testing.assert_frame_equal(first.per_run, second.per_run)
    pd.testing.assert_frame_equal(first.summary, second.summary)
