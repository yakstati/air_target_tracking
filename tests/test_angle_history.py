"""Проверки геометрии и привязки послеполётного журнала к узлам времени."""
import csv
from dataclasses import replace
from math import atan2, cos, inf, nextafter, pi, radians, sin
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from air_target_tracking.analysis.angle_history import angle_history
from air_target_tracking.config import ProjectConfig, load_config
from air_target_tracking.filters.extended_kalman import Estimate, ExtendedKalmanFilter
from air_target_tracking.geometry import ENU
from air_target_tracking.models.aircraft import AircraftState
from air_target_tracking.models.target import GroundState
from air_target_tracking.sensors.measurement_model import Measurement
from air_target_tracking.simulation.scenario import TimeGrid
from air_target_tracking.simulation.simulator import RunLog, Sample


@pytest.fixture(scope="module")
def cfg() -> ProjectConfig:
    config = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml")
    return replace(config, grid=TimeGrid(dt_s=0.25, intervals=2, first_step=0, last_step=2))


def recorded(nominal: float, bearing: float, course: float = 0.0) -> RunLog:
    plane = AircraftState(ENU(7.0, -4.0, 20.0), course)
    state = (7 + 10 * sin(bearing), -4 + 10 * cos(bearing), 0, 0, 0, 0)
    samples = tuple(Sample(k, plane, Measurement(k, None, None, None),
                           Estimate(k, state, np.eye(6))) for k in range(3))
    return RunLog(nominal, 0, samples, (GroundState(7, 6, 0, 0),) * 3)


@pytest.mark.parametrize("deg", [0, 20, 60, 90, 120, 180])
@pytest.mark.parametrize("side,sign", [("right", 1), ("left", -1)])
def test_six_nominals_both_sides(
    cfg: ProjectConfig, deg: int, side: Literal["right", "left"], sign: int,
) -> None:
    # Курс на юг. При 180° линия визирования направлена ровно на север.
    actual = sign * radians(deg)
    log = recorded(radians(deg), 0.0 if deg == 180 else pi + actual, pi)
    rows = angle_history(log, cfg, side=side, horizontal_speed_m_s=[5] * 3,
                         applied_turn_rad_s=[0.0, 0.0])
    expected = -pi if deg == 180 else actual
    for column in ("estimated_angle_rad", "desired_angle_rad"):
        np.testing.assert_allclose(rows[column].to_numpy(dtype=float), expected, atol=1e-14)
    np.testing.assert_allclose(rows.error_rad.to_numpy(dtype=float), 0.0, atol=1e-14)
    assert rows.side.tolist() == [side] * 3


@pytest.mark.parametrize("side,measured,expected", [("right", -179, -2), ("left", 179, 2)])
def test_short_arc_across_cut(cfg: ProjectConfig, side: Literal["right", "left"],
                              measured: int, expected: int) -> None:
    rows = angle_history(recorded(radians(179), radians(measured)), cfg, side=side,
                         horizontal_speed_m_s=[5] * 3, applied_turn_rad_s=[0.0, 0.0])
    assert rows.error_rad.iloc[0] == pytest.approx(radians(expected))


def test_tiny_arc_at_south(cfg: ProjectConfig) -> None:
    # Курс непосредственно перед +π, оценённый азимут точно равен −π.
    course = nextafter(pi, 0.0)
    log = recorded(0, -pi, course)
    samples = tuple(replace(s, estimate=Estimate(s.step, [7, -14, 0, 0, 0, 0], np.eye(6)))
                    for s in log.samples)
    rows = angle_history(replace(log, samples=samples), cfg, side="right",
                         horizontal_speed_m_s=[5] * 3, applied_turn_rad_s=[0.0, 0.0])
    assert rows.estimated_angle_rad.iloc[0] == pi - course
    assert rows.error_rad.iloc[0] == course - pi


def test_uses_filter_output_independently_of_truth_and_raw_bearing(cfg: ProjectConfig) -> None:
    log = recorded(0, 0)
    first = log.samples[0]
    assert first.estimate is not None
    packet = Measurement(0, None, 0.1, None)
    ekf = ExtendedKalmanFilter(cfg.sensor, cfg.filter.process_density_m2_s3)
    estimate = ekf.update(first.estimate, packet, first.aircraft.position)
    log = replace(log, samples=(replace(first, estimate=estimate, measurement=packet),
                                *log.samples[1:]))
    args = dict(horizontal_speed_m_s=[5] * 3, applied_turn_rad_s=[0, 0])
    rows = angle_history(log, cfg, side="right", **args)
    expected = atan2(estimate.mean.east_m - 7, estimate.mean.north_m + 4)
    assert rows.estimated_angle_rad.iloc[0] == pytest.approx(expected)
    assert 0.0 < expected < 0.1
    elsewhere = replace(log, reference=(GroundState(-200, -300, 0, 0),) * 3)
    pd.testing.assert_frame_equal(rows, angle_history(elsewhere, cfg, side="right", **args))


def test_undefined_angles_leave_gaps(cfg: ProjectConfig) -> None:
    log = recorded(0, 0)
    first, middle, last = log.samples
    overhead = Estimate(2, [7, -4, 0, 0, 0, 0], np.zeros((6, 6)))
    log = replace(log, samples=(replace(first, estimate=None), middle,
                                replace(last, estimate=overhead)))
    rows = angle_history(log, cfg, side="left",
                         horizontal_speed_m_s=[5, cfg.experiment.min_horizontal_speed_m_s, 5],
                         applied_turn_rad_s=[0, 0])
    assert rows.angle_status.tolist() == ["no_estimate", "no_track_direction",
                                         "no_horizontal_bearing"]
    assert rows[["estimated_angle_rad", "error_rad"]].isna().all().all()
    assert len(rows) == cfg.grid.intervals + 1


def test_rates_on_intervals_limits_and_csv(cfg: ProjectConfig, tmp_path: Path) -> None:
    limit = cfg.aircraft.max_turn_rad_s
    rates = [-limit, nextafter(limit, inf)]
    rows = angle_history(recorded(0, 0), cfg, side="left",
                         horizontal_speed_m_s=[5] * 3, applied_turn_rad_s=rates)
    assert rows.time_s.tolist() == [0, 0.25, 0.5]
    assert rows.applied_turn_rad_s.iloc[:2].tolist() == rates
    assert rows.turn_limit_exceeded.iloc[:2].tolist() == [False, True]
    assert pd.isna(rows.applied_turn_rad_s.iloc[-1])
    assert pd.isna(rows.turn_limit_exceeded.iloc[-1])
    path = tmp_path / "angles.csv"
    rows.to_csv(path, index=False)
    with path.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert [float(row["applied_turn_rad_s"]) for row in saved[:-1]] == rates
    assert saved[-1]["applied_turn_rad_s"] == ""
    assert [row["turn_limit_exceeded"] for row in saved] == ["False", "True", ""]


@pytest.mark.parametrize("issue", ["side", "nominal", "rate_count", "rate_inf",
                                   "speed_count", "speed_nan", "sample_step", "estimate_step"])
def test_rejects_bad_records(cfg: ProjectConfig, issue: str) -> None:
    log = recorded(0, 0)
    speeds = [5.0] * 3
    rates = [0.0] * 2
    side = "left"
    if issue == "side":
        side = "unknown"
    elif issue == "nominal":
        log = replace(log, nominal_rad=-0.1)
    elif issue == "rate_count":
        rates.append(0.0)
    elif issue == "rate_inf":
        rates[0] = inf
    elif issue == "speed_count":
        speeds.pop()
    elif issue == "speed_nan":
        speeds[0] = float("nan")
    elif issue == "sample_step":
        log = replace(log, samples=log.samples[::-1])
    else:
        first = replace(log.samples[0], estimate=log.samples[1].estimate)
        log = replace(log, samples=(first, *log.samples[1:]))
    with pytest.raises(ValueError):
        angle_history(log, cfg, side=side, horizontal_speed_m_s=speeds,
                      applied_turn_rad_s=rates)
