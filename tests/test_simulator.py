"""Один эксперимент от YAML до CSV и согласованность модулей на границах сетки."""
from dataclasses import replace
from math import atan2, cos, hypot, pi, radians, sin
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from air_target_tracking.config import ConfigError, ProjectConfig, load_config
from air_target_tracking.experiments.angle_sweep import standard_noise
from air_target_tracking.filters.extended_kalman import ExtendedKalmanFilter, VelocityPrior
from air_target_tracking.models.target import GroundState
from air_target_tracking.sensors.measurement_model import RangeAngleSensor
from air_target_tracking.simulation.scenario import CourseLeg, FlightProgram
from air_target_tracking.simulation.simulator import ProgrammedFlightSimulator


def default_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs/default.yaml"


@pytest.fixture
def cfg() -> ProjectConfig:
    return load_config(default_path())


def test_cli_initial_conditions_through_csv(tmp_path: Path) -> None:
    data = yaml.safe_load(default_path().read_text(encoding="utf-8"))
    data["grid"].update(dt_s=0.5, intervals=4, last_step=3)
    data["aircraft"]["position_enu_m"] = [2, 3, 35]
    data["target"].update(state=[14, 6, -1, 0.5], ground_up_m=-2)
    data["filter"]["prior"]["state"] = [14, 6, -2, -1, 0.5, 0]
    data["programs"]["level"]["legs"].append(dict(first_step=1, course_rad=-0.6, flight_path_rad=0.2))
    data["scenarios"][1]["side"] = "left"
    data["sensor"]["noise_enabled"] = False
    config = tmp_path / "case.yaml"
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    csv_path = tmp_path / "опыт 1" / "run.csv"
    subprocess.run([sys.executable, "-m", "air_target_tracking.simulation", str(config),
                    "--nominal-deg", "20", "--repeat", "1", "--output", str(csv_path)],
                   cwd=default_path().parents[1], check=True, capture_output=True)
    rows = pd.read_csv(csv_path)
    assert rows.step.tolist() == list(range(5))
    np.testing.assert_array_equal(rows.time_s, [0, 0.5, 1, 1.5, 2])
    assert (rows.repeat == 1).all() and (rows.side == "left").all()
    np.testing.assert_allclose(rows.desired_angle_rad, -radians(20))
    np.testing.assert_allclose(rows.true_east_m, 14 - rows.time_s)
    np.testing.assert_allclose(rows.true_north_m, 6 + 0.5 * rows.time_s)
    for col, value in (("true_up_m", -2), ("true_east_m_s", -1),
                       ("true_north_m_s", 0.5), ("true_up_m_s", 0)):
        np.testing.assert_allclose(rows[col], value)
    for field in ("east_m", "north_m", "up_m", "east_m_s", "north_m_s", "up_m_s"):
        np.testing.assert_allclose(rows[f"estimated_{field}"], rows[f"true_{field}"], atol=1e-12)
    np.testing.assert_allclose(rows.aircraft_east_m[:2], [2, 2])
    np.testing.assert_allclose(rows.aircraft_north_m[:2], [3, 5.5])
    np.testing.assert_allclose(rows.aircraft_up_m, [35 + 2.5 * sin(0.2) * max(0, k-1) for k in range(5)])
    np.testing.assert_allclose(rows.aircraft_course_rad, [0, 0, -0.1, -0.2, -0.3])
    np.testing.assert_allclose(rows.applied_turn_rad_s[:-1], [0, -0.2, -0.2, -0.2])
    np.testing.assert_allclose(rows.course_error_rad[:-1], [0, -0.6, -0.5, -0.4])
    assert rows[["applied_turn_rad_s", "course_error_rad", "reference_course_rad"]].iloc[-1].isna().all()
    for row in rows.itertuples():
        e, n = row.true_east_m - row.aircraft_east_m, row.true_north_m - row.aircraft_north_m
        u = row.true_up_m - row.aircraft_up_m
        assert row.range_m == pytest.approx(hypot(e, n, u))
        assert row.azimuth_rad == pytest.approx(atan2(e, n))
        assert row.elevation_rad == pytest.approx(atan2(u, hypot(e, n)))
        relative = row.azimuth_rad - row.aircraft_course_rad
        assert row.true_angle_rad == pytest.approx(atan2(sin(relative), cos(relative)))
        assert row.estimated_angle_rad == pytest.approx(row.true_angle_rad)
        arc = row.desired_angle_rad - row.estimated_angle_rad
        assert row.error_rad == pytest.approx(atan2(sin(arc), cos(arc)))


def test_seed_repeat_and_common_noise(cfg: ProjectConfig) -> None:
    sim = ProgrammedFlightSimulator()
    result = sim.run(cfg, cfg.scenarios[0], 1)
    assert sim.run(cfg, cfg.scenarios[0], 1) == result
    same_route = sim.run(cfg, cfg.scenarios[-1], 1)
    assert result.samples == same_route.samples
    other = sim.run(cfg, cfg.scenarios[0], 0)
    assert result.samples[0].measurement != other.samples[0].measurement
    assert result.reference == other.reference
    assert [s.aircraft for s in result.samples] == [s.aircraft for s in other.samples]
    sensor = RangeAngleSensor(cfg.sensor, np.random.default_rng(42))
    noise = standard_noise(cfg, 1)
    for sample, truth, eps in zip(result.samples, result.reference, noise, strict=True):
        assert sample.measurement == sensor.sample(sample.step, truth, cfg.target.ground_up_m,
                                                   sample.aircraft.position, eps)


def test_late_initialization_uses_first_usable_packet_once(cfg: ProjectConfig) -> None:
    velocity = VelocityPrior([0, 0, 0], np.eye(3))
    cfg = replace(cfg, sensor=replace(cfg.sensor, noise_enabled=False),
                  target=replace(cfg.target, initial=GroundState(0, 0, 1, 0)),
                  filter=replace(cfg.filter, prior=velocity))
    result = ProgrammedFlightSimulator().run(cfg, cfg.scenarios[0])
    zero, first, second = result.samples[:3]
    assert zero.measurement.range_m is not None and zero.measurement.azimuth_rad is None
    assert zero.estimate is None
    ekf = ExtendedKalmanFilter(cfg.sensor, cfg.filter.process_density_m2_s3)
    initialized = ekf.initialize_from_measurement(velocity, first.measurement, first.aircraft.position)
    assert first.estimate == initialized and initialized.step == 1
    assert second.estimate == ekf.update(ekf.predict(initialized, cfg.grid.dt_s),
                                         second.measurement, second.aircraft.position)
    table = result.to_frame()
    assert table.angle_status.iloc[0] == "no_estimate" and pd.isna(table.error_rad.iloc[0])
    assert table.true_angle_status.iloc[0] == "no_horizontal_bearing"
    assert table.angle_status.iloc[1] == "ok"


@pytest.mark.parametrize("wait_for_packet", [True, False])
def test_completely_missing_measurements(cfg: ProjectConfig, wait_for_packet: bool) -> None:
    prior = VelocityPrior([0, 0, 0], np.eye(3)) if wait_for_packet else cfg.filter.prior
    cfg = replace(cfg, filter=replace(cfg.filter, prior=prior),
                  sensor=replace(cfg.sensor, min_range_m=1e5))
    result = ProgrammedFlightSimulator().run(cfg, cfg.scenarios[0])
    rows = result.to_frame()
    assert len(rows) == cfg.grid.intervals + 1 and rows.range_m.isna().all()
    if wait_for_packet:
        assert rows.estimated_east_m.isna().all() and rows.true_angle_rad.notna().all()
    else:
        assert result.samples[0].estimate == prior
        assert [s.estimate.step for s in result.samples] == list(range(len(rows)))


def test_vertical_leg_and_terminal_velocity(cfg: ProjectConfig) -> None:
    program = FlightProgram(0, (CourseLeg(0, 0, 0), CourseLeg(2, 0, pi / 2)))
    result = ProgrammedFlightSimulator().run(cfg, replace(cfg.scenarios[0], program=program))
    rows = result.to_frame()
    assert (rows.aircraft_horizontal_speed_m_s.iloc[2:] == 0).all()
    assert rows.true_angle_rad.iloc[2:].isna().all() and rows.error_rad.iloc[2:].isna().all()
    assert (rows.true_angle_status.iloc[2:] == "no_track_direction").all()


def test_saved_data_reusable_without_simulation(cfg: ProjectConfig, tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    result = ProgrammedFlightSimulator().run(cfg, cfg.scenarios[1])
    def forbid(*args: object, **kwargs: object) -> None:
        pytest.fail("Повторное обращение к модели при экспорте")
    monkeypatch.setattr(ExtendedKalmanFilter, "update", forbid)
    monkeypatch.setattr(RangeAngleSensor, "sample", forbid)
    first = result.to_frame()
    first.loc[0, "true_east_m"] = -1000
    path = tmp_path / "run.csv"
    result.to_csv(path)
    assert pd.read_csv(path).true_east_m.iloc[0] == cfg.target.initial.east_m


def test_invalid_side_in_yaml(tmp_path: Path) -> None:
    data = yaml.safe_load(default_path().read_text(encoding="utf-8"))
    data["scenarios"][0]["side"] = "up"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="side"):
        load_config(path)
