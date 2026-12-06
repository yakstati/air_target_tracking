"""Проверка датчика, ENU, угловых границ и независимости потоков."""
from dataclasses import replace
from math import atan2, cos, inf, nextafter, pi, sin
from pathlib import Path

import numpy as np
import pytest
import yaml

from air_target_tracking.config import ConfigError, load_config
from air_target_tracking.experiments.angle_sweep import standard_noise
from air_target_tracking.geometry import ENU, displacement, relative_horizontal_angle, spherical_to_enu, wrap_angle
from air_target_tracking.models.aircraft import AircraftState, ConstantSpeedAircraft
from air_target_tracking.models.target import GroundState
from air_target_tracking.sensors.measurement_model import Measurement, RangeAngleSensor, SensorConfig


@pytest.fixture
def cfg() -> SensorConfig:
    return SensorConfig(2, 0.03, 0.04, 0.1, 0.2)


@pytest.mark.parametrize("east,north,az", [(0, 1, 0), (1, 0, pi / 2), (0, -1, -pi),
                                           (-1, 0, -pi / 2), (-1, -1, -3 * pi / 4)])
def test_cardinal_azimuths(cfg: SensorConfig, east: int, north: int, az: float) -> None:
    site = ENU(10, -5, 9)
    target = GroundState(10 + east, -5 + north, 0, 1)
    sensor = RangeAngleSensor(replace(cfg, noise_enabled=False), np.random.default_rng(42))
    packet = sensor.sample(0, target, 9, site)
    assert packet.azimuth_rad == pytest.approx(az)
    assert packet.range_m == pytest.approx(np.hypot(east, north))
    assert packet.elevation_rad == 0


def test_analytic_observation_and_inverse(cfg: SensorConfig) -> None:
    site = ENU(7, 3, 20)
    truth = GroundState(10, 7, 5, 0)
    noiseless = replace(cfg, range_std_m=0, azimuth_std_rad=0, elevation_std_rad=0)
    packet = RangeAngleSensor(noiseless, np.random.default_rng(30)).sample(2, truth, 8, site)
    assert packet.range_m == 13
    assert packet.azimuth_rad == pytest.approx(atan2(3, 4))
    assert packet.elevation_rad == pytest.approx(atan2(-12, 5))
    offset = spherical_to_enu(packet.range_m, packet.azimuth_rad, packet.elevation_rad)
    assert (offset.east_m, offset.north_m, offset.up_m) == pytest.approx((3, 4, -12))


@pytest.mark.parametrize("value,expected", [
    (pi, -pi), (-pi, -pi), (3 * pi, -pi), (-3 * pi, -pi),
    (nextafter(pi, 0), nextafter(pi, 0)), (nextafter(-pi, 0), nextafter(-pi, 0)),
    (nextafter(pi, inf), nextafter(-pi, 0)), (nextafter(-pi, -inf), nextafter(pi, 0)),
])
def test_wrap_exact_and_adjacent_values(value: float, expected: float) -> None:
    assert wrap_angle(value) == expected


def test_relative_angle_is_horizontal_and_unsigned() -> None:
    for east in (1, -1):
        assert relative_horizontal_angle(0, ENU(east, 0, 1000), 5) == pi / 2
    assert relative_horizontal_angle(0, ENU(0, 1, 0), 5) == 0
    assert relative_horizontal_angle(0, ENU(0, -1, 0), 5) == pi
    near_pi = nextafter(pi, 0)
    assert relative_horizontal_angle(near_pi, ENU(0, -1, 0), 5) == pi - near_pi
    assert relative_horizontal_angle(pi - 0.01, ENU(-sin(0.01), -cos(0.01), 0), 5) == pytest.approx(0.02)
    assert relative_horizontal_angle(0, ENU(0, 0, -1), 5) is None
    assert relative_horizontal_angle(0, ENU(1, 0, 0), 0) is None
    assert relative_horizontal_angle(0, ENU(1, 0, 0), 5, min_horizontal_m=1) is None
    assert relative_horizontal_angle(0, ENU(1, 0, 0), 5, min_horizontal_speed_m_s=5) is None


@pytest.mark.parametrize("east,up,expected", [(0, 0, (None, None, None)), (0, -3, (3, None, None)),
                                             (0.1, 0, (None, None, None)),
                                             (0.2, 0, (0.2, None, None))])
def test_masks_and_linearization(cfg: SensorConfig, east: float, up: float, expected: tuple) -> None:
    sensor = RangeAngleSensor(cfg, np.random.default_rng(0))
    truth = GroundState(east, 0, 1, 0)
    site = ENU(0, 0, 0)
    packet = sensor.sample(0, truth, up, site, (0, 0, 0))
    assert packet == Measurement(0, *expected)
    predicted, matrix = sensor.linearize(0, truth, up, site)
    assert predicted == packet
    assert matrix.shape == (sum(channel is not None for channel in expected), 4)
    assert np.isfinite(matrix).all()


def test_jacobian_by_central_difference(cfg: SensorConfig) -> None:
    sensor = RangeAngleSensor(cfg, np.random.default_rng(0))
    site = ENU(-1, 4, 17)
    truth = GroundState(5, 12, 2, -5)
    _, matrix = sensor.linearize(0, truth, 3, site)
    for j, field in enumerate(("east_m", "north_m", "east_m_s", "north_m_s")):
        values = []
        h = 1e-5
        for delta in (-h, h):
            point = replace(truth, **{field: getattr(truth, field) + delta})
            z = sensor.sample(0, point, 3, site, (0, 0, 0))
            values.append(np.array([z.range_m, z.azimuth_rad, z.elevation_rad]))
        np.testing.assert_allclose(matrix[:, j], (values[1] - values[0]) / (2 * h), atol=1e-9)


def test_range_floor_and_angle_crossing(cfg: SensorConfig) -> None:
    sensor = RangeAngleSensor(cfg, np.random.default_rng(0))
    truth = GroundState(0, -2, 1, 0)
    z = sensor.sample(4, truth, 0, ENU(0, 0, 0), (-3, -1, 2))
    assert z.range_m == 0
    assert z.azimuth_rad == pytest.approx(pi - cfg.azimuth_std_rad)
    assert z.elevation_rad == 2 * cfg.elevation_std_rad


def test_generator_channels_scaling_and_replay(cfg: SensorConfig) -> None:
    sensor = RangeAngleSensor(cfg, np.random.default_rng(17))
    rows = np.random.default_rng(17).standard_normal((12, 3))
    truth, site = GroundState(3, 4, 0, 1), ENU(0, 0, 12)
    for k, row in enumerate(rows):
        z = sensor.sample(k, truth, 0, site)
        np.testing.assert_allclose([z.range_m, z.azimuth_rad, z.elevation_rad],
                                   [13 + cfg.range_std_m * row[0],
                                    atan2(3, 4) + cfg.azimuth_std_rad * row[1],
                                    atan2(-12, 5) + cfg.elevation_std_rad * row[2]])
        assert sensor.sample(k, truth, 0, site, row) == z


def test_masked_node_consumes_exactly_one_row(cfg: SensorConfig) -> None:
    first = RangeAngleSensor(cfg, np.random.default_rng(81))
    second = RangeAngleSensor(cfg, np.random.default_rng(81))
    truth, site = GroundState(0, 0, 0, 1), ENU(0, 0, 0)
    first.sample(0, truth, 0, site)
    second.sample(0, GroundState(0, 10, 0, 1), 0, site)
    other = ENU(2, 3, 4)
    assert first.sample(1, truth, 0, other) == second.sample(1, truth, 0, other)


def test_noise_switch_in_yaml_and_legacy_default(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[1] / "configs/default.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    working = tmp_path / "study.yaml"
    del data["sensor"]["noise_enabled"]
    working.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert load_config(working).sensor.noise_enabled is True
    data["sensor"]["noise_enabled"] = False
    working.write_text(yaml.safe_dump(data), encoding="utf-8")
    config = load_config(working)
    sensor = RangeAngleSensor(config.sensor, np.random.default_rng(42))
    assert sensor.sample(0, GroundState(3, 4, 1, 0), 0, ENU(0, 0, 0)).range_m == 5
    data["sensor"]["noise_enabled"] = "false"
    working.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="noise_enabled"):
        load_config(working)


@pytest.mark.parametrize("bad_row", [[0, 0], [0, 0, float("nan")], [[0, 0, 0]]])
def test_invalid_noise_row(cfg: SensorConfig, bad_row: list) -> None:
    sensor = RangeAngleSensor(cfg, np.random.default_rng(5))
    with pytest.raises(ValueError, match="standard_noise"):
        sensor.sample(3, GroundState(2, 1, 0, 0), 0, ENU(0, 0, 0), bad_row)


def test_full_grid_from_yaml() -> None:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml")
    program = cfg.scenarios[0].program
    plane = ConstantSpeedAircraft(cfg.aircraft.max_turn_rad_s)
    state = AircraftState(cfg.aircraft.position, program.initial_course_rad)
    table = standard_noise(cfg, repeat=0)

    def observe(seed: int) -> list[Measurement]:
        sensor = RangeAngleSensor(cfg.sensor, np.random.default_rng(seed))
        aircraft = state
        packets = []
        for k in range(cfg.grid.intervals + 1):
            time = cfg.grid.time_s(k)
            ground = cfg.target.state_at(time)
            packet = sensor.sample(k, ground, cfg.target.ground_up_m, aircraft.position)
            assert packet.step == k and packet.range_m is not None and packet.range_m >= 0
            assert -pi <= packet.azimuth_rad < pi
            packets.append(packet)
            if k < cfg.grid.intervals:
                aircraft = plane.advance(aircraft, cfg.aircraft.speed_m_s, 0, program.legs[0].flight_path_rad,
                                         cfg.grid.dt_s)
        return packets

    packets = observe(cfg.experiment.seed)
    assert packets == observe(cfg.experiment.seed)
    assert packets != observe(cfg.experiment.seed + 1)
    sensor = RangeAngleSensor(cfg.sensor, np.random.default_rng(9))
    with_table = sensor.sample(0, cfg.target.initial, cfg.target.ground_up_m, state.position, table[0])
    assert with_table.range_m == pytest.approx(displacement(state.position, cfg.target.position_at(0)).length_m
                                              + cfg.sensor.range_std_m * table[0, 0])
