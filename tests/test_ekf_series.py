"""Парная проверка точности на независимых реализациях приборного шума."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest

from air_target_tracking.filters.extended_kalman import Estimate, ExtendedKalmanFilter
from air_target_tracking.geometry import ENU, spherical_to_enu
from air_target_tracking.models.target import GroundState
from air_target_tracking.sensors.measurement_model import RangeAngleSensor, SensorConfig


@dataclass
class Trace:
    truth: np.ndarray
    raw: np.ndarray
    filtered: np.ndarray
    covariance: np.ndarray


def trajectory(seed: int) -> Trace:
    """64 отсчёта по 0,5 с. Измерители и EKF получают одну и ту же навигацию в узле."""
    cfg = SensorConfig(1.3, 0.025, 0.02, 0.01, 0.01)
    sensor = RangeAngleSensor(cfg, np.random.default_rng(seed))
    ekf = ExtendedKalmanFilter(cfg, process_density_m2_s3=0.0002)
    x = Estimate(0, [8, 44, 5, 0, 0, 0], np.diag([25, 25, 25, 1, 1, 1]))
    truth, raw, filtered, covariance = [], [], [], []
    for k in range(64):
        t = 0.5 * k
        site = ENU(-9 + 0.3*t, -4 + 0.6*t, 22)
        target = GroundState(12 + 0.7*t, 40 - 0.25*t, 0.7, -0.25)
        z = sensor.sample(k, target, 2, site)
        offset = spherical_to_enu(z.range_m, z.azimuth_rad, z.elevation_rad)
        raw.append([site.east_m + offset.east_m, site.north_m + offset.north_m, site.up_m + offset.up_m])
        if k > 0:
            x = ekf.predict(x, 0.5)
        x = ekf.update(x, z, site)
        truth.append([target.east_m, target.north_m, 2, .7, -.25, 0])
        filtered.append(x.mean)
        covariance.append(x.covariance)
    return Trace(np.array(truth), np.array(raw), np.array(filtered), np.array(covariance))


def rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(errors**2, axis=-1))))


def test_paired_convergence_and_accuracy() -> None:
    raw_errors, filtered_errors, start_velocity, end_velocity = [], [], [], []
    early_position, late_position = [], []
    for seed in range(32):
        trace = trajectory(seed)
        error = trace.filtered - trace.truth
        raw_errors.append(rmse(trace.raw[20:] - trace.truth[20:, :3]))
        filtered_errors.append(rmse(error[20:, :3]))
        early_position.append(rmse(error[:8, :3]))
        late_position.append(rmse(error[-16:, :3]))
        start_velocity.append(rmse(error[:8, 3:]))
        end_velocity.append(rmse(error[-16:, 3:]))
        np.testing.assert_array_equal(trace.covariance, trace.covariance.transpose(0,2,1))
        assert np.isfinite(trace.filtered).all() and np.isfinite(trace.covariance).all()
        assert np.linalg.eigvalsh(trace.covariance).min() >= -1e-12
    wins = np.count_nonzero(np.array(filtered_errors) < raw_errors)
    assert binomtest(wins, len(raw_errors), alternative="greater").pvalue < 0.001
    assert np.mean(np.square(filtered_errors)) < np.mean(np.square(raw_errors))
    assert np.mean(late_position) < np.mean(early_position) / 2
    assert np.mean(end_velocity) < np.mean(start_velocity) / 2


def test_seed_replays_every_estimate() -> None:
    first, second = trajectory(513), trajectory(513)
    np.testing.assert_array_equal(first.raw, second.raw)
    np.testing.assert_array_equal(first.filtered, second.filtered)
    np.testing.assert_array_equal(first.covariance, second.covariance)
    assert not np.array_equal(first.filtered, trajectory(514).filtered)
