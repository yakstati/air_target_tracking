"""Аналитические свойства EKF в 3D, маски, точные каналы и вырожденная геометрия."""
from dataclasses import replace
from math import atan2, pi, tau

import numpy as np
import pytest

from air_target_tracking.filters.extended_kalman import Estimate, ExtendedKalmanFilter, VelocityPrior
from air_target_tracking.geometry import ENU, wrap_angle
from air_target_tracking.sensors.measurement_model import Measurement, SensorConfig


@pytest.fixture
def ekf() -> ExtendedKalmanFilter:
    return ExtendedKalmanFilter(SensorConfig(1.5, 0.02, 0.04, 0.1, 0.2), 0.18)


def test_transition_predict_and_covariance(ekf: ExtendedKalmanFilter) -> None:
    dt, q = 1.7, ekf.process_density_m2_s3
    F, Q = ekf.transition(dt)
    I = np.eye(3)
    np.testing.assert_allclose(F, np.block([[I, dt * I], [0 * I, I]]))
    np.testing.assert_allclose(Q, np.kron([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], q * I))
    f2, q2 = ekf.transition(2 * dt)
    np.testing.assert_allclose(F @ F, f2)
    np.testing.assert_allclose(F @ Q @ F.T + Q, q2)
    old = Estimate(2, [10, 20, -8, 2, -3, 0.2], np.diag([4, 9, 1, 2, 1, 3]))
    prediction = ekf.predict(old, dt)
    assert prediction.step == 3
    np.testing.assert_allclose(prediction.mean, [13.4, 14.9, -7.66, 2, -3, .2])
    np.testing.assert_allclose(prediction.covariance, F @ old.covariance @ F.T + Q)


@pytest.mark.parametrize("offset", [(3., 4., -12.), (-2., -9., 7.), (0., -5., 0.)])
def test_spatial_jacobian_six_columns(ekf: ExtendedKalmanFilter, offset: tuple) -> None:
    site = ENU(8, 3, 6)
    mean = np.r_[np.array(offset) + [8, 3, 6], [1, -3, 0.7]]
    state = Estimate(1, mean, np.eye(6))
    predicted, H = ekf.linearize(state, site)
    e, n, u = offset
    np.testing.assert_allclose([predicted.range_m, predicted.azimuth_rad, predicted.elevation_rad],
                               [np.linalg.norm(offset), wrap_angle(atan2(e, n)), atan2(u, np.hypot(e, n))])
    numeric = np.empty((3, 6))
    for j in range(6):
        perturbation = 1e-5 * np.eye(6)[j]
        signals = []
        for perturbed in (mean + perturbation, mean - perturbation):
            p, _ = ekf.linearize(Estimate(1, perturbed, np.eye(6)), site)
            signals.append(np.array([p.range_m, p.azimuth_rad, p.elevation_rad]))
        difference = signals[0] - signals[1]
        difference[1] = wrap_angle(difference[1])
        numeric[:, j] = difference / 2e-5
    np.testing.assert_allclose(H, numeric, atol=4e-10)
    np.testing.assert_array_equal(H[:, 3:], 0)


def test_masked_update_matches_independent_reference(ekf: ExtendedKalmanFilter) -> None:
    old = Estimate(4, [4, 7, -1, 0, 0, 0], np.diag([3., 4, 6, 1, 2, 3]))
    pred = ekf.predict(old, 0.5)
    site = ENU(1, 3, 11)
    expected, H = ekf.linearize(pred, site)
    z = Measurement(5, expected.range_m + 0.8, None, expected.elevation_rad - 0.03)
    info = ekf.innovation(pred, z, site)
    assert info.channels == (0, 2)
    H = H[[0, 2]]
    R = np.diag([1.5**2, 0.04**2])
    P = np.asarray(pred.covariance)
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    np.testing.assert_allclose(info.S, S)
    np.testing.assert_allclose(info.R, R)
    np.testing.assert_allclose(info.K, K)
    np.testing.assert_allclose(info.residual, [0.8, -0.03])
    corrected = ekf.update(pred, z, site)
    np.testing.assert_allclose(corrected.mean, pred.mean + K @ info.residual)
    np.testing.assert_allclose(corrected.covariance, P - K @ S @ K.T, atol=5e-14)
    assert np.linalg.norm(np.asarray(corrected.mean[3:]) - pred.mean[3:]) > 0


def test_wrapped_innovations(ekf: ExtendedKalmanFilter) -> None:
    site = ENU(0, 0, 0)
    pred = Estimate(0, (0, -10, -5, 0, 0, 0), np.eye(6))
    expected, _ = ekf.linearize(pred, site)
    z = Measurement(0, None, pi - 0.02, expected.elevation_rad + tau + 0.01)
    info = ekf.innovation(pred, z, site)
    assert info.channels == (1, 2)
    np.testing.assert_allclose(info.residual, [-0.02, 0.01], atol=1e-14)


@pytest.mark.parametrize("coords, expected_channels", [
    ((0, 0, 0), ()), ((0, 0, .1), ()), ((.01, .01, 4), (0,)), ((0, 0, -4), (0,))
])
def test_undefined_geometry(ekf: ExtendedKalmanFilter, coords: tuple, expected_channels: tuple) -> None:
    site = ENU(0, 0, 0)
    pred = Estimate(0, (*coords, 1, 2, 3), np.eye(6))
    packet = Measurement(0, 4.1, 0.6, -1.2)
    info = ekf.innovation(pred, packet, site)
    assert info.channels == expected_channels
    assert info.K.shape == (6, len(expected_channels))
    out = ekf.update(pred, packet, site)
    if not expected_channels:
        assert out == pred
    assert np.isfinite(out.mean).all() and np.isfinite(out.covariance).all()
    assert ekf.update(pred, Measurement(0, None, None, None), site) == pred


def test_exact_measurements_zero_noise_and_singular_S(ekf: ExtendedKalmanFilter) -> None:
    exact = ExtendedKalmanFilter(replace(ekf.sensor, range_std_m=0, azimuth_std_rad=0,
                                         elevation_std_rad=0), 0)
    site = ENU(1, 3, 3)
    start = np.array([4., 7, -9, 1., 0.5, 0.25])
    x = Estimate(0, start, np.zeros((6, 6)))
    for k in range(21):
        if k:
            x = exact.predict(x, .5)
        truth = start[:3] + k * .5 * start[3:]
        e, n, u = truth - [1, 3, 3]
        packet = Measurement(k, np.linalg.norm([e,n,u]), atan2(e,n), atan2(u,np.hypot(e,n)))
        x = exact.update(x, packet, site)
        np.testing.assert_array_equal(x.mean[:3], truth)
        np.testing.assert_array_equal(x.mean[3:], start[3:])
        np.testing.assert_array_equal(x.covariance, np.zeros((6, 6)))
    with pytest.raises(ValueError, match="нулевой дисперсией"):
        exact.update(x, Measurement(x.step, 999, None, None), site)


def test_partial_rank_reduces_only_uncertain_coordinate(ekf: ExtendedKalmanFilter) -> None:
    exact = ExtendedKalmanFilter(replace(ekf.sensor, range_std_m=0, azimuth_std_rad=0,
                                         elevation_std_rad=0), 0)
    state = Estimate(0, [0, 10, 0, 0, 0, 0], np.diag([0, 1, 0, 0, 0, 0]))
    result = exact.update(state, Measurement(0, 11, 0, 0), ENU(0,0,0))
    assert result.mean.north_m == 11
    np.testing.assert_array_equal(result.covariance, np.zeros((6,6)))


def test_first_measurement_initialization(ekf: ExtendedKalmanFilter) -> None:
    v = VelocityPrior([1, 2, 3], np.diag([4, 5, 6]))
    site = ENU(10, -5, 8)
    packet = Measurement(3, 13, atan2(3,4), atan2(-12,5))
    result = ekf.initialize_from_measurement(v, packet, site)
    np.testing.assert_allclose(result.mean, [13,-1,-4,1,2,3])
    P = np.asarray(result.covariance)
    np.testing.assert_allclose(P[3:,3:], v.covariance)
    np.testing.assert_array_equal(P[3:,:3], 0)
    _, H = ekf.linearize(result, site)
    np.testing.assert_allclose(H @ P @ H.T, ekf.R, atol=1e-15)
    with pytest.raises(ValueError):
        ekf.initialize_from_measurement(v, Measurement(3,0,None,None), site)


@pytest.mark.parametrize("matrix", [np.eye(4), np.full((6,6), np.nan),
                                    np.diag([1,1,1,1,1,-1]), np.eye(6)+np.eye(6,k=1)])
def test_bad_covariance(matrix: np.ndarray) -> None:
    with pytest.raises(ValueError):
        Estimate(0, np.zeros(6), matrix)


def test_bad_input(ekf: ExtendedKalmanFilter) -> None:
    state = Estimate(0, np.ones(6), np.eye(6))
    for packet in [Measurement(1, 10, 0, 0), Measurement(0, None, float("nan"), 0)]:
        with pytest.raises(ValueError):
            ekf.update(state, packet, ENU(0,0,0))
    with pytest.raises(ValueError):
        ekf.predict(state, 0)


def test_exact_repeated_updates_with_uncertain_initial_covariance(ekf: ExtendedKalmanFilter) -> None:
    """Даже после исчерпания ранга P точные пакеты сохраняют известную траекторию."""
    exact = ExtendedKalmanFilter(replace(ekf.sensor, range_std_m=0, azimuth_std_rad=0,
                                         elevation_std_rad=0), 0)
    site = ENU(0, 0, 0)
    start = np.array([6, 7, 8, 1, .5, -.2])
    state = Estimate(0, start, np.eye(6))
    for k in range(60):
        if k:
            state = exact.predict(state, 1)
        p = start[:3] + k * start[3:]
        e, n, u = p
        r = np.linalg.norm(p)
        z = Measurement(k, r, atan2(e, n), atan2(u, np.hypot(e, n)))
        state = exact.update(state, z, site)
        np.testing.assert_allclose(state.mean[:3], p, atol=1e-12, rtol=0)
        np.testing.assert_allclose(state.mean[3:], start[3:], atol=1e-12, rtol=0)


def test_observations_estimate_unknown_vertical_velocity(ekf: ExtendedKalmanFilter) -> None:
    """Отдельный пространственный пример с изначально ошибочными U и vU."""
    site = ENU(2, 1, 18)
    ekf = ExtendedKalmanFilter(ekf.sensor, 0.0)
    state = Estimate(0, [11, 23, 1, 0, 0, 0], np.diag([9, 9, 36, 1, 1, 4]))
    for k in range(40):
        t = k * 0.5
        position = np.array([10 + t, 24 - .2*t, 5 + .4*t])
        e, n, u = position - [2, 1, 18]
        packet = Measurement(k, np.linalg.norm([e,n,u]), atan2(e,n), atan2(u,np.hypot(e,n)))
        if k:
            state = ekf.predict(state, 0.5)
        state = ekf.update(state, packet, site)
    assert abs(state.mean.up_m - position[2]) < 0.12
    assert abs(state.mean.up_m_s - .4) < 0.02
