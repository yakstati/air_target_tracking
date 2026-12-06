"""Независимые аналитические проверки пространственного движения."""
from math import cos, nextafter, pi, sin, sqrt

import numpy as np
import pytest

from air_target_tracking.geometry import ENU, displacement
from air_target_tracking.models.aircraft import AircraftState, ConstantSpeedAircraft
from air_target_tracking.models.target import GroundState, GroundTarget


@pytest.mark.parametrize("heading, gamma, expected", [
    (0, 0, (0, 20, 0)), (pi / 2, 0, (20, 0, 0)), (pi, 0, (0, -20, 0)),
    (-pi / 2, 0, (-20, 0, 0)), (0, pi / 6, (0, 10 * sqrt(3), 10)),
    (0, -pi / 6, (0, 10 * sqrt(3), -10)), (0.8, pi / 2, (0, 0, 20))
])
def test_straight_displacement(heading: float, gamma: float, expected: tuple) -> None:
    start = AircraftState(ENU(1.0, -2.0, 3.0), heading)
    end = ConstantSpeedAircraft(0.5).advance(start, 5, 0, gamma, 4)
    move = displacement(start.position, end.position)
    assert (move.east_m, move.north_m, move.up_m) == pytest.approx(expected)
    assert move.length_m == pytest.approx(5 * 4)
    assert end.course_rad == start.course_rad


@pytest.mark.parametrize("sign", [1, -1])
def test_quarter_circle_with_saturated_turn_and_climb(sign: int) -> None:
    model = ConstantSpeedAircraft(0.5)
    initial = AircraftState(ENU(7, 9, 20), 0)
    gamma, speed, dt = pi / 6, 12, pi
    result = model.advance(initial, speed, sign * 50, gamma, dt)
    radius = speed * cos(gamma) / 0.5
    assert result.position.east_m == pytest.approx(7 + sign * radius)
    assert result.position.north_m == pytest.approx(9 + radius)
    assert result.position.up_m == pytest.approx(20 + speed * dt * sin(gamma))
    assert result.course_rad == pytest.approx(sign * pi / 2)


def test_multiple_steps_cross_south() -> None:
    model = ConstantSpeedAircraft(1)
    start = AircraftState(ENU(0, 0, 0), pi - 0.1)
    end = model.advance(start, 15, 0.3, -0.15, 1)
    assert end.course_rad == pytest.approx(-pi + 0.2)
    part = start
    for _ in range(10):
        part = model.advance(part, 15, 0.3, -0.15, 0.1)
    assert displacement(end.position, part.position).length_m < 1e-12
    assert part.course_rad == pytest.approx(end.course_rad)


def test_vanishing_turn_rate() -> None:
    initial = AircraftState(ENU(0, 0, 0), 0)
    end = ConstantSpeedAircraft(1).advance(initial, 10, 1e-14, 0, 1)
    assert end.position.north_m == pytest.approx(10)
    assert end.position.east_m == pytest.approx(5e-14, abs=1e-26)


@pytest.mark.parametrize("v,omega,gamma,dt", [
    (0, 0, 0, 1), (10, float("inf"), 0, 1), (10, 0, nextafter(pi / 2, pi), 1),
    (10, 0, 0, 0), (10, 0, 0, -1)
])
def test_rejects_bad_step(v: float, omega: float, gamma: float, dt: float) -> None:
    with pytest.raises(ValueError):
        ConstantSpeedAircraft(1).advance(AircraftState(ENU(0, 0, 1), 0), v, omega, gamma, dt)


def test_target_velocity_and_fixed_height_across_grid() -> None:
    target = GroundTarget(GroundState(6, -2, -3, 4), -7)
    for time in np.linspace(0, 1.5, 7):
        state = target.state_at(time)
        assert (state.east_m_s, state.north_m_s) == (-3, 4)
        assert target.position_at(time) == ENU(6 - 3 * time, -2 + 4 * time, -7)
        assert target.position_at(time + 0.25).east_m - state.east_m == -3 * 0.25
