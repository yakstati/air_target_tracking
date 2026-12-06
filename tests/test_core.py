"""Математика реально включённых функций и свойства плана эксперимента."""
from dataclasses import replace
from math import pi
from pathlib import Path

import numpy as np
import pytest

from air_target_tracking.analysis.metrics import horizontal_rmse_m
from air_target_tracking.config import load_config
from air_target_tracking.experiments.angle_sweep import plan, standard_noise
from air_target_tracking.geometry import ENU, displacement, wrap_angle
from air_target_tracking.models.target import GroundState, state_at


def test_geometry() -> None:
    assert displacement(ENU(1, 2, 3), ENU(2, 4, 1)) == ENU(1, 2, -2)
    assert wrap_angle(pi) == -pi
    assert wrap_angle(2*pi + 0.1) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        wrap_angle(float("inf"))


def test_target_motion() -> None:
    initial = GroundState(1, 2, -3, 4)
    assert state_at(initial, 0) == initial
    assert state_at(initial, 2) == GroundState(-5, 10, -3, 4)
    with pytest.raises(ValueError):
        state_at(initial, -1)


def test_horizontal_rmse() -> None:
    assert horizontal_rmse_m([[3, 4]], [[0, 0]]) == 5
    assert horizontal_rmse_m([[3, 4], [0, 0]], [[0, 0], [0, 0]]) == pytest.approx(5/np.sqrt(2))


@pytest.mark.parametrize(("estimate", "truth"), [
    ([], []), ([[0, 1]], [[2, 0], [0, 1]]), ([[1, np.nan]], [[0, 0]]), ([[1]], [[1]])
])
def test_rmse_rejects_bad_tables(estimate: list, truth: list) -> None:
    with pytest.raises(ValueError):
        horizontal_rmse_m(estimate, truth)


def test_paired_experiments() -> None:
    path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = load_config(path)
    trials = list(plan(cfg))
    assert len({(t.scenario.nominal_rad, t.repeat) for t in trials}) == 10 * cfg.experiment.repeats
    noise = standard_noise(cfg, trials[0].repeat)
    assert noise.shape == (cfg.grid.intervals + 1, 3)
    np.testing.assert_array_equal(noise, standard_noise(cfg, trials[9].repeat))
    reordered = replace(cfg, scenarios=tuple(reversed(cfg.scenarios)))
    np.testing.assert_array_equal(noise, standard_noise(reordered, 0))
    assert not np.array_equal(noise, standard_noise(cfg, 1))
    changed = replace(cfg, experiment=replace(cfg.experiment, seed=cfg.experiment.seed + 1))
    assert not np.array_equal(noise, standard_noise(changed, 0))
    with pytest.raises(ValueError):
        standard_noise(cfg, cfg.experiment.repeats)
