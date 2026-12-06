"""Проверки конфигурации через публичную точку загрузки."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from math import degrees, pi
from pathlib import Path

import pytest
import yaml

from air_target_tracking.config import ConfigError, load_config, main
from air_target_tracking.filters.extended_kalman import VelocityPrior

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def document() -> dict:
    return yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))


def write_config(folder: Path, data: dict) -> Path:
    path = folder / "test.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_default() -> None:
    config = load_config(DEFAULT)
    assert [degrees(case.nominal_rad) for case in config.scenarios] == pytest.approx(range(0, 181, 20))
    assert config.grid.time_s(0) == 0
    assert config.grid.time_s(10) == 10
    assert config.scenarios[-1].nominal_rad == pi
    with pytest.raises(FrozenInstanceError):
        config.experiment.seed = 2  # type: ignore[misc]
    with pytest.raises(ValueError):
        config.grid.time_s(11)


@pytest.mark.parametrize(("section", "key", "invalid"), [
    ("grid", "dt_s", 0), ("grid", "dt_s", True), ("grid", "dt_s", float("inf")),
    ("grid", "intervals", 1.2), ("grid", "first_step", 11), ("grid", "last_step", 11),
    ("aircraft", "position_enu_m", [0, 0, 0]), ("aircraft", "gain_s_inv", 2),
    ("aircraft", "speed_m_s", -1), ("target", "state", [1, 1, 0, 0]),
    ("sensor", "range_std_m", 0), ("sensor", "azimuth_std_rad", float("nan")),
    ("filter", "process_density_m2_s3", -0.5), ("experiment", "seed", True),
    ("experiment", "repeats", 1), ("experiment", "angle_tolerance_rad", pi/18),
    ("experiment", "min_coverage", 1.1), ("experiment", "family_alpha", 1.0),
    ("sensor", "range_std_deg", 1),
])
def test_bad_parameter(document: dict, tmp_path: Path, section: str, key: str, invalid: object) -> None:
    document[section][key] = invalid
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, document))


def test_duplicate_key(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.yaml"
    path.write_text("grid: 1\ngrid: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="повторный ключ"):
        load_config(path)


@pytest.mark.parametrize("text", ["[", "grid: !unknown 0", "[]", "", "grid: {}"])
def test_invalid_document(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


@pytest.mark.parametrize("matrix", [
    [[1]], [[1, 0], [1, 1]], [[1, 2], [2, 1]], [[-1, 0], [0, 1]],
    [[0, 1.0e-12], [1.0e-12, 1.0e12]], [[1.0e20, 2], [2, 1.0e-20]]
])
def test_velocity_prior_rejects_bad_covariance(document: dict, tmp_path: Path, matrix: list) -> None:
    document["filter"]["prior"] = {"mode": "first_full_measurement", "velocity_m_s": [0, 0],
                                    "covariance": matrix}
    with pytest.raises(ConfigError, match="covariance"):
        load_config(write_config(tmp_path, document))


def test_singular_valid_covariance(document: dict, tmp_path: Path) -> None:
    document["filter"]["prior"] = {"mode": "first_full_measurement", "velocity_m_s": [1, 0],
                                    "covariance": [[1, 1], [1, 1]]}
    assert isinstance(load_config(write_config(tmp_path, document)).filter.prior, VelocityPrior)


@pytest.mark.parametrize("error", ["repeat", "missing", "unknown", "bad_start", "duplicate_start",
                                    "last_node", "ground_crossing", "inclination"])
def test_scenario_checks(document: dict, tmp_path: Path, error: str) -> None:
    cases = document["scenarios"]
    legs = document["programs"]["level"]["legs"]
    if error == "repeat":
        cases[-1]["nominal_deg"] = 20
    elif error == "missing":
        cases.pop()
    elif error == "unknown":
        cases[0]["program"] = "missing"
    elif error == "bad_start":
        legs[0]["first_step"] = 1
    elif error == "duplicate_start":
        legs.append(dict(legs[0]))
    elif error == "last_node":
        legs.append(dict(legs[0], first_step=10))
    elif error == "inclination":
        legs[0]["flight_path_rad"] = pi
    else:
        legs[0]["flight_path_rad"] = -pi/2
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, document))


def test_independent_programs(document: dict, tmp_path: Path) -> None:
    other = deepcopy(document["programs"]["level"])
    other["legs"].append({"first_step": 4, "course_rad": -0.5, "flight_path_rad": 0.1})
    document["programs"]["other"] = other
    document["scenarios"][0]["program"] = "other"
    cfg = load_config(write_config(tmp_path, document))
    assert len(cfg.scenarios[0].program.legs) == 2
    assert len(cfg.scenarios[1].program.legs) == 1


def test_cli_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(DEFAULT)]) == 0
    assert "Сценариев: 10" in capsys.readouterr().out
    assert main([str(tmp_path / "absent.yaml")]) == 2
    assert "Ошибка конфигурации" in capsys.readouterr().err


def test_legacy_filter_state_lift_keeps_correlations(document: dict, tmp_path: Path) -> None:
    import numpy as np

    document["target"]["ground_up_m"] = -7.0
    covariance = np.array([[4, 1, .2, 0], [1, 5, 0, -.3], [.2, 0, 3, 0], [0, -.3, 0, 2]])
    document["filter"]["prior"] = {"mode": "independent", "state": [11., 2., .1, -.2],
                                    "covariance": covariance.tolist()}
    prior = load_config(write_config(tmp_path, document)).filter.prior
    np.testing.assert_array_equal(prior.mean, (11, 2, -7, .1, -.2, 0))
    indices = [0, 1, 3, 4]
    matrix = np.asarray(prior.covariance)
    np.testing.assert_array_equal(matrix[np.ix_(indices, indices)], covariance)
    np.testing.assert_array_equal(matrix[[2, 5]], 0)


def test_native_three_component_velocity_prior(document: dict, tmp_path: Path) -> None:
    document["filter"]["prior"] = {"mode": "first_full_measurement", "velocity_m_s": [1, 2, -3],
                                    "covariance": [[1, 0, 0], [0, 5, 1], [0, 1, 2]]}
    prior = load_config(write_config(tmp_path, document)).filter.prior
    assert prior.mean_m_s == (1, 2, -3)
    assert prior.covariance[2][1] == 1
