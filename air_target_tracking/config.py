"""Строгая загрузка YAML. После чтения все угловые величины заданы в радианах."""
import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite, pi, radians, sin
from pathlib import Path
import sys

import numpy as np
import yaml
from yaml.nodes import MappingNode

from .filters.extended_kalman import Covariance, Estimate, VelocityPrior, checked_covariance
from .geometry import ENU
from .models.target import GroundState, GroundTarget as GroundConfig
from .sensors.measurement_model import SensorConfig
from .simulation.scenario import AngleScenario, CourseLeg, FlightProgram, TimeGrid


class ConfigError(ValueError):
    """Некорректный файл конфигурации."""


@dataclass(frozen=True, slots=True)
class AircraftConfig:
    """Начальная позиция [м], скорость [м/с], усиление [1/с], предел [рад/с]."""
    position: ENU
    speed_m_s: float
    gain_s_inv: float
    max_turn_rad_s: float


@dataclass(frozen=True, slots=True)
class FilterConfig:
    """Спектральная плотность белого ускорения [м²/с³] и независимый приор."""
    process_density_m2_s3: float
    prior: Estimate | VelocityPrior


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Счётчики и вероятности безразмерны, допуск [рад], порог скорости [м/с]."""
    seed: int
    repeats: int
    angle_tolerance_rad: float
    min_coverage: float
    min_horizontal_speed_m_s: float
    family_alpha: float
    bootstrap_samples: int


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Общие параметры и десять независимо заданных сценариев."""
    grid: TimeGrid
    aircraft: AircraftConfig
    target: GroundConfig
    sensor: SensorConfig
    filter: FilterConfig
    experiment: ExperimentConfig
    scenarios: tuple[AngleScenario, ...]


class _UniqueLoader(yaml.SafeLoader):
    """SafeLoader с обнаружением повторных ключей до преобразования в dict."""

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict:
        seen: set[str] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node)
            if not isinstance(key, str) or key in seen:
                raise ConfigError(f"Строка {key_node.start_mark.line + 1}: неверный или повторный ключ {key!r}")
            seen.add(key)
        return super().construct_mapping(node, deep)


def _mapping(value: object, path: str) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: ожидается словарь")
    return value


def _fields(value: object, path: str, keys: str) -> dict:
    data = _mapping(value, path)
    expected = set(keys.split())
    if missing := expected - data.keys():
        raise ConfigError(f"{path}: отсутствуют поля {sorted(missing)}")
    if extra := data.keys() - expected:
        raise ConfigError(f"{path}: неизвестные поля {sorted(extra)}")
    return data


def _number(value: object, path: str) -> float:
    if type(value) not in (int, float):
        raise ConfigError(f"{path}: ожидается число")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ConfigError(f"{path}: число вне диапазона") from exc
    if not isfinite(result):
        raise ConfigError(f"{path}: ожидается конечное число")
    return result


def _positive(data: dict, key: str) -> float:
    result = _number(data[key], key)
    if result <= 0:
        raise ConfigError(f"{key}: ожидается положительное число")
    return result


def _count(value: object, path: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{path}: ожидается целое число от {minimum}")
    return value


def _vector(value: object, size: int, path: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != size:
        raise ConfigError(f"{path}: ожидается список длины {size}")
    return tuple(_number(item, path) for item in value)


def _covariance(value: object, size: int) -> Covariance:
    if not isinstance(value, list) or len(value) != size:
        raise ConfigError(f"covariance: ожидается матрица {size}×{size}")
    rows = tuple(_vector(row, size, "covariance") for row in value)
    try:
        return checked_covariance(rows, size)
    except ValueError as exc:
        raise ConfigError(f"filter.prior.covariance: {exc}") from exc


def _read_filter(value: object, ground_up_m: float) -> FilterConfig:
    data = _fields(value, "filter", "process_density_m2_s3 prior")
    q = _number(data["process_density_m2_s3"], "process_density_m2_s3")
    if q < 0:
        raise ConfigError("process_density_m2_s3: ожидается q ≥ 0")
    prior = _mapping(data["prior"], "filter.prior")
    mode = prior.get("mode")
    if mode == "independent":
        _fields(prior, "filter.prior", "mode state covariance")
        state = prior["state"]
        if isinstance(state, list) and len(state) == 4:
            # В старой модели высота поверхности была известна, vU=0 точно.
            en_state = _vector(state, 4, "filter.prior.state")
            initial = np.array([en_state[0], en_state[1], ground_up_m, en_state[2], en_state[3], 0])
            covariance = np.zeros((6, 6))
            idx = [0, 1, 3, 4]
            covariance[np.ix_(idx, idx)] = _covariance(prior["covariance"], 4)
        else:
            initial = _vector(state, 6, "filter.prior.state")
            covariance = _covariance(prior["covariance"], 6)
        return FilterConfig(q, Estimate(0, initial, covariance))
    if mode == "first_full_measurement":
        _fields(prior, "filter.prior", "mode velocity_m_s covariance")
        v = prior["velocity_m_s"]
        if isinstance(v, list) and len(v) == 2:
            east, north = _vector(v, 2, "velocity_m_s")
            covariance = np.zeros((3, 3))
            covariance[:2, :2] = _covariance(prior["covariance"], 2)
            return FilterConfig(q, VelocityPrior((east, north, 0.0), covariance))
        return FilterConfig(q, VelocityPrior(_vector(v, 3, "velocity_m_s"),
                                             _covariance(prior["covariance"], 3)))
    raise ConfigError("filter.prior.mode: independent или first_full_measurement")


def _read_grid(value: object) -> TimeGrid:
    data = _fields(value, "grid", "dt_s intervals first_step last_step")
    grid = TimeGrid(_positive(data, "dt_s"), _count(data["intervals"], "intervals", 1),
                    _count(data["first_step"], "first_step"), _count(data["last_step"], "last_step"))
    if not grid.first_step <= grid.last_step <= grid.intervals:
        raise ConfigError("grid: окно должно принадлежать узлам 0…intervals")
    try:
        duration = grid.time_s(grid.intervals)
    except OverflowError as exc:
        raise ConfigError("grid: длительность вне диапазона") from exc
    if not isfinite(duration):
        raise ConfigError("grid: длительность вне диапазона")
    return grid


def _read_program(value: object, name: str, grid: TimeGrid, aircraft: AircraftConfig,
                  ground_up_m: float) -> FlightProgram:
    data = _fields(value, name, "initial_course_rad legs")
    if not isinstance(data["legs"], list) or not data["legs"]:
        raise ConfigError(f"{name}.legs: ожидается непустой список")
    legs: list[CourseLeg] = []
    for raw in data["legs"]:
        item = _fields(raw, f"{name}.legs", "first_step course_rad flight_path_rad")
        start = _count(item["first_step"], "first_step")
        if not legs and start != 0:
            raise ConfigError(f"{name}.legs: первый участок должен начинаться с нуля")
        if start >= grid.intervals or (legs and start <= legs[-1].first_step):
            raise ConfigError(f"{name}.legs: начала участков должны возрастать и быть меньше K")
        gamma = _number(item["flight_path_rad"], "flight_path_rad")
        if abs(gamma) > pi / 2:
            raise ConfigError("flight_path_rad: ожидается угол в пределах ±π/2")
        legs.append(CourseLeg(start, _number(item["course_rad"], "course_rad"), gamma))
    altitude = aircraft.position.up_m
    ends = [leg.first_step for leg in legs[1:]] + [grid.intervals]
    for leg, stop in zip(legs, ends, strict=True):
        altitude += aircraft.speed_m_s * sin(leg.flight_path_rad) * ((stop - leg.first_step) * grid.dt_s)
        if not isfinite(altitude) or altitude <= ground_up_m:
            raise ConfigError(f"{name}.legs: проверьте высоту на конце участка")
    return FlightProgram(_number(data["initial_course_rad"], "initial_course_rad"), tuple(legs))


def _read_experiment(value: object) -> ExperimentConfig:
    data = _fields(value, "experiment", "seed repeats angle_tolerance_rad min_coverage "
                   "min_horizontal_speed_m_s family_alpha bootstrap_samples")
    tolerance = _positive(data, "angle_tolerance_rad")
    coverage = _positive(data, "min_coverage")
    alpha = _positive(data, "family_alpha")
    if tolerance >= pi / 18 or coverage > 1 or alpha >= 1:
        raise ConfigError("experiment: требуется допуск < π/18, min_coverage ≤ 1 и family_alpha < 1")
    return ExperimentConfig(_count(data["seed"], "seed"), _count(data["repeats"], "repeats", 2),
                            tolerance, coverage, _positive(data, "min_horizontal_speed_m_s"), alpha,
                            _count(data["bootstrap_samples"], "bootstrap_samples", 2))


def load_config(path: str | Path) -> ProjectConfig:
    """Прочитать UTF-8 YAML, проверить схему, физические условия и связи секций."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            raw = yaml.load(stream, Loader=_UniqueLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    data = _fields(raw, "config", "grid aircraft target sensor filter experiment programs scenarios")
    grid = _read_grid(data["grid"])
    ac = _fields(data["aircraft"], "aircraft", "position_enu_m speed_m_s gain_s_inv max_turn_rad_s")
    aircraft = AircraftConfig(ENU(*_vector(ac["position_enu_m"], 3, "position_enu_m")),
                              _positive(ac, "speed_m_s"), _positive(ac, "gain_s_inv"),
                              _positive(ac, "max_turn_rad_s"))
    tg = _fields(data["target"], "target", "state ground_up_m")
    state = GroundState(*_vector(tg["state"], 4, "target.state"))
    target = GroundConfig(state, _number(tg["ground_up_m"], "ground_up_m"))
    if hypot(state.east_m_s, state.north_m_s) == 0:
        raise ConfigError("target.state: объект должен двигаться")
    if aircraft.position.up_m <= target.ground_up_m:
        raise ConfigError("position_enu_m: самолёт должен быть выше поверхности")
    if not 0 < aircraft.gain_s_inv * grid.dt_s < 2:
        raise ConfigError("gain_s_inv: требуется 0 < gain_s_inv × dt_s < 2")

    keys = "range_std_m azimuth_std_rad elevation_std_rad min_range_m min_horizontal_m"
    sensor_data = dict(_mapping(data["sensor"], "sensor"))
    noise_enabled = sensor_data.pop("noise_enabled", True)
    if not isinstance(noise_enabled, bool):
        raise ConfigError("sensor.noise_enabled: ожидается true или false")
    _fields(sensor_data, "sensor", keys)
    sensor = SensorConfig(**{key: _positive(sensor_data, key) for key in keys.split()},
                          noise_enabled=noise_enabled)
    programs = {name: _read_program(spec, name, grid, aircraft, target.ground_up_m)
                for name, spec in _mapping(data["programs"], "programs").items()}
    cases = data["scenarios"]
    if not isinstance(cases, list):
        raise ConfigError("scenarios: ожидается список")
    scenarios = []
    labels = []
    for case in cases:
        item = dict(_mapping(case, "scenarios"))
        side = item.pop("side", "right")
        if side not in ("right", "left"):
            raise ConfigError("scenarios.side: ожидается right или left")
        _fields(item, "scenarios", "nominal_deg program")
        label = _number(item["nominal_deg"], "nominal_deg")
        name = item["program"]
        if not isinstance(name, str) or name not in programs:
            raise ConfigError(f"scenarios.program: неизвестная программа {name!r}")
        labels.append(label)
        scenarios.append(AngleScenario(radians(label), programs[name], side))
    if sorted(labels) != list(range(0, 181, 10)):       ######### 1
        raise ConfigError("scenarios.nominal_deg: нужны 0, 10, …, 180 ровно по одному разу")
    return ProjectConfig(grid, aircraft, target, sensor, _read_filter(data["filter"], target.ground_up_m),
                         _read_experiment(data["experiment"]), tuple(scenarios))


def main(argv: Sequence[str] | None = None) -> int:
    """Консольная проверка файла. Код 0 при успехе, 2 при ошибке."""
    parser = argparse.ArgumentParser(description="Проверка конфигурации учебной модели")
    parser.add_argument("config", type=Path, help="путь к YAML")
    args = parser.parse_args(argv)
    try:
        project = load_config(args.config)
    except ConfigError as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return 2
    print(f"Конфигурация корректна. Сценариев: {len(project.scenarios)}, "
          f"узлов: {project.grid.intervals + 1}, повторов: {project.experiment.repeats}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
