"""Послеполётная обработка подписанных горизонтальных углов по журналу EKF."""
from collections.abc import Sequence
from math import atan2, fsum, hypot, isfinite, pi, tau

import pandas as pd

from ..config import ProjectConfig
from ..geometry import wrap_angle
from ..models.aircraft import AircraftState
from ..simulation.results import RunLog
from ..simulation.scenario import AngleSide


def _arc(end: float, start: float) -> float:
    """Подписанная дуга от start к end для двух нормализованных углов [рад]."""
    diff = end - start
    # При пересечении границы простое вычитание может округлиться до целого
    # оборота. Складываем три исходных слагаемых с сохранением малой дуги.
    if diff >= pi:
        return wrap_angle(fsum((end, -start, -tau)))
    if diff <= -pi:
        return wrap_angle(fsum((end, -start, tau)))
    return diff


def recorded_angle(aircraft: AircraftState, east_m: float, north_m: float,
                   horizontal_speed_m_s: float, config: ProjectConfig) -> tuple[float | None, str]:
    """Подписанный угол [рад] в записи с известными горизонтальными координатами [м]."""
    if horizontal_speed_m_s <= config.experiment.min_horizontal_speed_m_s:
        return None, "no_track_direction"
    east = east_m - aircraft.position.east_m
    north = north_m - aircraft.position.north_m
    distance = hypot(east, north)
    if not isfinite(distance):
        raise ValueError("Горизонтальная дальность вне числового диапазона")
    if distance <= config.sensor.min_horizontal_m:
        return None, "no_horizontal_bearing"
    return _arc(wrap_angle(atan2(east, north)), aircraft.course_rad), "ok"


def angle_history(
    log: RunLog,
    config: ProjectConfig,
    *,
    side: AngleSide,
    horizontal_speed_m_s: Sequence[float],
    applied_turn_rad_s: Sequence[float],
) -> pd.DataFrame:
    """Собрать таблицу по завершённому опыту на узлах 0…K.

    log.nominal_rad — модуль заданного угла [0, π]. Справа от курса угол
    положителен. Горизонтальная путевая скорость [м/с] задана на K+1 узлах.
    Применённые скорости поворота [рад/с] берутся из записи K интервалов.
    Ошибка [рад] — кратчайшая дуга от оценённого угла к заданному.
    """
    if side not in ("right", "left"):
        raise ValueError("side должен быть right или left")
    if not 0.0 <= log.nominal_rad <= pi:
        raise ValueError("Модуль заданного угла должен лежать в [0, π]")
    desired = wrap_angle(log.nominal_rad if side == "right" else -log.nominal_rad)
    grid = config.grid
    count = grid.intervals + 1
    if len(log.samples) != count or len(horizontal_speed_m_s) != count:
        raise ValueError("Для каждого узла нужны запись и горизонтальная скорость")
    if len(applied_turn_rad_s) != grid.intervals or not all(map(isfinite, applied_turn_rad_s)):
        raise ValueError("Для каждого интервала нужна конечная записанная скорость поворота")

    angles: list[float | None] = []
    errors: list[float | None] = []
    statuses: list[str] = []
    for k, (sample, speed) in enumerate(zip(log.samples, horizontal_speed_m_s, strict=True)):
        estimate = sample.estimate
        if sample.step != k or (estimate is not None and estimate.step != k):
            raise ValueError("Индекс записи или оценки EKF расходится с сеткой")
        if not isfinite(speed) or speed < 0:
            raise ValueError("Горизонтальная скорость должна быть конечной и неотрицательной")

        angle = None
        if estimate is None:
            status = "no_estimate"
        else:
            angle, status = recorded_angle(sample.aircraft, estimate.mean.east_m,
                                           estimate.mean.north_m, speed, config)
        angles.append(angle)
        errors.append(None if angle is None else _arc(desired, angle))
        statuses.append(status)

    # В узле K исходящего интервала нет. Пропуск сохраняется и при экспорте.
    rates = pd.array([*applied_turn_rad_s, None], dtype="Float64")
    return pd.DataFrame({
        "step": range(count),
        "time_s": [grid.time_s(k) for k in range(count)],
        "side": side,
        "desired_angle_rad": desired,
        "estimated_angle_rad": pd.array(angles, dtype="Float64"),
        "error_rad": pd.array(errors, dtype="Float64"),
        "applied_turn_rad_s": rates,
        "turn_limit_exceeded": abs(rates) > config.aircraft.max_turn_rad_s,
        "angle_status": statuses,
    })
