"""Имитатор наблюдений и их линеаризация в локальной ENU."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import atan2, isfinite

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from ..geometry import ENU, displacement, wrap_angle
from ..models.target import GroundState


@dataclass(frozen=True, slots=True)
class SensorConfig:
    """СКО дальности [м] и углов [рад], пороги вырождения геометрии [м]."""
    range_std_m: float
    azimuth_std_rad: float
    elevation_std_rad: float
    min_range_m: float
    min_horizontal_m: float
    noise_enabled: bool = True

    def __post_init__(self) -> None:
        std = (self.range_std_m, self.azimuth_std_rad, self.elevation_std_rad)
        if not all(isfinite(s) and s >= 0 for s in std):
            raise ValueError("СКО датчика должны быть конечными и неотрицательными")
        for threshold in (self.min_range_m, self.min_horizontal_m):
            if not isfinite(threshold) or threshold <= 0:
                raise ValueError("Пороги геометрии должны быть положительными и конечными")
        if not isinstance(self.noise_enabled, bool):
            raise ValueError("noise_enabled должно быть логическим значением")


@dataclass(frozen=True, slots=True)
class Measurement:
    """Данные одного узла. None в канале обозначает пропуск."""
    step: int
    range_m: float | None
    azimuth_rad: float | None
    elevation_rad: float | None


class MeasurementModel(ABC):
    """Реализация получает SensorConfig при создании."""

    @abstractmethod
    def sample(self, step: int, truth: GroundState, ground_up_m: float, observer: ENU,
               standard_noise: tuple[float, float, float]) -> Measurement:
        """Сформировать пакет по эталону и трём безразмерным N(0,1)."""
        raise NotImplementedError

    @abstractmethod
    def linearize(self, step: int, estimate: GroundState, ground_up_m: float,
                  observer: ENU) -> tuple[Measurement, NDArray[np.float64]]:
        """Прогноз и H[m,4] для доступных строк в порядке дальность, азимут, угол места."""
        raise NotImplementedError


def ideal_measurement(step: int, offset: ENU, config: SensorConfig) -> Measurement:
    """Истинное или прогнозное показание для одного относительного вектора."""
    if type(step) is not int or step < 0:
        raise ValueError("step должен быть неотрицательным целым индексом")
    distance = offset.length_m
    if not isfinite(distance):
        raise ValueError("Дальность вне числового диапазона")
    if distance <= config.min_range_m:
        return Measurement(step, None, None, None)
    horizontal = offset.horizontal_m
    if horizontal <= config.min_horizontal_m:
        return Measurement(step, distance, None, None)
    azimuth = wrap_angle(atan2(offset.east_m, offset.north_m))
    elevation = atan2(offset.up_m, horizontal)
    return Measurement(step, distance, azimuth, elevation)


def position_jacobian(offset: ENU, expected: Measurement) -> NDArray[np.float64]:
    """Производные доступных каналов по координатам E,N,U в прогнозной точке.

    Пусть (e,n,u) — смещение, ρ=hypot(e,n), r=hypot(ρ,u).
    ∇r=(e,n,u)/r. Для азимута от севера α=atan2(e,n),
    dα=(n de − e dn)/ρ². Для угла места ε=atan2(u,ρ),
    dε=(ρ du − u dρ)/r², где dρ=(e de + n dn)/ρ.
    В нормированных компонентах не приходится явно возводить r или ρ в квадрат.
    """
    r = expected.range_m
    if r is None:
        return np.empty((0, 3))
    rows = [(offset.east_m / r, offset.north_m / r, offset.up_m / r)]
    if expected.azimuth_rad is not None:
        rho = offset.horizontal_m
        east, north = offset.east_m / rho, offset.north_m / rho
        vertical_factor = -(offset.up_m / r) / r
        rows.extend([(north / rho, -east / rho, 0.0),
                     (vertical_factor * east, vertical_factor * north, (rho / r) / r)])
    return np.asarray(rows)


@dataclass(slots=True)
class RangeAngleSensor(MeasurementModel):
    """Датчик с собственным переданным генератором. Эталон используется только в sample."""
    config: SensorConfig
    rng: Generator

    def sample(self, step: int, truth: GroundState, ground_up_m: float, observer: ENU,
               standard_noise: ArrayLike | None = None) -> Measurement:
        """Взять три N(0,1) из rng или из заранее заданной строки. Дальность ограничена снизу нулём."""
        offset = displacement(observer, truth.position_enu(ground_up_m))
        ideal = ideal_measurement(step, offset, self.config)
        # Расход генератора одинаков при любой геометрии и при выключенном шуме.
        if standard_noise is None:
            noise = self.rng.standard_normal(3)
        else:
            noise = np.asarray(standard_noise, dtype=float)
            if noise.shape != (3,) or not np.isfinite(noise).all():
                raise ValueError("standard_noise: ожидаются три конечных числа")
        if not self.config.noise_enabled or ideal.range_m is None:
            return ideal
        nr, na, ne = map(float, noise)
        raw_range = ideal.range_m + self.config.range_std_m * nr
        if not isfinite(raw_range):
            raise ValueError("Показание дальности вне числового диапазона")
        distance = max(0.0, raw_range)
        if ideal.azimuth_rad is None or ideal.elevation_rad is None:
            return Measurement(step, distance, None, None)
        azimuth = wrap_angle(ideal.azimuth_rad + self.config.azimuth_std_rad * na)
        elevation = ideal.elevation_rad + self.config.elevation_std_rad * ne
        if not isfinite(elevation):
            raise ValueError("Показание угла места вне числового диапазона")
        return Measurement(step, distance, azimuth, elevation)

    def linearize(self, step: int, estimate: GroundState, ground_up_m: float,
                  observer: ENU) -> tuple[Measurement, NDArray[np.float64]]:
        """Идеальные показания по оценке и H по E,N,vE,vN. Строки пропусков исключены."""
        offset = displacement(observer, estimate.position_enu(ground_up_m))
        ideal = ideal_measurement(step, offset, self.config)
        position = position_jacobian(offset, ideal)
        # Сохранён интерфейс четырёхмерной модели с заданной высотой.
        return ideal, np.column_stack((position[:, :2], np.zeros((len(position), 2))))
