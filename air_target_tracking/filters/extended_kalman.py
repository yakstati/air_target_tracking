"""Дискретный EKF. X=(E,N,U,vE,vN,vU), измерения (дальность, азимут, угол места)."""
from dataclasses import dataclass
from math import cos, isfinite, sin
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..geometry import ENU, displacement, spherical_to_enu, wrap_angle
from ..sensors.measurement_model import (
    Measurement, SensorConfig, ideal_measurement, position_jacobian,
)

Matrix = NDArray[np.float64]
Covariance = tuple[tuple[float, ...], ...]


class SpatialState(NamedTuple):
    """Три координаты ENU [м], затем три компоненты скорости [м/с]."""
    east_m: float
    north_m: float
    up_m: float
    east_m_s: float
    north_m_s: float
    up_m_s: float


class InitializationUnavailable(ValueError):
    """Положение пока нельзя восстановить по данному измерительному пакету."""


def _vector(value: ArrayLike, size: int, name: str) -> Matrix:
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name}: ожидается конечный вектор длины {size}")
    return result


def _symmetric(a: Matrix) -> Matrix:
    return a * 0.5 + a.T * 0.5


def _factor(covariance: Covariance) -> Matrix:
    """L для проверенной P=L Lᵀ, включая точные нулевые направления."""
    P = np.asarray(covariance)
    std = np.sqrt(P.diagonal())
    scale = np.where(std > 0, std, 1.0)
    corr = _symmetric(P / scale[:, None] / scale)
    values, vectors = np.linalg.eigh(corr)
    return (std[:, None] * vectors) * np.sqrt(np.maximum(values, 0.0))


def checked_covariance(value: ArrayLike, size: int) -> Covariance:
    """Проверить P и вернуть неизменяемые строки. Отсечь только отрицательную погрешность округления."""
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (size, size) or not np.isfinite(matrix).all():
        raise ValueError(f"covariance: ожидается конечная матрица {size}×{size}")
    diagonal = matrix.diagonal()
    if (diagonal < 0).any() or not np.array_equal(matrix, matrix.T):
        raise ValueError("covariance: проверьте симметрию и диагональ")
    active = diagonal > 0
    if np.any(matrix[~active] != 0):
        raise ValueError("covariance: ненулевая строка при нулевой дисперсии")
    if active.any():
        idx = np.ix_(active, active)
        scale = np.sqrt(diagonal[active])
        with np.errstate(over="ignore"):
            corr = matrix[idx] / scale[:, None] / scale
        tol = 32 * size * np.finfo(float).eps
        if np.max(np.abs(corr)) > 1 + tol:
            raise ValueError("covariance: недопустимая корреляция")
        eigenvalues, basis = np.linalg.eigh(_symmetric(corr))
        if eigenvalues[0] < -tol:
            raise ValueError("covariance: матрица не является положительно полуопределённой")
        if eigenvalues[0] < 0:
            corr = (basis * np.maximum(eigenvalues, 0.0)) @ basis.T
            matrix = matrix.copy()
            matrix[idx] = _symmetric((scale[:, None] * corr) * scale)
    if not np.isfinite(matrix).all():
        raise ValueError("covariance: переполнение при восстановлении масштаба")
    return tuple(tuple(map(float, row)) for row in matrix)


@dataclass(frozen=True, slots=True, init=False)
class Estimate:
    """Оценка в узле. Блоки 6×6 матрицы P имеют единицы м², м²/с и м²/с²."""
    step: int
    mean: SpatialState
    covariance: Covariance

    def __init__(self, step: int, mean: ArrayLike, covariance: ArrayLike) -> None:
        if type(step) is not int or step < 0:
            raise ValueError("step должен быть неотрицательным целым числом")
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "mean", SpatialState(*map(float, _vector(mean, 6, "X"))))
        object.__setattr__(self, "covariance", checked_covariance(covariance, 6))


@dataclass(frozen=True, slots=True, init=False)
class VelocityPrior:
    """Средняя скорость [м/с] и ковариация 3×3 [м²/с²] при старте по измерению."""
    mean_m_s: tuple[float, float, float]
    covariance: Covariance

    def __init__(self, mean_m_s: ArrayLike, covariance: ArrayLike) -> None:
        object.__setattr__(self, "mean_m_s", tuple(map(float, _vector(mean_m_s, 3, "v"))))
        object.__setattr__(self, "covariance", checked_covariance(covariance, 3))


@dataclass(frozen=True, slots=True)
class Innovation:
    """Доступные каналы (0=r, 1=α, 2=ε), невязка, H, R, S и K для одного пакета."""
    channels: tuple[int, ...]
    residual: Matrix
    H: Matrix
    R: Matrix
    S: Matrix
    K: Matrix


def _values(packet: Measurement) -> tuple[float | None, ...]:
    if type(packet.step) is not int or packet.step < 0:
        raise ValueError("Номер узла пакета должен быть неотрицательным целым числом")
    values = (packet.range_m, packet.azimuth_rad, packet.elevation_rad)
    if any(v is not None and not isfinite(v) for v in values):
        raise ValueError("Измерение содержит NaN/Inf; пропуски обозначаются None")
    if packet.range_m is not None and packet.range_m < 0:
        raise ValueError("Дальность должна быть неотрицательной")
    return values


def _gain(cross: Matrix, S: Matrix, residual: Matrix, roundoff: Matrix) -> Matrix:
    """Решить K S = P Hᵀ после приведения каналов с разными единицами к одному масштабу."""
    if not np.isfinite(S).all() or not np.isfinite(cross).all() or (S.diagonal() < 0).any():
        raise ValueError("Некорректная ковариация инновации")
    scales = np.sqrt(S.diagonal())
    scales[scales == 0] = 1.0
    normalized = _symmetric(S / scales[:, None] / scales)
    rhs = cross / scales
    eigenvalues, basis = np.linalg.eigh(normalized)
    tol = 32 * len(scales) * np.finfo(float).eps
    if eigenvalues[0] < -tol:
        raise ValueError("Ковариация инновации не положительно полуопределена")
    if eigenvalues[0] > tol:
        return np.linalg.solve(normalized, rhs.T).T / scales

    # Точные каналы (R=0) и уже известные компоненты (P=0) могут сделать S
    # вырожденной. Проверяем согласованность ограничений и используем только
    # подпространство с ненулевой неопределённостью. Джиттер не добавляется.
    supported = eigenvalues > tol
    null = basis[:, ~supported]
    scaled_residual = residual / scales
    allowed = np.abs(null).T @ (roundoff / scales + tol * np.abs(scaled_residual))
    if (np.abs(null.T @ scaled_residual) > allowed).any():
        raise ValueError("Измерение противоречит направлению с нулевой дисперсией")
    vectors = basis[:, supported]
    return (((rhs @ vectors) / eigenvalues[supported]) @ vectors.T) / scales


@dataclass(frozen=True, slots=True)
class ExtendedKalmanFilter:
    """EKF с известной позицией наблюдателя и изотропным белым ускорением [м²/с³]."""
    sensor: SensorConfig
    process_density_m2_s3: float

    def __post_init__(self) -> None:
        if not isfinite(self.process_density_m2_s3) or self.process_density_m2_s3 < 0:
            raise ValueError("Спектральная плотность ускорения должна быть конечной и ≥ 0")

    @property
    def R(self) -> Matrix:
        """Ковариация ошибок в пространстве измерений: м², рад², рад²."""
        sigma = np.array([self.sensor.range_std_m, self.sensor.azimuth_std_rad,
                          self.sensor.elevation_std_rad])
        variances = np.square(sigma)
        if not np.isfinite(variances).all():
            raise ValueError("Дисперсии измерений выходят за числовой диапазон")
        return np.diag(variances)

    def transition(self, dt_s: float) -> tuple[Matrix, Matrix]:
        """F и интеграл Q = ∫ [tI; I] qI [tI; I]ᵀ dt от 0 до dt_s."""
        if not isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s должно быть положительным и конечным")
        eye = np.eye(3)
        F = np.eye(6)
        F[:3, 3:] = dt_s * eye
        # q относится к непрерывному белому ускорению. Интегралы t², t, 1
        # дают блоки позиции, перекрёстной ковариации и скорости соответственно.
        vv = self.process_density_m2_s3 * dt_s
        pv = 0.5 * vv * dt_s
        pp = (vv / 3.0) * dt_s * dt_s
        if not all(map(isfinite, (vv, pv, pp))):
            raise ValueError("Шум процесса выходит за числовой диапазон")
        Q = np.block([[pp * eye, pv * eye], [pv * eye, vv * eye]])
        return F, Q

    def predict(self, previous: Estimate, dt_s: float) -> Estimate:
        """x⁻=F x⁺, P⁻=F P⁺ Fᵀ+Q. Среднее ускорение нулевое, случайные числа не нужны."""
        F, Q = self.transition(dt_s)
        mean = F @ previous.mean
        propagated = F @ _factor(previous.covariance)
        P = propagated @ propagated.T + Q
        return Estimate(previous.step + 1, mean, _symmetric(P))

    def linearize(self, prediction: Estimate, observer: ENU) -> tuple[Measurement, Matrix]:
        """h(x⁻) и H = [∂h/∂p, 0]. Координаты берём относительно наблюдателя.

        В обычной геометрии три строки ∂h/∂p равны
          r: (e/r, n/r, u/r);
          α: (n/ρ², −e/ρ², 0);
          ε: (−ue/(r²ρ), −un/(r²ρ), ρ/r²).
        ρ²=e²+n², r²=ρ²+u². Нулевые правые столбцы следуют из отсутствия
        мгновенного измерения скорости. Скорость корректируется через блок P_vp.
        Общая функция position_jacobian вычисляет производные только допустимых строк.
        """
        offset = displacement(observer, ENU(*prediction.mean[:3]))
        expected = ideal_measurement(prediction.step, offset, self.sensor)
        J = position_jacobian(offset, expected)
        return expected, np.column_stack((J, np.zeros_like(J)))

    def innovation(self, prediction: Estimate, packet: Measurement, observer: ENU) -> Innovation:
        """Пересечение масок, ν=z−h(x⁻), S=H P⁻ Hᵀ+R и K=P⁻ Hᵀ S⁻¹."""
        if packet.step != prediction.step:
            raise ValueError("Номера узлов измерения и прогноза должны совпадать")
        measured = _values(packet)
        expected, usable_H = self.linearize(prediction, observer)
        predicted = _values(expected)
        usable = [i for i, value in enumerate(predicted) if value is not None]
        rows = [row for row, i in enumerate(usable) if measured[i] is not None]
        channels = tuple(usable[row] for row in rows)
        H = usable_H[rows, :]
        R = self.R[np.ix_(channels, channels)]
        z = np.array([measured[i] for i in channels], dtype=float)
        h = np.array([predicted[i] for i in channels], dtype=float)
        residual = z - h
        for row, channel in enumerate(channels):
            if channel in (1, 2):
                residual[row] = wrap_angle(residual[row])
        L = _factor(prediction.covariance)
        projected = H @ L
        cross = L @ projected.T
        S = _symmetric(projected @ projected.T + R)
        precision = 64 * np.finfo(float).eps * np.maximum(1.0, np.maximum(np.abs(z), np.abs(h)))
        K = _gain(cross, S, residual, precision) if channels else np.empty((6, 0))
        return Innovation(channels, residual, H, R, S, K)

    def update(self, prediction: Estimate, packet: Measurement, observer: ENU) -> Estimate:
        """Коррекция среднего и форма Джозефа с симметризацией и контролем спектра P."""
        info = self.innovation(prediction, packet, observer)
        if not info.channels:
            return prediction
        mean = np.asarray(prediction.mean) + info.K @ info.residual
        # Форма Джозефа как сумма двух матриц Грама: B P Bᵀ + K R Kᵀ.
        # Это сохраняет знак малых дисперсий и при точных измерениях (R=0).
        L = _factor(prediction.covariance)
        prior_part = L - info.K @ (info.H @ L)  # B L, где B = I − K H
        if np.any(info.R.diagonal() == 0):
            # При точных ограничениях равные слагаемые могут погаситься.
            # Обнуляем остаток в пределах ошибки именно этого произведения,
            # без абсолютного порога на физические дисперсии состояния.
            magnitude = np.abs(L) + np.abs(info.K) @ (np.abs(info.H) @ np.abs(L))
            prior_part[np.abs(prior_part) <= 32 * np.finfo(float).eps * magnitude] = 0.0
        sensor_part = info.K * np.sqrt(info.R.diagonal())
        P = prior_part @ prior_part.T + sensor_part @ sensor_part.T
        return Estimate(prediction.step, mean, _symmetric(P))

    def initialize_from_measurement(self, velocity: VelocityPrior, packet: Measurement,
                                    observer: ENU) -> Estimate:
        """Первый полный пакет задаёт p и P_pp = J_inv R J_invᵀ. Повторно его не корректируют."""
        r, az, el = _values(packet)
        if r is None or az is None or el is None:
            raise InitializationUnavailable("Для инициализации нужен полный пакет")
        offset = spherical_to_enu(r, az, el)
        if r <= self.sensor.min_range_m or offset.horizontal_m <= self.sensor.min_horizontal_m:
            raise InitializationUnavailable("Геометрия первого пакета вырождена")
        mean = SpatialState(observer.east_m + offset.east_m,
                            observer.north_m + offset.north_m,
                            observer.up_m + offset.up_m, *velocity.mean_m_s)
        sa, ca, se, ce = sin(az), cos(az), sin(el), cos(el)
        # Столбцы J_inv — производные обратного ENU-преобразования по r, α, ε.
        J = np.array([[ce * sa, r * ce * ca, -r * se * sa],
                      [ce * ca, -r * ce * sa, -r * se * ca],
                      [se, 0.0, r * ce]])
        P = np.zeros((6, 6))
        P[:3, :3] = J @ self.R @ J.T
        P[3:, 3:] = velocity.covariance
        return Estimate(packet.step, mean, _symmetric(P))
