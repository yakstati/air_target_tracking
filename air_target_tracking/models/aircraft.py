"""Пространственная кинематика самолёта на общей сетке ENU."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite, pi, sin

from ..geometry import ENU, spherical_to_enu, wrap_angle


@dataclass(frozen=True, slots=True)
class AircraftState:
    """Положение антенны в ENU [м], курс от севера по часовой стрелке [рад]."""
    position: ENU
    course_rad: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "course_rad", wrap_angle(self.course_rad))


class AircraftModel(ABC):
    @abstractmethod
    def advance(self, state: AircraftState, speed_m_s: float, turn_rate_rad_s: float,
                flight_path_rad: float, dt_s: float) -> AircraftState:
        """Перенести состояние на dt_s при постоянных команде и наклоне."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class ConstantSpeedAircraft(AircraftModel):
    """Точный шаг при постоянных V [м/с], γ [рад] и ограниченной ω [рад/с]."""
    max_turn_rad_s: float

    def __post_init__(self) -> None:
        if not isfinite(self.max_turn_rad_s) or self.max_turn_rad_s <= 0:
            raise ValueError("max_turn_rad_s должно быть положительным и конечным")

    def limit_turn_rate(self, requested_rad_s: float) -> float:
        """Применённая угловая скорость [рад/с] с учётом симметричного ограничения."""
        if not isfinite(requested_rad_s):
            raise ValueError("Запрошенная угловая скорость должна быть конечной")
        return max(-self.max_turn_rad_s, min(requested_rad_s, self.max_turn_rad_s))

    def advance(self, state: AircraftState, speed_m_s: float, turn_rate_rad_s: float,
                flight_path_rad: float, dt_s: float) -> AircraftState:
        """Интегрировать от t до t+dt. Положительная ω поворачивает курс к востоку от севера."""
        if not all(map(isfinite, (speed_m_s, turn_rate_rad_s, flight_path_rad, dt_s))):
            raise ValueError("Параметры движения должны быть конечными")
        if speed_m_s <= 0 or dt_s <= 0 or abs(flight_path_rad) > pi / 2:
            raise ValueError("Требуются V > 0, dt > 0 и |γ| ≤ π/2")
        omega = self.limit_turn_rate(turn_rate_rad_s)
        delta = omega * dt_s
        if not isfinite(delta):
            raise ValueError("Приращение курса вне числового диапазона")
        half = delta / 2
        # Горизонтальная хорда = дуга × sin(Δψ/2)/(Δψ/2). Вертикаль от ω не зависит.
        sinc = 1.0 if half == 0 else sin(half) / half
        travel = spherical_to_enu(speed_m_s * dt_s, state.course_rad + half, flight_path_rad)
        p = state.position
        end = ENU(p.east_m + sinc * travel.east_m, p.north_m + sinc * travel.north_m,
                  p.up_m + travel.up_m)
        return AircraftState(end, state.course_rad + delta)
