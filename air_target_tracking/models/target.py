"""Эталон прямолинейного равномерного движения на плоской поверхности."""
from dataclasses import dataclass
from math import isfinite

from ..geometry import ENU


@dataclass(frozen=True, slots=True)
class GroundState:
    """E, N в метрах и горизонтальные компоненты скорости в м/с."""
    east_m: float
    north_m: float
    east_m_s: float
    north_m_s: float

    def __post_init__(self) -> None:
        if not all(map(isfinite, (self.east_m, self.north_m, self.east_m_s, self.north_m_s))):
            raise ValueError("Координаты и скорость должны быть конечными")

    def position_enu(self, ground_up_m: float) -> ENU:
        """Пространственная точка [м] на известной отметке поверхности."""
        return ENU(self.east_m, self.north_m, ground_up_m)


def state_at(initial: GroundState, time_s: float) -> GroundState:
    """Аналитическое состояние через time_s секунд от начала опыта."""
    if not isfinite(time_s) or time_s < 0:
        raise ValueError("time_s должно быть конечным и неотрицательным")
    return GroundState(initial.east_m + time_s * initial.east_m_s,
                       initial.north_m + time_s * initial.north_m_s,
                       initial.east_m_s, initial.north_m_s)


@dataclass(frozen=True, slots=True)
class GroundTarget:
    """Начальное состояние и фиксированная высота над началом ENU [м]."""
    initial: GroundState
    ground_up_m: float

    def __post_init__(self) -> None:
        if not isfinite(self.ground_up_m):
            raise ValueError("ground_up_m должно быть конечным")

    def state_at(self, time_s: float) -> GroundState:
        """Горизонтальные координаты и скорость через time_s секунд."""
        return state_at(self.initial, time_s)

    def position_at(self, time_s: float) -> ENU:
        """Трёхмерная позиция на том же временном узле."""
        return self.state_at(time_s).position_enu(self.ground_up_m)
