"""Геометрия локальной ENU. Расстояния в метрах, углы в радианах."""
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, remainder, sin, tau


@dataclass(frozen=True, slots=True)
class ENU:
    """Координаты точки либо компоненты смещения в метрах."""
    east_m: float
    north_m: float
    up_m: float

    def __post_init__(self) -> None:
        if not all(map(isfinite, (self.east_m, self.north_m, self.up_m))):
            raise ValueError("Компоненты ENU должны быть конечными")

    @property
    def horizontal_m(self) -> float:
        """Длина горизонтальной проекции вектора [м]."""
        return hypot(self.east_m, self.north_m)

    @property
    def length_m(self) -> float:
        """Длина пространственного вектора [м]."""
        return hypot(self.east_m, self.north_m, self.up_m)


def displacement(origin: ENU, destination: ENU) -> ENU:
    """Вектор от origin к destination по осям восток, север, вверх."""
    return ENU(destination.east_m - origin.east_m,
               destination.north_m - origin.north_m,
               destination.up_m - origin.up_m)


def wrap_angle(angle_rad: float) -> float:
    """Привести конечный угол к полуинтервалу [−π, π)."""
    if not isfinite(angle_rad):
        raise ValueError("angle_rad должен быть конечным")
    # Без прибавления π, чтобы сохранить числа непосредственно слева от +π.
    principal = remainder(angle_rad, tau)
    return -pi if principal == pi else principal


def spherical_to_enu(range_m: float, azimuth_rad: float, elevation_rad: float) -> ENU:
    """Смещение [м]. Азимут от севера к востоку, угол места вверх от горизонта."""
    if not all(map(isfinite, (range_m, azimuth_rad, elevation_rad))) or range_m < 0:
        raise ValueError("Нужны конечные углы и неотрицательная конечная дальность")
    horizontal = 0.0 if abs(elevation_rad) == pi / 2 else range_m * cos(elevation_rad)
    return ENU(horizontal * sin(azimuth_rad), horizontal * cos(azimuth_rad),
               range_m * sin(elevation_rad))


def relative_horizontal_angle(course_rad: float, offset: ENU, horizontal_speed_m_s: float,
                              *, min_horizontal_m: float = 0.0,
                              min_horizontal_speed_m_s: float = 0.0) -> float | None:
    """Меньший угол [0, π] между курсом и смещением в плане, None при вырождении."""
    course = wrap_angle(course_rad)
    for value in (horizontal_speed_m_s, min_horizontal_m, min_horizontal_speed_m_s):
        if not isfinite(value) or value < 0:
            raise ValueError("Скорость и пороги должны быть конечными и неотрицательными")
    if offset.horizontal_m <= min_horizontal_m or horizontal_speed_m_s <= min_horizontal_speed_m_s:
        return None
    bearing = wrap_angle(atan2(offset.east_m, offset.north_m))
    low, high = sorted((course, bearing))
    # Две дуги окружности. Сумма у границы сохраняет малое расстояние через ±π.
    return min(high - low, (pi - high) + (low + pi))
