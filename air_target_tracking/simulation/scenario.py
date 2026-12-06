"""Неизменяемые условия опыта и единая сетка времени."""
from dataclasses import dataclass
from typing import Literal

AngleSide = Literal["right", "left"]


@dataclass(frozen=True, slots=True)
class TimeGrid:
    """K интервалов по dt_s [с]. Границы окна задаются индексами включительно."""
    dt_s: float
    intervals: int
    first_step: int
    last_step: int

    def time_s(self, step: int) -> float:
        """Время узла [с], включая последний узел K."""
        if type(step) is not int or not 0 <= step <= self.intervals:
            raise ValueError("Индекс узла вне сетки")
        return step * self.dt_s


@dataclass(frozen=True, slots=True)
class CourseLeg:
    """С начала интервала first_step действуют курс и угол наклона [рад]."""
    first_step: int
    course_rad: float
    flight_path_rad: float


@dataclass(frozen=True, slots=True)
class FlightProgram:
    """Начальный курс [рад] и упорядоченные участки независимой программы."""
    initial_course_rad: float
    legs: tuple[CourseLeg, ...]


@dataclass(frozen=True, slots=True)
class AngleScenario:
    """Метка номинального угла [рад] и заранее заданная программа курса."""
    nominal_rad: float
    program: FlightProgram
    side: AngleSide = "right"
