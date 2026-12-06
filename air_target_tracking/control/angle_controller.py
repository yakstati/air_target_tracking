"""Интерфейс регулятора программного курса из раздела 5 ТЗ."""
from abc import ABC, abstractmethod


class CourseController(ABC):
    """Уставку выдаёт независимая программа полёта. Углы от севера [рад]."""

    @abstractmethod
    def turn_rate(self, course_rad: float, reference_course_rad: float) -> float:
        """Команда угловой скорости [рад/с] на следующий интервал."""
        raise NotImplementedError
