"""Неизменяемые записи одного опыта и экспорт общей временной таблицы."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from ..config import ProjectConfig
from ..filters.extended_kalman import Estimate, SpatialState
from ..models.aircraft import AircraftState
from ..models.target import GroundState
from ..sensors.measurement_model import Measurement
from .scenario import AngleSide


@dataclass(frozen=True, slots=True)
class Sample:
    """Узел общей сетки. estimate=None допускается в ожидании инициализации."""
    step: int
    aircraft: AircraftState
    measurement: Measurement
    estimate: Estimate | None


@dataclass(frozen=True, slots=True)
class RunLog:
    """Узлы 0…K и проверочный эталон в том же порядке."""
    nominal_rad: float
    repeat: int
    samples: tuple[Sample, ...]
    reference: tuple[GroundState, ...]


@dataclass(frozen=True, slots=True)
class FlightInterval:
    """Программный курс и его ошибка [рад], скорость в плане [м/с], поворот [рад/с]."""
    reference_course_rad: float
    course_error_rad: float
    horizontal_speed_m_s: float
    applied_turn_rad_s: float


@dataclass(frozen=True, slots=True)
class SimulationResult(RunLog):
    """Полная запись опыта. Интервал k начинается в узле k и заканчивается в k+1."""
    config: ProjectConfig
    side: AngleSide
    intervals: tuple[FlightInterval, ...]

    def to_frame(self) -> pd.DataFrame:
        """Получить новую таблицу ENU в СИ. Повторный вызов использует сохранённые записи."""
        from ..analysis.angle_history import angle_history, recorded_angle

        speeds = [interval.horizontal_speed_m_s for interval in self.intervals]
        speeds.append(speeds[-1])  # В последнем узле используем входящую скорость.
        angles = angle_history(self, self.config, side=self.side, horizontal_speed_m_s=speeds,
                               applied_turn_rad_s=[i.applied_turn_rad_s for i in self.intervals])
        rows = []
        for sample, truth, speed in zip(self.samples, self.reference, speeds, strict=True):
            k = sample.step
            interval = self.intervals[k] if k < len(self.intervals) else None
            nav = sample.aircraft
            packet = sample.measurement
            true_angle, true_status = recorded_angle(nav, truth.east_m, truth.north_m,
                                                      speed, self.config)
            row = {
                "repeat": self.repeat,
                "aircraft_east_m": nav.position.east_m,
                "aircraft_north_m": nav.position.north_m,
                "aircraft_up_m": nav.position.up_m,
                "aircraft_course_rad": nav.course_rad,
                "aircraft_horizontal_speed_m_s": speed,
                "true_east_m": truth.east_m,
                "true_north_m": truth.north_m,
                "true_up_m": self.config.target.ground_up_m,
                "true_east_m_s": truth.east_m_s,
                "true_north_m_s": truth.north_m_s,
                "true_up_m_s": 0.0,
                "range_m": packet.range_m,
                "azimuth_rad": packet.azimuth_rad,
                "elevation_rad": packet.elevation_rad,
                "true_angle_rad": true_angle,
                "true_angle_status": true_status,
                "reference_course_rad": interval.reference_course_rad if interval else None,
                "course_error_rad": interval.course_error_rad if interval else None,
            }
            for field in SpatialState._fields:
                row[f"estimated_{field}"] = (
                    getattr(sample.estimate.mean, field) if sample.estimate is not None else None
                )
            rows.append(row)
        return pd.concat([angles, pd.DataFrame.from_records(rows)], axis="columns")

    def to_csv(self, destination: str | Path) -> None:
        """Сохранить UTF-8 CSV с заголовком. Пустое поле обозначает пропуск."""
        path = Path(destination)
        frame = self.to_frame()
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                newline="", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            frame.to_csv(temporary, index=False, encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
