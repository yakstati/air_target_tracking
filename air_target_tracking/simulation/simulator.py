"""Один эксперимент с заранее заданной программой полёта на общей сетке ENU."""
from abc import ABC, abstractmethod
from math import atan2, cos, pi

from ..config import AircraftConfig, ProjectConfig
from ..experiments.angle_sweep import repeat_generator
from ..filters.extended_kalman import Estimate, ExtendedKalmanFilter, InitializationUnavailable
from ..geometry import wrap_angle
from ..models.aircraft import AircraftState, ConstantSpeedAircraft
from ..sensors.measurement_model import RangeAngleSensor
from .results import FlightInterval, RunLog, Sample, SimulationResult
from .scenario import AngleScenario, FlightProgram, TimeGrid, CourseLeg


class Simulator(ABC):
    @abstractmethod
    def run(self, config: ProjectConfig, scenario: AngleScenario, repeat: int) -> RunLog:
        """Выполнить один опыт. При пропуске измерения сохраняется узел прогноза."""
        raise NotImplementedError


def _fly_program(aircraft: AircraftConfig, program: FlightProgram, grid: TimeGrid
                 ) -> tuple[list[AircraftState], tuple[FlightInterval, ...]]:
    """Рассчитать навигационную запись по командам программы до обработки измерений."""
    model = ConstantSpeedAircraft(aircraft.max_turn_rad_s)
    nav = AircraftState(aircraft.position, program.initial_course_rad)
    states = [nav]
    intervals = []
    if not program.legs or program.legs[0].first_step != 0:
        raise ValueError("Программа должна начинаться в узле 0")
    stops = [leg.first_step for leg in program.legs[1:]] + [grid.intervals]
    for leg, stop in zip(program.legs, stops, strict=True):
        if not leg.first_step < stop <= grid.intervals:
            raise ValueError("Неверные границы участка программы")
        course = wrap_angle(leg.course_rad)
        speed = (0.0 if abs(leg.flight_path_rad) == pi / 2
                 else aircraft.speed_m_s * cos(leg.flight_path_rad))
        for _ in range(leg.first_step, stop):
            error = wrap_angle(course - nav.course_rad)
            rate = model.limit_turn_rate(aircraft.gain_s_inv * error)
            intervals.append(FlightInterval(course, error, speed, rate))
            nav = model.advance(nav, aircraft.speed_m_s, rate, leg.flight_path_rad, grid.dt_s)
            states.append(nav)
    return states, tuple(intervals)


class ProgrammedFlightSimulator(Simulator):
    """Движение по программе курса и пассивная обработка измерений датчика."""

    def run(self, config: ProjectConfig, scenario: AngleScenario, repeat: int = 0) -> SimulationResult:
        """Сохранить K+1 состояний и пакетов, включая начальное и конечное наблюдения."""
        sensor = RangeAngleSensor(config.sensor, repeat_generator(config, repeat))
        # Направление движения цели в начальный момент.
        target = config.target.initial

        target_course = atan2(
            target.east_m_s,
            target.north_m_s
        )

        # Положительный угол — вправо, отрицательный — влево.
        sign = 1.0 if scenario.side == "right" else -1.0

        # Требуемый начальный курс самолёта.
        aircraft_course = wrap_angle(
            target_course - sign * scenario.nominal_rad
        )

        # Поворот всей программы относительно её исходного курса.
        course_shift = wrap_angle(
            aircraft_course - scenario.program.initial_course_rad
        )

        # Сохраняем структуру программы, но поворачиваем её направления.
        program = FlightProgram(
            initial_course_rad=aircraft_course,
            legs=tuple(
                CourseLeg(
                    leg.first_step,
                    wrap_angle(leg.course_rad + course_shift),
                    leg.flight_path_rad
                )
                for leg in scenario.program.legs
            )
        )

        # Рассчитываем движение самолёта по скорректированной программе.
        states, intervals = _fly_program(
            config.aircraft,
            program,
            config.grid
        )
        ekf = ExtendedKalmanFilter(config.sensor, config.filter.process_density_m2_s3)
        prior = config.filter.prior
        posterior = None
        samples = []
        truth_series = []
        for k, nav in enumerate(states):
            # Точное решение модели цели в узле k исключает накопление ошибки времени.
            truth = config.target.state_at(config.grid.time_s(k))
            packet = sensor.sample(k, truth, config.target.ground_up_m, nav.position)
            if posterior is not None:
                prediction = ekf.predict(posterior, config.grid.dt_s)
                posterior = ekf.update(prediction, packet, nav.position)
            elif isinstance(prior, Estimate):
                posterior = ekf.update(prior, packet, nav.position)
            else:
                try:
                    posterior = ekf.initialize_from_measurement(prior, packet, nav.position)
                except InitializationUnavailable:
                    posterior = None  # Следующий пакет может допускать инициализацию.
            samples.append(Sample(k, nav, packet, posterior))
            truth_series.append(truth)
        return SimulationResult(scenario.nominal_rad, repeat, tuple(samples), tuple(truth_series),
                                config, scenario.side, intervals)
