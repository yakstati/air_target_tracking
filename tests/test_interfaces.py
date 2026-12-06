"""Каждый незавершённый компонент импортируется и остаётся абстрактным."""
import inspect

import pytest

from air_target_tracking.analysis.plotting import ResultPlotter
from air_target_tracking.control.angle_controller import CourseController
from air_target_tracking.models.aircraft import AircraftModel
from air_target_tracking.sensors.measurement_model import MeasurementModel
from air_target_tracking.simulation.simulator import Simulator


@pytest.mark.parametrize("contract", [AircraftModel, MeasurementModel,
                                     CourseController, Simulator, ResultPlotter])
def test_contract(contract: type) -> None:
    assert inspect.isabstract(contract)
    with pytest.raises(TypeError):
        contract()
