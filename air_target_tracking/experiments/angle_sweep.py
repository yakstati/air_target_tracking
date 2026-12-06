"""План парных повторов на независимых программах полёта."""
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..config import ProjectConfig
from ..simulation.scenario import AngleScenario


@dataclass(frozen=True, slots=True)
class Trial:
    """Индексы сценария и повтора. Физические величины задаёт конфигурация."""
    scenario: AngleScenario
    repeat: int


def plan(config: ProjectConfig) -> Iterator[Trial]:
    """Перечислить все пары сценарий–повтор без запуска моделирования."""
    for repeat in range(config.experiment.repeats):
        for scenario in config.scenarios:
            yield Trial(scenario, repeat)


def repeat_generator(config: ProjectConfig, repeat: int) -> np.random.Generator:
    """Начало потока PCG64 для данного повтора, общего для всех программ."""
    if type(repeat) is not int or not 0 <= repeat < config.experiment.repeats:
        raise ValueError("Некорректный номер повтора")
    seed = np.random.SeedSequence([config.experiment.seed, repeat])
    return np.random.Generator(np.random.PCG64(seed))


def standard_noise(config: ProjectConfig, repeat: int) -> NDArray[np.float64]:
    """Общая для всех номиналов таблица N(0,1), форма (K+1, 3), без единиц."""
    return repeat_generator(config, repeat).standard_normal((config.grid.intervals + 1, 3))
