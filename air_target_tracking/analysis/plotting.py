"""Контракт построения графика по уже рассчитанной сводке."""
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class ResultPlotter(ABC):
    @abstractmethod
    def save_rmse(self, summary: pd.DataFrame, destination: Path) -> None:
        """Построить Matplotlib-график по nominal_rad, rmse_m и границам ci_low_m, ci_high_m."""
        raise NotImplementedError
