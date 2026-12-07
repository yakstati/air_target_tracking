"""Построение графиков по уже рассчитанной сводке."""
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd


class ResultPlotter(ABC):
    @abstractmethod
    def save_rmse(self, summary: pd.DataFrame, destination: Path) -> None:
        """Построить график по nominal_deg, rmse_mean_m и границам ci_low_m, ci_high_m."""
        raise NotImplementedError


class MatplotlibResultPlotter(ResultPlotter):
    """Экспорт среднего RMSE по номинальному углу и семейных bootstrap-интервалов."""

    def save_rmse(self, summary: pd.DataFrame, destination: Path) -> None:
        required = {"nominal_deg", "rmse_mean_m", "ci_low_m", "ci_high_m"}
        missing = required - set(summary.columns)
        if missing:
            raise ValueError(f"В сводке отсутствуют поля {sorted(missing)}")
        if summary.empty:
            raise ValueError("Нельзя построить график по пустой сводке")

        x = summary["nominal_deg"].to_numpy(dtype=float)
        y = summary["rmse_mean_m"].to_numpy(dtype=float)
        low = summary["ci_low_m"].to_numpy(dtype=float)
        high = summary["ci_high_m"].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 5))
        if valid.any():
            ax.plot(x[valid], y[valid], marker="o", label="Средний RMSE EKF")
            has_interval = valid & np.isfinite(low) & np.isfinite(high)
            if has_interval.any():
                lower_error = np.maximum(y[has_interval] - low[has_interval], 0.0)
                upper_error = np.maximum(high[has_interval] - y[has_interval], 0.0)
                ax.errorbar(x[has_interval], y[has_interval],
                            yerr=np.vstack((lower_error, upper_error)),
                            fmt="none", capsize=4, label="Семейный доверительный интервал")
                ax.legend()
        else:
            ax.text(0.5, 0.5, "Нет прогонов с достаточным покрытием EKF",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Начальный угол между курсом ЛА и направлением на цель, градусы")
        ax.set_ylabel("RMSE горизонтального положения, м")
        ax.set_title("Точность оценки положения в зависимости от ракурса")
        ax.grid(True)
        fig.tight_layout()
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=160, bbox_inches="tight")
        plt.close(fig)
