"""Метрики проверочного журнала. Во входных таблицах один и тот же порядок узлов."""
import numpy as np
from numpy.typing import ArrayLike


def horizontal_rmse_m(estimated_m: ArrayLike, reference_m: ArrayLike) -> float:
    """RMSE длины горизонтальной ошибки [м] по двум таблицам (n, 2) в метрах."""
    estimate = np.asarray(estimated_m, dtype=float)
    reference = np.asarray(reference_m, dtype=float)
    if estimate.ndim != 2 or estimate.shape[0] == 0 or estimate.shape[1] != 2:
        raise ValueError("Ожидается непустая таблица (n, 2)")
    if reference.shape != estimate.shape:
        raise ValueError("Размеры оценки и эталона должны совпадать")
    if not np.isfinite(estimate).all() or not np.isfinite(reference).all():
        raise ValueError("Вход содержит пропуск или бесконечность")
    squared_distances = np.sum(np.square(estimate - reference), axis=1)
    return float(np.sqrt(np.mean(squared_distances)))
