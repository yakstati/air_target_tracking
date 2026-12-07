"""Полный цикл серии: прогоны, метрики, парная статистика и экспорт."""
from dataclasses import dataclass, replace
from math import atan2, degrees, hypot
from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.metrics import horizontal_rmse_m
from ..config import ProjectConfig
from ..geometry import wrap_angle
from ..simulation.results import SimulationResult
from ..simulation.scenario import AngleScenario
from .angle_sweep import plan


@dataclass(frozen=True, slots=True)
class ExperimentSeriesResult:
    """Таблицы одного завершённого sweep и каталог сохранённых файлов."""
    per_run: pd.DataFrame
    summary: pd.DataFrame
    output_dir: Path


def _orient_scenario(config: ProjectConfig, scenario: AngleScenario) -> AngleScenario:
    """Повернуть программу целиком так, чтобы начальный ракурс совпал с номиналом.

    Внутренняя форма программы (повороты относительно её начального курса) и
    углы наклона сохраняются. Меняется только абсолютная ориентация маршрута.
    """
    target = config.target.position_at(0.0)
    east = target.east_m - config.aircraft.position.east_m
    north = target.north_m - config.aircraft.position.north_m
    if hypot(east, north) <= config.sensor.min_horizontal_m:
        raise ValueError("Начальный горизонтальный пеленг на цель не определён")

    bearing_rad = atan2(east, north)
    nominal_rad = scenario.nominal_rad
    side = scenario.side
    desired_rad = wrap_angle(nominal_rad if side == "right" else -nominal_rad)
    program = scenario.program
    rotation_rad = wrap_angle(bearing_rad - program.initial_course_rad - desired_rad)
    oriented_program = replace(
        program,
        initial_course_rad=wrap_angle(program.initial_course_rad + rotation_rad),
        legs=tuple(replace(leg, course_rad=wrap_angle(leg.course_rad + rotation_rad))
                   for leg in program.legs),
    )
    return replace(scenario, program=oriented_program)


def _as_float_array(values: pd.Series) -> np.ndarray:
    """Преобразовать pandas nullable-колонку в float64 с np.nan для пропусков."""
    return values.to_numpy(dtype=np.float64, na_value=np.nan)


def _wrap_difference(angle_rad: np.ndarray, reference_rad: np.ndarray) -> np.ndarray:
    """Кратчайшая подписанная разность двух углов в диапазоне [-π, π]."""
    delta = angle_rad - reference_rad
    return np.arctan2(np.sin(delta), np.cos(delta))


def _trial_metrics(result: SimulationResult, config: ProjectConfig) -> dict[str, object]:
    """Рассчитать метрики одной записи только в заданном окне анализа."""
    frame = result.to_frame()
    window = frame.iloc[config.grid.first_step:config.grid.last_step + 1]
    expected = len(window)
    if expected == 0:
        raise ValueError("Окно анализа не содержит узлов")

    estimate = window[["estimated_east_m", "estimated_north_m"]].to_numpy(
        dtype=float, na_value=np.nan
    )
    truth = window[["true_east_m", "true_north_m"]].to_numpy(dtype=float)
    estimate_valid = np.isfinite(estimate).all(axis=1) & np.isfinite(truth).all(axis=1)
    estimate_count = int(estimate_valid.sum())
    estimate_coverage = estimate_count / expected
    rmse_m = (horizontal_rmse_m(estimate[estimate_valid], truth[estimate_valid])
              if estimate_count else float("nan"))
    rmse_accepted = bool(estimate_count and estimate_coverage >= config.experiment.min_coverage)

    true_angle = _as_float_array(window["true_angle_rad"])
    estimated_angle = _as_float_array(window["estimated_angle_rad"])
    desired_angle = _as_float_array(window["desired_angle_rad"])
    true_angle_valid = np.isfinite(true_angle) & np.isfinite(desired_angle)
    angle_count = int(true_angle_valid.sum())
    angle_coverage = angle_count / expected

    actual_angle_deviation = _wrap_difference(true_angle[true_angle_valid],
                                               desired_angle[true_angle_valid])
    mean_abs_angle_deviation_deg = (
        float(np.degrees(np.mean(np.abs(actual_angle_deviation)))) if angle_count else float("nan")
    )
    in_tolerance_fraction = (
        float(np.mean(np.abs(actual_angle_deviation) <= config.experiment.angle_tolerance_rad))
        if angle_count else float("nan")
    )
    estimated_angle_valid = true_angle_valid & np.isfinite(estimated_angle)
    angle_estimation_error = _wrap_difference(estimated_angle[estimated_angle_valid],
                                               true_angle[estimated_angle_valid])
    mean_abs_estimated_angle_error_deg = (
        float(np.degrees(np.mean(np.abs(angle_estimation_error))))
        if angle_estimation_error.size else float("nan")
    )
    estimated_angle_coverage = int(estimated_angle_valid.sum()) / expected

    return {
        "nominal_deg": float(degrees(result.nominal_rad)),
        "side": result.side,
        "repeat": int(result.repeat),
        "expected_nodes": expected,
        "estimate_nodes": estimate_count,
        "estimate_coverage": estimate_coverage,
        "rmse_m": rmse_m,
        "rmse_accepted": rmse_accepted,
        "angle_nodes": angle_count,
        "angle_coverage": angle_coverage,
        "estimated_angle_coverage": estimated_angle_coverage,
        "mean_abs_angle_deviation_deg": mean_abs_angle_deviation_deg,
        "angle_in_tolerance_fraction": in_tolerance_fraction,
        "mean_abs_estimated_angle_error_deg": mean_abs_estimated_angle_error_deg,
    }


def _bootstrap_interval(values: np.ndarray, samples: int, alpha: float,
                        rng: np.random.Generator) -> tuple[float, float]:
    """Percentile-интервал среднего с повторной выборкой независимых повторов."""
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        return float("nan"), float("nan")
    if type(samples) is not int or samples < 2 or not 0.0 < alpha < 1.0:
        raise ValueError("Неверные параметры bootstrap")
    indexes = rng.integers(0, values.size, size=(samples, values.size))
    bootstrap_means = values[indexes].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def _summarize(per_run: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    """Сводка по углам; интервалы скорректированы по Бонферрони на число сценариев."""
    scenario_count = per_run[["nominal_deg", "side"]].drop_duplicates().shape[0]
    if scenario_count == 0:
        raise ValueError("План экспериментов пуст")
    alpha_per_tail = config.experiment.family_alpha / (2.0 * scenario_count)
    rng = np.random.default_rng(np.random.SeedSequence([config.experiment.seed, 0xA61E]))
    rows: list[dict[str, object]] = []

    for (nominal_deg, side), group in per_run.groupby(["nominal_deg", "side"], sort=True):
        accepted = group.loc[group["rmse_accepted"] & np.isfinite(group["rmse_m"]), "rmse_m"]
        values = accepted.to_numpy(dtype=float)
        if values.size:
            rmse_mean = float(values.mean())
            rmse_std = float(values.std(ddof=1)) if values.size > 1 else float("nan")
            ci_low, ci_high = _bootstrap_interval(
                values, config.experiment.bootstrap_samples, 2.0 * alpha_per_tail, rng
            )
        else:
            rmse_mean = rmse_std = ci_low = ci_high = float("nan")

        rows.append({
            "nominal_deg": float(nominal_deg),
            "side": side,
            "repeats_total": int(len(group)),
            "valid_repeats": int(values.size),
            "rmse_mean_m": rmse_mean,
            "rmse_std_m": rmse_std,
            "ci_low_m": ci_low,
            "ci_high_m": ci_high,
            "ci_family_confidence": 1.0 - config.experiment.family_alpha,
            "estimate_coverage_mean": float(group["estimate_coverage"].mean()),
            "angle_coverage_mean": float(group["angle_coverage"].mean()),
            "estimated_angle_coverage_mean": float(group["estimated_angle_coverage"].mean()),
            "angle_in_tolerance_fraction_mean": float(group["angle_in_tolerance_fraction"].mean()),
            "mean_abs_angle_deviation_deg": float(group["mean_abs_angle_deviation_deg"].mean()),
            "mean_abs_estimated_angle_error_deg": float(
                group["mean_abs_estimated_angle_error_deg"].mean()
            ),
        })

    return pd.DataFrame.from_records(rows).sort_values(["nominal_deg", "side"]).reset_index(drop=True)


def run_series(config: ProjectConfig, output_dir: str | Path = "results/angle_sweep", *,
               make_plot: bool = True) -> ExperimentSeriesResult:
    """Выполнить все сценарии и повторы, сохранив CSV, сводку и график.

    Для одного номера повтора симулятор повторно использует один и тот же поток
    PCG64 во всех сценариях (common random numbers), что позволяет сравнивать
    ракурсы при парных реализациях приборного шума.
    """
    from ..simulation.simulator import ProgrammedFlightSimulator

    destination = Path(output_dir)
    runs_dir = destination / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    simulator = ProgrammedFlightSimulator()
    metric_rows: list[dict[str, object]] = []

    for trial in plan(config):
        oriented_scenario = _orient_scenario(config, trial.scenario)
        result = simulator.run(config, oriented_scenario, trial.repeat)
        nominal = int(round(degrees(trial.scenario.nominal_rad)))
        run_path = runs_dir / f"angle_{nominal:03d}_repeat_{trial.repeat:03d}.csv"
        result.to_csv(run_path)
        metric_rows.append(_trial_metrics(result, config))

    per_run = pd.DataFrame.from_records(metric_rows).sort_values(
        ["nominal_deg", "repeat"]
    ).reset_index(drop=True)
    summary = _summarize(per_run, config)
    destination.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(destination / "per_run_metrics.csv", index=False, encoding="utf-8")
    summary.to_csv(destination / "summary.csv", index=False, encoding="utf-8")

    if make_plot:
        from ..analysis.plotting import MatplotlibResultPlotter

        MatplotlibResultPlotter().save_rmse(summary, destination / "rmse_by_angle.png")

    return ExperimentSeriesResult(per_run=per_run, summary=summary, output_dir=destination)
