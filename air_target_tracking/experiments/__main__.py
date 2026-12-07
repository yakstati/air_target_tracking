"""CLI полного набора экспериментов по углу между ЛА и целью."""
import argparse
from pathlib import Path
import sys
from collections.abc import Sequence

from ..config import ConfigError, load_config
from .runner import run_series


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Серия экспериментов по начальному горизонтальному углу ЛА–цель"
    )
    parser.add_argument("config", type=Path, help="путь к YAML конфигурации")
    parser.add_argument("--output-dir", type=Path, default=Path("results/angle_sweep"),
                        help="каталог CSV и графиков (по умолчанию results/angle_sweep)")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        result = run_series(config, args.output_dir)
    except (ConfigError, ValueError, OSError) as exc:
        print(f"Ошибка серии экспериментов: {exc}", file=sys.stderr)
        return 2

    valid = int(result.summary["valid_repeats"].sum())
    total = int(result.summary["repeats_total"].sum())
    print(f"Выполнено прогонов: {total}; принято для RMSE: {valid}.")
    print(f"Сводка: {result.output_dir / 'summary.csv'}")
    print(f"Метрики повторов: {result.output_dir / 'per_run_metrics.csv'}")
    print(f"График: {result.output_dir / 'rmse_by_angle.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
