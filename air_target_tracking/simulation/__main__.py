"""Запуск одного эксперимента из терминала."""
import argparse
from collections.abc import Sequence
from math import radians
from pathlib import Path

from ..config import load_config
from .simulator import ProgrammedFlightSimulator


def main(argv: Sequence[str] | None = None) -> int:
    """Прочитать YAML, выполнить один выбранный сценарий и записать результат."""
    parser = argparse.ArgumentParser(description="Один опыт на заданной программе полёта")
    parser.add_argument("config", type=Path, help="конфигурация YAML")
    parser.add_argument("--nominal-deg", type=int, choices=range(0, 181, 20), default=0,
                        help="метка сценария в градусах (по умолчанию 0)")
    parser.add_argument("--repeat", type=int, default=0, help="номер повтора, начиная с нуля")
    parser.add_argument("--output", required=True, type=Path, help="путь для CSV")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        scenario = next(case for case in cfg.scenarios if case.nominal_rad == radians(args.nominal_deg))
        result = ProgrammedFlightSimulator().run(cfg, scenario, args.repeat)
        result.to_csv(args.output)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Ошибка эксперимента: {exc}\n")
    print(f"Сохранено узлов: {len(result.samples)}. Время: 0…{cfg.grid.time_s(cfg.grid.intervals):g} с. "
          f"Файл: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
