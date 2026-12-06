
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(
        description="Построение графиков результатов EKF"
    )
    parser.add_argument(
        "csv",
        nargs="?",
        default="results/run.csv",
        help="Путь к CSV с результатами"
    )
    parser.add_argument(
        "--outdir",
        default="plots",
        help="Каталог для сохранения графиков"
    )

    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    def save(fig, filename):
        fig.tight_layout()
        path = outdir / filename
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Сохранён график: {path}")

    t = df["time_s"]

    # 1. Траектории самолёта и наземного объекта
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        df["true_east_m"],
        df["true_north_m"],
        "o-",
        label="Истинная траектория объекта"
    )

    ax.plot(
        df["estimated_east_m"],
        df["estimated_north_m"],
        "s--",
        label="Оценка EKF"
    )

    ax.plot(
        df["aircraft_east_m"],
        df["aircraft_north_m"],
        "^:",
        label="Траектория самолёта"
    )

    ax.set_xlabel("East, м")
    ax.set_ylabel("North, м")
    ax.set_title("Траектории движения")
    ax.grid(True)
    ax.legend()
    ax.set_aspect("equal", adjustable="datalim")

    save(fig, "trajectory.png")

    # 2. Координаты объекта по времени
    fig, axes = plt.subplots(
        3, 1, figsize=(10, 9), sharex=True
    )

    coordinates = [
        ("E", "true_east_m", "estimated_east_m"),
        ("N", "true_north_m", "estimated_north_m"),
        ("U", "true_up_m", "estimated_up_m"),
    ]

    for ax, (name, true_col, est_col) in zip(
        axes, coordinates
    ):
        ax.plot(
            t, df[true_col],
            label="Истинное положение"
        )
        ax.plot(
            t, df[est_col],
            "--",
            label="Оценка EKF"
        )
        ax.set_ylabel(f"{name}, м")
        ax.grid(True)
        ax.legend()

    axes[-1].set_xlabel("Время, с")
    fig.suptitle("Оценка координат наземного объекта")

    save(fig, "coordinates.png")

    # 3. Ошибка определения горизонтального положения
    east_error = (
        df["estimated_east_m"] - df["true_east_m"]
    )

    north_error = (
        df["estimated_north_m"] - df["true_north_m"]
    )

    horizontal_error = np.hypot(
        east_error, north_error
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        t,
        horizontal_error,
        "o-",
        label="Горизонтальная ошибка EKF"
    )

    ax.set_xlabel("Время, с")
    ax.set_ylabel("Ошибка, м")
    ax.set_title("Ошибка определения положения объекта")
    ax.grid(True)
    ax.legend()

    save(fig, "position_error.png")

    # 4. Сравнение истинного, оценённого и заданного угла
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True
    )

    ax1.plot(
        t,
        np.degrees(df["true_angle_rad"]),
        label="Истинный угол"
    )

    ax1.plot(
        t,
        np.degrees(df["estimated_angle_rad"]),
        "o--",
        label="Оценённый угол EKF"
    )

    ax1.plot(
        t,
        np.degrees(df["desired_angle_rad"]),
        ":",
        label="Номинальный угол"
    )

    ax1.set_ylabel("Угол, градусы")
    ax1.set_title("Оценка углового положения")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(
        t,
        np.degrees(df["error_rad"]),
        "o-",
        label="Ошибка угла"
    )

    ax2.axhline(0, linestyle="--")
    ax2.set_xlabel("Время, с")
    ax2.set_ylabel("Ошибка, градусы")
    ax2.grid(True)
    ax2.legend()

    save(fig, "angle_error.png")

    print("\nВсе графики успешно построены.")


if __name__ == "__main__":
    main()
