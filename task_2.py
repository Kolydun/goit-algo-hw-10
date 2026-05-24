"""
Завдання 2. Обчислення визначеного інтеграла методом Монте-Карло.

Функція: f(x) = x^2
Межі інтегрування: [0, 2]

Аналітичне значення:
    ∫₀² x² dx = x³/3 |₀² = 8/3 ≈ 2.6666666666666665

Реалізовано два варіанти методу Монте-Карло:
  * monte_carlo_hit_or_miss — геометричний метод ("влучань"):
      генеруємо випадкові точки в обмежувальному прямокутнику
      [a, b] × [0, max_f] і рахуємо частку точок, що потрапили
      під графік;
  * monte_carlo_mean       — метод середнього значення:
      I ≈ (b − a) · ⟨f(x)⟩, де x ~ U(a, b).

Для перевірки використовується scipy.integrate.quad та аналітичне
значення.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import scipy.integrate as spi

# Підказуємо matplotlib, куди класти кеш, бо домашня директорія
# користувача може бути доступна тільки для читання.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplcache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def f(x):
    """Функція, яку інтегруємо."""
    return x ** 2


A, B = 0.0, 2.0


def monte_carlo_hit_or_miss(
    func: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n: int = 100_000,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float]:
    """Метод Монте-Карло "влучань" (hit-or-miss).

    Генерує n випадкових точок у прямокутнику [a, b] × [0, y_max],
    де y_max — максимум функції на [a, b], отриманий чисельно.
    Повертає кортеж (оцінка інтеграла, площа обмежувального прямокутника).
    Метод припускає, що функція невід'ємна на [a, b].
    """
    if rng is None:
        rng = np.random.default_rng()

    xs_grid = np.linspace(a, b, 1000)
    y_max = float(func(xs_grid).max())

    xs = rng.uniform(a, b, size=n)
    ys = rng.uniform(0.0, y_max, size=n)

    hits = np.count_nonzero(ys <= func(xs))
    rect_area = (b - a) * y_max
    integral = rect_area * hits / n
    return integral, rect_area


def monte_carlo_mean(
    func: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n: int = 100_000,
    rng: np.random.Generator | None = None,
) -> float:
    """Метод Монте-Карло на основі середнього значення.

    I ≈ (b − a) · (1/n) · Σ f(x_i),  x_i ~ U(a, b).
    Працює для будь-яких (у тому числі знакозмінних) функцій.
    """
    if rng is None:
        rng = np.random.default_rng()
    xs = rng.uniform(a, b, size=n)
    return float((b - a) * func(xs).mean())


def analytical_integral(a: float, b: float) -> float:
    """Аналітичне значення інтеграла ∫ x² dx = x³/3."""
    return (b ** 3 - a ** 3) / 3.0


def make_plot(path: Path, n_points: int = 2000) -> None:
    """Малює графік функції з заштрихованою областю та точками
    методу влучань (для наочності беремо невелику кількість точок)."""
    rng = np.random.default_rng(42)

    x = np.linspace(-0.5, 2.5, 400)
    y = f(x)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y, "r", linewidth=2, label="f(x) = x²")

    ix = np.linspace(A, B, 200)
    iy = f(ix)
    ax.fill_between(ix, iy, color="gray", alpha=0.3, label="Область інтегрування")

    y_max = float(f(np.linspace(A, B, 1000)).max())
    xs = rng.uniform(A, B, size=n_points)
    ys = rng.uniform(0.0, y_max, size=n_points)
    under = ys <= f(xs)
    ax.scatter(xs[under], ys[under], s=4, color="tab:green", alpha=0.5, label="Точки під кривою")
    ax.scatter(xs[~under], ys[~under], s=4, color="tab:blue", alpha=0.5, label="Точки над кривою")

    ax.set_xlim([x[0], x[-1]])
    ax.set_ylim([0, max(y) + 0.1])
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.axvline(x=A, color="gray", linestyle="--")
    ax.axvline(x=B, color="gray", linestyle="--")
    ax.set_title(f"Метод Монте-Карло для f(x) = x² на [{A}, {B}]")
    ax.legend(loc="upper left")
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    exact = analytical_integral(A, B)
    quad_value, quad_error = spi.quad(f, A, B)

    print(f"Аналітичне значення:           {exact:.15f}")
    print(f"scipy.integrate.quad:          {quad_value:.15f}  "
          f"(оцінка похибки {quad_error:.3e})")
    print()

    print("Метод Монте-Карло (hit-or-miss)")
    print(f"{'n':>10} | {'оцінка':>12} | {'абс. похибка':>14} | {'відн. похибка, %':>16}")
    print("-" * 64)
    rng = np.random.default_rng(2024)
    for n in (1_000, 10_000, 100_000, 1_000_000):
        value, _ = monte_carlo_hit_or_miss(f, A, B, n=n, rng=rng)
        abs_err = abs(value - exact)
        rel_err = abs_err / exact * 100
        print(f"{n:>10} | {value:>12.6f} | {abs_err:>14.6f} | {rel_err:>16.4f}")
    print()

    print("Метод Монте-Карло (середнє значення)")
    print(f"{'n':>10} | {'оцінка':>12} | {'абс. похибка':>14} | {'відн. похибка, %':>16}")
    print("-" * 64)
    rng = np.random.default_rng(2024)
    for n in (1_000, 10_000, 100_000, 1_000_000):
        value = monte_carlo_mean(f, A, B, n=n, rng=rng)
        abs_err = abs(value - exact)
        rel_err = abs_err / exact * 100
        print(f"{n:>10} | {value:>12.6f} | {abs_err:>14.6f} | {rel_err:>16.4f}")

    plot_path = Path(__file__).resolve().parent / "task_2_plot.png"
    make_plot(plot_path)
    print(f"\nГрафік збережено у файл: {plot_path.name}")


if __name__ == "__main__":
    main()
