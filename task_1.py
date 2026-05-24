"""
Завдання 1. Видача решти покупцеві.

Реалізовано два алгоритми:
  * find_coins_greedy   — жадібний алгоритм;
  * find_min_coins      — алгоритм динамічного програмування.

Набір номіналів монет: [50, 25, 10, 5, 2, 1].
"""

from __future__ import annotations

import time
from typing import Dict, Iterable

COINS: tuple[int, ...] = (50, 25, 10, 5, 2, 1)


def find_coins_greedy(amount: int, coins: Iterable[int] = COINS) -> Dict[int, int]:
    """Жадібний алгоритм видачі решти.

    На кожному кроці бере монету найбільшого доступного номіналу,
    яка не перевищує залишок суми.

    Складність: O(k), де k — кількість номіналів монет
    (за умови, що номінали заздалегідь відсортовані за спаданням).
    Не залежить від величини суми, тому працює дуже швидко.
    """
    if amount < 0:
        raise ValueError("Сума повинна бути невід'ємним числом")

    result: Dict[int, int] = {}
    remaining = amount
    for coin in sorted(coins, reverse=True):
        if remaining <= 0:
            break
        count, remaining = divmod(remaining, coin)
        if count:
            result[coin] = count
    return result


def find_min_coins(amount: int, coins: Iterable[int] = COINS) -> Dict[int, int]:
    """Алгоритм динамічного програмування.

    Будує таблицю min_coins[0..amount], де min_coins[s] — мінімальна
    кількість монет, потрібних для формування суми s. Окремо зберігає
    last_coin[s] — номінал монети, доданої останньою при отриманні
    оптимального рішення, щоб відновити сам набір монет.

    Складність: O(amount * k) за часом і O(amount) за пам'яттю,
    де k — кількість номіналів монет. Залежить лінійно від суми.
    """
    if amount < 0:
        raise ValueError("Сума повинна бути невід'ємним числом")
    if amount == 0:
        return {}

    coin_list = sorted(set(coins))
    inf = float("inf")
    min_coins = [0] + [inf] * amount
    last_coin = [0] * (amount + 1)

    for s in range(1, amount + 1):
        for coin in coin_list:
            if coin > s:
                break
            candidate = min_coins[s - coin] + 1
            if candidate < min_coins[s]:
                min_coins[s] = candidate
                last_coin[s] = coin

    if min_coins[amount] == inf:
        return {}

    result: Dict[int, int] = {}
    s = amount
    while s > 0:
        coin = last_coin[s]
        result[coin] = result.get(coin, 0) + 1
        s -= coin
    return dict(sorted(result.items()))


def _benchmark(amounts: Iterable[int]) -> None:
    """Порівняння часу виконання обох алгоритмів."""
    print(f"{'Сума':>10} | {'Жадібний, с':>14} | {'ДП, с':>14}")
    print("-" * 46)
    for amount in amounts:
        start = time.perf_counter()
        find_coins_greedy(amount)
        greedy_time = time.perf_counter() - start

        start = time.perf_counter()
        find_min_coins(amount)
        dp_time = time.perf_counter() - start

        print(f"{amount:>10} | {greedy_time:>14.6f} | {dp_time:>14.6f}")


if __name__ == "__main__":
    sample = 113
    print(f"Сума: {sample}")
    print(f"  Жадібний алгоритм: {find_coins_greedy(sample)}")
    print(f"  Динамічне програмування: {find_min_coins(sample)}")
    print()

    print("Бенчмарк (час виконання):")
    _benchmark([113, 1_130, 11_300, 113_000, 1_130_000])
