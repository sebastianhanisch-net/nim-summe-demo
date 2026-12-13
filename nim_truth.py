"""Wahrheit für Nim (Normalspiel): vollständige Rückwärtsinduktion über alle Zustände, ohne XOR und ohne mex.

Eine Stellung ist ein Tupel von Haufengrößen. N-Stellung: der Ziehende gewinnt; P-Stellung: der Ziehende verliert (wer nicht mehr ziehen
kann, verliert). Eine Stellung ist N genau dann, wenn eine Option P ist; die Stellung ohne Zug ist P. Weder diese Datei noch ihre Prüfer
benutzen die Nim-Summe: die Regel wird erst danach gegen diese Wahrheit gehalten (nim_core.py)."""

from __future__ import annotations

import itertools
from collections import Counter
from math import factorial


def arrangements(position) -> int:
    """Zahl der geordneten Stellungen, die zur selben Multimenge gehören (k! geteilt durch das Produkt der Vielfachheiten)."""
    result = factorial(len(position))
    for count in Counter(position).values():
        result //= factorial(count)
    return result


def canonical(position) -> tuple[int, ...]:
    """Multimenge als aufsteigend sortiertes Tupel: die Reihenfolge der Haufen spielt für den Ausgang keine Rolle."""
    return tuple(sorted(position))


def option_multisets(position):
    """Alle Optionen einer sortierten Stellung als sortierte Tupel, je verschiedene Haufengröße einmal; ein Zug verkleinert einen Haufen."""
    seen = set()
    for index, size in enumerate(position):
        if size == 0 or size in seen:
            continue
        seen.add(size)
        rest = position[:index] + position[index + 1:]
        for new_size in range(size):
            yield tuple(sorted(rest + (new_size,)))


def solve_multiset(k: int, n: int) -> dict[tuple[int, ...], bool]:
    """Wahrheit über alle Multimengen von k Haufen der Größe 0 bis n: Wert True heißt N (der Ziehende gewinnt), False heißt P.

    Alle Optionen einer Multimenge sind lexikographisch kleiner, die Aufzählung in dieser Reihenfolge genügt."""
    if k < 0 or n < 0:
        raise ValueError("k und n dürfen nicht negativ sein")
    win: dict[tuple[int, ...], bool] = {}
    for position in itertools.combinations_with_replacement(range(n + 1), k):
        win[position] = any(not win[option] for option in option_multisets(position))
    return win


def is_win(truth: dict[tuple[int, ...], bool], position) -> bool:
    """Gewinnt der Ziehende die Stellung (in beliebiger Haufenreihenfolge)? Schlägt mit KeyError fehl, wenn sie nicht zur Wahrheit gehört."""
    return truth[canonical(position)]


def winning_moves(truth: dict[tuple[int, ...], bool], position) -> list[tuple[int, int]]:
    """Alle Züge (Haufenindex, neue Größe) aus der Wahrheit, die in eine P-Stellung führen; Reihenfolge der Haufen wie angegeben."""
    position = tuple(position)
    return [
        (index, new_size)
        for index, size in enumerate(position)
        for new_size in range(size)
        if not truth[canonical(position[:index] + (new_size,) + position[index + 1:])]
    ]


def p_count(truth: dict[tuple[int, ...], bool]) -> int:
    """Zahl der P-Stellungen als geordnete Stellungen (jede Multimenge mit ihrer Anordnungszahl gewichtet)."""
    return sum(arrangements(position) for position, wins in truth.items() if not wins)
