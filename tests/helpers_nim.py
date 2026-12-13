"""Unabhängige Rechenwege für die Orakel-Tests (ein anderer Weg als nim_truth.py und nim_coins.py).

Nim: rekursive Wahrheit über geordnete Stellungen mit ausdrücklich erzeugten Zügen (ein Haufen wird auf jede kleinere Größe gesetzt), mit Zwischenspeicher.
Münzen: Wahrheit über Mengen von Köpfen (frozenset), mit eigener Zugerzeugung aus den Regeln. Weder Nim noch Münzen benutzen hier XOR oder mex."""

from __future__ import annotations

import itertools
from functools import lru_cache


@lru_cache(maxsize=None)
def nim_gewinnt(position: tuple) -> bool:
    """Rekursiv: der Ziehende gewinnt, wenn ein einzelner Zug (ein Haufen auf eine kleinere Größe) in eine Verluststellung führt."""
    for i, h in enumerate(position):
        for d in range(h):
            if not nim_gewinnt(position[:i] + (d,) + position[i + 1:]):
                return True
    return False


def nim_p_menge(k: int, n: int) -> set:
    return {p for p in itertools.product(range(n + 1), repeat=k) if not nim_gewinnt(p)}


def muenz_zuege(spiel: str, koepfe: frozenset, n: int):
    """Alle Zielmengen (Mengen von Köpfen) eines Zuges, aus den Regeln in Worten erzeugt."""
    for i in sorted(koepfe):
        if spiel == "turtles":
            yield koepfe - {i}
            for j in range(1, i):
                yield (koepfe - {i}) ^ {j}          # symmetrische Differenz: Münze j wird mitgedreht
        elif spiel == "ruler":
            for laenge in range(1, i + 1):
                yield koepfe ^ set(range(i - laenge + 1, i + 1))
    if spiel == "zwei":
        for a, b in itertools.combinations(sorted(koepfe), 2):
            yield koepfe - {a, b}


@lru_cache(maxsize=None)
def muenz_gewinnt(spiel: str, koepfe: frozenset, n: int) -> bool:
    return any(not muenz_gewinnt(spiel, frozenset(z), n) for z in muenz_zuege(spiel, koepfe, n))


def menge_aus_maske(maske: int, n: int) -> frozenset:
    return frozenset(i for i in range(1, n + 1) if maske >> (i - 1) & 1)


def mex(werte) -> int:
    r = 0
    while r in werte:
        r += 1
    return r
