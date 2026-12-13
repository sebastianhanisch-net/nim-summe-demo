"""Stellungen: Eingabe lesen, formatieren und würfeln (Zufall nur über SplitMix64, nie über hash())."""

from __future__ import annotations

import re

from nim_rng import SplitMix64


def parse_stellung(text: str) -> tuple[int, ...] | None:
    """Haufengrößen aus einem Text wie „3, 4, 5“ (Komma, Semikolon oder Leerraum als Trenner); None bei leerem oder fehlerhaftem Text."""
    parts = [p for p in re.split(r"[\s,;]+", str(text).strip()) if p]
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def format_stellung(position) -> str:
    return ", ".join(str(h) for h in position)


def draw_stellung(k: int, n: int, seed: int) -> tuple[int, ...]:
    """k Haufengrößen gleichverteilt aus 0 bis n, deterministisch aus dem Zufalls-Seed."""
    if k < 1 or n < 0:
        raise ValueError("k muss mindestens 1 und n mindestens 0 sein")
    rng = SplitMix64(seed)
    return tuple(rng.below(n + 1) for _ in range(k))


def fit_stellung(text: str, k: int, n: int, seed: int) -> tuple[tuple[int, ...], bool]:
    """Die eingegebene Stellung, wenn sie genau k Haufen der Größe 0 bis n hat; sonst die gewürfelte Stellung zum Zufalls-Seed.

    Rückgabe: (Stellung, True, wenn die Eingabe übernommen wurde)."""
    position = parse_stellung(text)
    if position is not None and len(position) == k and all(0 <= h <= n for h in position):
        return position, True
    return draw_stellung(k, n, seed), False
