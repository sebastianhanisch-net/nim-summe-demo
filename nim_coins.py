"""Münzspiele „Nim in Verkleidung“: Turning Turtles, Ruler und „zwei Köpfe auf einmal“ (eigene Variante).

Plätze i = 1 bis n von links; Bit i-1 einer Belegung ist 1, wenn dort Kopf liegt. Jeder Zug dreht einen Kopf auf Zahl und ändert nur Plätze
links davon, also ist jede Option numerisch kleiner und das Spiel endet. Die Wahrheit ist wieder die Rückwärtsinduktion über alle 2^n Belegungen
ohne XOR und ohne mex; die Wertetabellen (Regel) werden erst danach dagegen gehalten.

Zugregeln: Turtles: ein Kopf wird Zahl, wahlweise dreht man eine Münze links davon mit. Ruler: beliebig viele (mindestens eine) aufeinanderfolgende
Münzen umdrehen, die rechte muss Kopf sein. Zwei Köpfe: zwei beliebige Köpfe werden Zahl."""

from __future__ import annotations

import numpy as np

GAMES = ("turtles", "ruler", "zwei")
GAME_LABELS = {"turtles": "Turning Turtles", "ruler": "Ruler", "zwei": "Zwei Köpfe auf einmal"}
TABLES = ("turtles", "ruler", "null")
TABLE_LABELS = {"turtles": "Wert i (Turtles-Werte)", "ruler": "größte Zweierpotenz, die i teilt (Ruler-Werte)", "null": "alle Werte 0 (zwei Köpfe)"}


def options_turtles(mask: int, n: int):
    """Turtles: Kopf auf Platz i wird Zahl, wahlweise wird zusätzlich eine Münze auf einem Platz links davon gedreht."""
    for i in range(1, n + 1):
        if mask >> (i - 1) & 1:
            base = mask ^ (1 << (i - 1))
            yield base
            for j in range(1, i):
                yield base ^ (1 << (j - 1))


def options_ruler(mask: int, n: int):
    """Ruler: die Münzen auf den Plätzen i-L+1 bis i werden gedreht (L ≥ 1), Platz i ist Kopf."""
    for i in range(1, n + 1):
        if mask >> (i - 1) & 1:
            block = 0
            for length in range(1, i + 1):
                block |= 1 << (i - length)
                yield mask ^ block


def options_zwei(mask: int, n: int):
    """Zwei Köpfe auf einmal: zwei beliebige Köpfe werden Zahl."""
    heads = [i for i in range(n) if mask >> i & 1]
    for a in range(len(heads)):
        for b in range(a + 1, len(heads)):
            yield mask ^ (1 << heads[a]) ^ (1 << heads[b])


OPTIONS = {"turtles": options_turtles, "ruler": options_ruler, "zwei": options_zwei}


def solve_coins(game: str, n: int) -> bytearray:
    """Wahrheit über alle 2^n Belegungen: Eintrag 1 heißt N (der Ziehende gewinnt), 0 heißt P. Alle Optionen sind kleiner als die Belegung."""
    if n < 0:
        raise ValueError("n darf nicht negativ sein")
    options = OPTIONS[game]
    win = bytearray(1 << n)
    for mask in range(1 << n):
        for option in options(mask, n):
            if not win[option]:
                win[mask] = 1
                break
    return win


def value_turtles(i: int) -> int:
    return i


def value_ruler(i: int) -> int:
    return i & -i


def value_null(i: int) -> int:
    return 0


VALUE_FUNCTIONS = {"turtles": value_turtles, "ruler": value_ruler, "null": value_null}
MATCHING_TABLE = {"turtles": "turtles", "ruler": "ruler", "zwei": "null"}


def values_xor_array(n: int, table: str) -> np.ndarray:
    """Für jede Belegung 0 bis 2^n - 1 das XOR der Werte der Köpfe (vektorisiert; die Regel, nicht die Wahrheit)."""
    masks = np.arange(1 << n, dtype=np.int64)
    result = np.zeros(1 << n, dtype=np.int64)
    values = VALUE_FUNCTIONS[table]
    for i in range(1, n + 1):
        result ^= ((masks >> (i - 1)) & 1) * values(i)
    return result


def deviations(win: bytearray, n: int, table: str) -> int:
    """Zahl der Belegungen (von 2^n), bei denen „P genau bei XOR der Kopfwerte gleich 0“ nicht mit der Wahrheit übereinstimmt."""
    predicted_p = values_xor_array(n, table) == 0
    actual_p = np.frombuffer(bytes(win), dtype=np.uint8) == 0
    return int(np.count_nonzero(predicted_p != actual_p))


def p_count(win: bytearray) -> int:
    return len(win) - sum(win)


def zwei_law_p(mask: int) -> bool:
    """Gesetz für „zwei Köpfe“: P genau dann, wenn die Zahl der Köpfe modulo 4 in {0, 1} liegt (an der Wahrheit zu prüfen, nicht vorausgesetzt)."""
    return bin(mask).count("1") % 4 in (0, 1)


def coin_value_via_product(game: str, i: int, heap_limit: int = 16) -> int | None:
    """Wert der Einzelmünze i aus der Summe mit einem Nim-Haufen (Münze i allein auf Kopf, daneben ein Nim-Haufen): die Haufengröße h, bei der die
    Stellung P ist. Rückwärtsinduktion ohne XOR und ohne mex; None, wenn keine Größe bis `heap_limit` P ergibt, sonst genau eine."""
    options = OPTIONS[game]
    win = [bytearray(heap_limit + 1) for _ in range(1 << i)]
    for mask in range(1 << i):
        for h in range(heap_limit + 1):
            win[mask][h] = any(not win[o][h] for o in options(mask, i)) or any(not win[mask][g] for g in range(h))
    zeros = [h for h in range(heap_limit + 1) if not win[1 << (i - 1)][h]]
    return zeros[0] if len(zeros) == 1 else None


def mask_from_heads(heads, n: int) -> int:
    """Belegung aus den Plätzen (1 bis n), auf denen Kopf liegt."""
    mask = 0
    for i in heads:
        if not 1 <= i <= n:
            raise ValueError(f"Platz {i} liegt außerhalb von 1 bis {n}")
        mask |= 1 << (i - 1)
    return mask


def heads_of(mask: int, n: int) -> list[int]:
    return [i for i in range(1, n + 1) if mask >> (i - 1) & 1]


def winning_options(game: str, mask: int, n: int, win: bytearray) -> list[int]:
    """Alle Optionen der Belegung, die in eine P-Belegung führen (Gewinnzüge aus der Wahrheit)."""
    return sorted({o for o in OPTIONS[game](mask, n) if not win[o]})
