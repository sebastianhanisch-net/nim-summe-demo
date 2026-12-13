"""Regeln für Nim, die man gegen die Wahrheit hält: Nim-Summe, Spiegelregel, gerade Steinzahl, Gewinnzüge, Zählung der Zustände, Live-Grenze.

Alles hier ist die Regel (das Kalkül); die Wahrheit (vollständige Rückwärtsinduktion) steht in nim_truth.py und kommt ohne diese Datei aus."""

from __future__ import annotations

from collections import Counter
from math import comb

from nim_truth import arrangements

RULES = ("xor", "spiegel", "gerade")
RULE_LABELS = {"xor": "Nim-Summe gleich 0", "spiegel": "Spiegelregel (die positiven Haufen zerfallen in gleiche Paare)", "gerade": "Gerade Steinzahl insgesamt"}


def nim_sum(position) -> int:
    """Nim-Summe: stellenweise Addition der Binärdarstellungen ohne Übertrag (XOR)."""
    total = 0
    for size in position:
        total ^= size
    return total


def rule_xor(position) -> bool:
    """Regel „Nim-Summe“: Die Stellung ist P, wenn die Nim-Summe 0 ist."""
    return nim_sum(position) == 0


def rule_mirror(position) -> bool:
    """Spiegelregel: P, wenn jede positive Haufengröße geradzahlig oft vorkommt (der Gegner kann jeden Zug spiegeln)."""
    return all(count % 2 == 0 for size, count in Counter(position).items() if size > 0)


def rule_even_total(position) -> bool:
    """Regel „gerade Steinzahl“: P, wenn die Gesamtzahl der Steine gerade ist."""
    return sum(position) % 2 == 0


RULE_FUNCTIONS = {"xor": rule_xor, "spiegel": rule_mirror, "gerade": rule_even_total}


def xor_winning_moves(position) -> list[tuple[int, int]]:
    """Gewinnzüge nach der Regel: Haufen i mit h_i XOR s < h_i auf h_i XOR s verkleinern (s = Nim-Summe); bei Summe 0 gibt es keinen."""
    s = nim_sum(position)
    return [(i, size ^ s) for i, size in enumerate(position) if size ^ s < size]


def top_bit_count(position) -> int:
    """Zählformel der Gewinnzüge: Zahl der Haufen, die das höchste gesetzte Bit der Nim-Summe tragen (0 bei Summe 0)."""
    s = nim_sum(position)
    if s == 0:
        return 0
    top = 1 << (s.bit_length() - 1)
    return sum(1 for size in position if size & top)


def compare_rules(truth: dict, rule_names=RULES) -> dict[str, dict]:
    """Hält Regeln gegen die Wahrheit (ein Durchlauf), gezählt in geordneten Stellungen; Ergebnis je Regelname.

    `missed`: P-Stellungen, die die Regel als N einstuft; `false_p`: N-Stellungen, die die Regel als P meldet.
    `smallest`: kleinste abweichende Multimenge (erst Steinzahl, dann lexikographisch), None ohne Abweichung."""
    out = {name: {"total": 0, "p_total": 0, "missed": 0, "false_p": 0, "smallest": None} for name in rule_names}
    for position, wins in truth.items():
        weight = arrangements(position)
        for name in rule_names:
            result = out[name]
            result["total"] += weight
            result["p_total"] += weight * (not wins)
            says_p = RULE_FUNCTIONS[name](position)
            if says_p and wins:
                result["false_p"] += weight
            elif not says_p and not wins:
                result["missed"] += weight
            if says_p == wins:  # Regel und Wahrheit widersprechen sich
                best = result["smallest"]
                if best is None or (sum(position), position) < (sum(best), best):
                    result["smallest"] = position
    return out


def compare_rule(truth: dict, rule_name: str) -> dict:
    """Eine Regel gegen die Wahrheit (siehe compare_rules)."""
    return compare_rules(truth, (rule_name,))[rule_name]


def state_counts(k: int, n: int) -> dict[str, int]:
    """Drei Zähleinheiten für k Haufen der Größe 0 bis n: geordnete Stellungen (n+1)^k, Multimengen C(n+k, k), Komponentenzustände k(n+1)."""
    return {"geordnet": (n + 1) ** k, "multimengen": comb(n + k, k), "komponenten": k * (n + 1)}


def max_n_live(k: int, limit: int, n_cap: int) -> int:
    """Größtes n (höchstens n_cap) mit höchstens `limit` Multimengen-Zuständen; mindestens 1 (n = 1 hat C(k+1, k) = k + 1 Zustände)."""
    n = 1
    while n < n_cap and comb(n + 1 + k, k) <= limit:
        n += 1
    return n
