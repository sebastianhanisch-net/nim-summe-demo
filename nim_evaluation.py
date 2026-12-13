"""Kennzahlen, Verdikte (reine Funktionen: Art, Text) und das Laden der eingefrorenen Tabellen.

Jedes Verdikt der App ist `verdict_*(...) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`, tests/test_verdicts.py prüft Schwellen und jede Zahl im Text."""

from __future__ import annotations

import json
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import median

import nim_constants as C
from nim_coins import GAME_LABELS, MATCHING_TABLE, TABLE_LABELS
from nim_core import RULE_LABELS
from nim_net import ENCODING_LABELS
from nim_scenario import format_stellung

NBSP = " "
ROOT = Path(__file__).resolve().parent


def fi(value) -> str:
    """Ganze Zahl mit geschütztem Leerzeichen als Tausendertrenner: 371 293."""
    return f"{int(value):,}".replace(",", NBSP)


def fd(value: float, digits: int = 3) -> str:
    """Dezimalzahl mit Komma: 0,667."""
    return f"{value:.{digits}f}".replace(".", ",")


def fp(value: float, digits: int = 1) -> str:
    """Prozentzahl (Wert schon mal 100) mit Komma und geschütztem Leerzeichen: 12,5 %."""
    return f"{value:.{digits}f}".replace(".", ",") + NBSP + "%"


def plural(count: int, singular: str, plural_form: str) -> str:
    return singular if count == 1 else plural_form


@lru_cache(maxsize=None)
def load_data(name: str) -> dict:
    """Eingefrorene Tabelle aus data/ (siehe tools/nim_make_tables.py); Name wie in C.DATA_FILES."""
    return json.loads((ROOT / C.DATA_FILES[name]).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Reiter Nim: Rückwärts rechnen (E1)
def verdict_truth(k: int, n: int, p_total: int, total: int, agree: int, position, wins: bool, n_moves: int) -> tuple[str, str]:
    """Kernfrage des Reiters Nim: Anteil P, Übereinstimmung der Nim-Summe mit der Wahrheit, Gewinnzüge der gewählten Stellung."""
    head = (f"k = {k}, n = {n}: {fi(p_total)} von {fi(total)} Stellungen sind P ({fp(100 * p_total / total)}); "
            f"die Nim-Summe stimmt in {fi(agree)} von {fi(total)} überein; ")
    if wins:
        tail = f"({format_stellung(position)}) ist N und hat genau {n_moves} {plural(n_moves, 'Gewinnzug', 'Gewinnzüge')}."
    else:
        tail = f"({format_stellung(position)}) ist P: Der Ziehende verliert, es gibt keinen Gewinnzug."
    return ("success" if agree == total else "error"), head + tail


# ---------------------------------------------------------------- Eine Regel aus einer Zelle (E2)
def verdict_rule(rule: str, k: int, n: int, cmp: dict) -> tuple[str, str]:
    """Abweichungen einer Regel von der Wahrheit in dieser Zelle, getrennt nach Richtung, mit kleinster abweichender Stellung."""
    head = f"{RULE_LABELS[rule]}, k = {k}, n = {n}: "
    missed, false_p = cmp["missed"], cmp["false_p"]
    if missed == 0 and false_p == 0:
        return "success", head + f"0 Abweichungen auf allen {fi(cmp['total'])} Stellungen ({fi(cmp['p_total'])} davon P)."
    n_total = cmp["total"] - cmp["p_total"]
    parts = []
    parts.append(f"{fi(missed)} von {fi(cmp['p_total'])} P-Stellungen werden als N eingestuft" if missed else "keine übersehene P-Stellung")
    parts.append(f"{fi(false_p)} von {fi(n_total)} N-Stellungen werden als P gemeldet" if false_p else "keine falsche P-Aussage")
    return "warning", head + "; ".join(parts) + f"; kleinste abweichende Stellung: ({format_stellung(cmp['smallest'])})."


# ---------------------------------------------------------------- Was kostet die Wahrheit? (E3)
def verdict_counts(k: int, n: int, counts: dict) -> tuple[str, str]:
    """Drei Zähleinheiten für dieselbe Zelle; ohne Aussage über eine Suche."""
    factor = counts["geordnet"] / counts["multimengen"]
    return "info", (f"k = {k}, n = {n}: {fi(counts['geordnet'])} geordnete Stellungen, {fi(counts['multimengen'])} Multimengen (Faktor {fd(factor, 1)}), "
                    f"{fi(counts['komponenten'])} Komponentenzustände. Das sind Zählungen der Zustände; wie viel eine faire Suche (Abbruch beim ersten Gewinnzug, Transposition) "
                    "davon braucht, ist hier nicht gemessen.")


# ---------------------------------------------------------------- Wie selten ist P? (E5)
def raster_cell(rows: list[dict], k: int, n: int) -> tuple[int, int] | None:
    for row in rows:
        if row["k"] == k and row["n"] == n:
            return row["p"], row["total"]
    return None


def verdict_raster(k: int, n: int, p: int, total: int, rows: list[dict]) -> tuple[str, str]:
    """Anteil P in der gewählten Zelle und, soweit eingefroren, über alle Zellen derselben Haufengröße n."""
    cell = f"k = {k}, n = {n}: {fi(p)} von {fi(total)} Stellungen sind P ({fd(p / total, 4)})."
    shares = {row["k"]: Fraction(row["p"], row["total"]) for row in rows if row["n"] == n}
    if len(shares) >= 2 and len(set(shares.values())) == 1:
        share = next(iter(shares.values()))
        ks = sorted(shares)
        return "success", cell + f" Über alle eingefrorenen Zellen k = {ks[0]} bis {ks[-1]} bei n = {n}: genau {share.numerator}/{share.denominator}."
    if shares:
        low, high = min(shares.values()), max(shares.values())
        ks = sorted(shares)
        return "info", cell + f" Über die eingefrorenen Zellen k = {ks[0]} bis {ks[-1]} bei n = {n}: von {fd(float(low), 4)} bis {fd(float(high), 4)}."
    return "info", cell + f" Für n = {n} ist keine Zelle eingefroren."


# ---------------------------------------------------------------- Nim in Verkleidung (E4)
def verdict_coins(game: str, table: str, n: int, dev: int, p: int, law_holds: bool | None) -> tuple[str, str]:
    """Abweichungen der Vorhersage „P genau bei XOR der Kopfwerte gleich 0“ für ein Spiel, eine Wertetabelle und n Münzen."""
    total = 2 ** n
    text = f"{GAME_LABELS[game]}, n = {n}, Wertetabelle „{TABLE_LABELS[table]}“: {fi(dev)} von {fi(total)} Belegungen weichen ab, {fi(p)} Belegungen sind P."
    if table != MATCHING_TABLE[game]:
        text += " Das ist nicht die Wertetabelle dieses Spiels."
    if law_holds is not None:
        text += " Gemessen: P genau bei einer Kopfzahl modulo 4 in {0, 1}" + (": gilt für alle Belegungen." if law_holds else ": gilt nicht für alle Belegungen.")
    return ("success" if dev == 0 else "warning"), text


# ---------------------------------------------------------------- Nim lernen (E6)
def net_row(rows: list[dict], kod: str, k: int, setup: str = "minibatch") -> dict | None:
    for row in rows:
        if row["kod"] == kod and row["k"] == k and row["setup"] == setup:
            return row
    return None


def verdict_net(k: int, kod: str, hand_errors: int, hand_tested: int, row: dict | None) -> tuple[str, str]:
    """Handnetz (Darstellbarkeit) und trainiertes Netz (Trainierbarkeit, nur dieser Aufbau) nebeneinander."""
    hand = f"Handnetz k = {k} ({3 * k} Einheiten): {fi(hand_errors)} Fehler auf {fi(hand_tested)} Stellungen. "
    if row is None:
        return "info", hand + f"Trainiertes Netz ({ENCODING_LABELS[kod]}): für k = {k} nicht gemessen."
    test = row["test"]
    med = median(test)
    text = (f"Trainiertes Netz ({ENCODING_LABELS[kod]}, {len(test)} Zufalls-Seeds): Test-Median {fd(med)} [{fd(min(test))}; {fd(max(test))}] auf ungesehenen Stellungen")
    if med >= C.LEARNED_AT:
        return ("success" if hand_errors == 0 else "error"), hand + text + ": gelernt (Median mindestens 0,95)."
    if med <= C.GUESSING_AT:
        return ("warning" if hand_errors == 0 else "error"), hand + text + ": im Bereich des Ratens (Raten liegt bei 0,500)."
    return ("info" if hand_errors == 0 else "error"), hand + text + ": teilweise gelernt."
