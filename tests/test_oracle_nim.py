"""Orakel-Test (DEMO-PLAYBOOK §12): jede Kernroutine gegen einen anderen Rechenweg, der die Definition erneut umsetzt.

* Nim: die Wahrheit über Multimengen (nim_truth.solve_multiset) gegen eine rekursive Wahrheit über geordnete Stellungen mit ausdrücklich erzeugten Zügen
  (tests/helpers_nim.py), auf allen Zellen k = 1 bis 4, n = 0 bis 6; erst danach die Regel (Nim-Summe) gegen beide.
* Münzen: die Wahrheit über Bitmasken (nim_coins.solve_coins) gegen eine Wahrheit über Mengen von Köpfen mit eigener Zugerzeugung; die Wertetabellen gegen beide.
* Handnetz: vektorisiert gegen die skalare Rechnung und gegen die Wahrheit; Test- und Trainingsstellungen sind getrennt (Mengenprüfung steht in test_net.py).
Weder die Wahrheit noch die Orakel benutzen XOR oder mex; beides kommt erst nach der Wahrheit als Regel oder Zweitverfahren."""

import itertools

import pytest

import nim_coins as K
import nim_core as C
import nim_truth as T
from helpers_nim import menge_aus_maske, nim_gewinnt, nim_p_menge, muenz_gewinnt


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_wahrheit_ueber_multimengen_gleich_wahrheit_ueber_geordnete_stellungen(k):
    for n in range(0, 7):
        truth = T.solve_multiset(k, n)
        for position in itertools.product(range(n + 1), repeat=k):
            assert truth[T.canonical(position)] == nim_gewinnt(position), (k, n, position)


@pytest.mark.parametrize("k,n", [(1, 6), (2, 6), (3, 6), (4, 5)])
def test_p_menge_ist_genau_die_menge_der_stellungen_mit_nim_summe_null(k, n):
    assert nim_p_menge(k, n) == {p for p in itertools.product(range(n + 1), repeat=k) if C.nim_sum(p) == 0}


@pytest.mark.parametrize("game", K.GAMES)
def test_muenzwahrheit_ueber_masken_gleich_wahrheit_ueber_koepfe(game):
    for n in range(0, 9):
        win = K.solve_coins(game, n)
        for mask in range(1 << n):
            assert bool(win[mask]) == muenz_gewinnt(game, menge_aus_maske(mask, n), n), (game, n, mask)


def test_wertetabellen_gegen_die_unabhaengige_wahrheit():
    for n in range(2, 9):
        for game, table in (("turtles", "turtles"), ("ruler", "ruler")):
            assert all(muenz_gewinnt(game, menge_aus_maske(m, n), n) == (K.values_xor_array(n, table)[m] != 0) for m in range(1 << n)), (game, n)
        assert all(muenz_gewinnt("zwei", menge_aus_maske(m, n), n) == (bin(m).count("1") % 4 in (2, 3)) for m in range(1 << n)), n


def test_orakel_findet_einen_eingebauten_fehler():
    """Mutationsprobe von Hand: eine Wahrheit, die nie einen ganzen Haufen nimmt (Zug auf 0 verboten), stimmt nicht mit der Nim-Summe überein."""
    wrong = {}
    for position in itertools.combinations_with_replacement(range(8), 3):
        wrong[position] = any(not wrong[tuple(sorted(position[:i] + (d,) + position[i + 1:]))] for i, h in enumerate(position) for d in range(1, h))
    assert sum(1 for p, w in wrong.items() if (not w) != (C.nim_sum(p) == 0)) > 0
    # und dieselbe Zelle mit der richtigen Wahrheit stimmt überall
    right = T.solve_multiset(3, 7)
    assert sum(1 for p, w in right.items() if (not w) != (C.nim_sum(p) == 0)) == 0
