"""Wahrheit für Nim (nim_truth.py) gegen Handrechnung auf Mini-Instanzen und Eigenschaften (DEMO-PLAYBOOK §1b).

Weder die Wahrheit noch diese Tests benutzen die Nim-Summe: die Handwerte sind von Hand ausgezählt."""

import itertools
from math import comb

import pytest

import nim_truth as T
from helpers_nim import nim_gewinnt


def test_k2_n3_p_set_is_the_diagonal(truth_2_3):
    """Handrechnung: (a, a) ist P, weil jeder Zug die Haufen ungleich macht und der Gegner sie wieder gleich macht."""
    assert sorted(p for p, wins in truth_2_3.items() if not wins) == [(a, a) for a in range(4)]
    assert len(truth_2_3) == comb(3 + 2, 2) == 10


def test_stellung_ohne_zug_ist_p_und_ein_nichtleerer_haufen_ist_n():
    t = T.solve_multiset(1, 5)
    assert t[(0,)] is False and all(t[(h,)] for h in range(1, 6))
    assert T.solve_multiset(3, 0) == {(0, 0, 0): False}


def test_handwerte_drei_haufen(truth_3_7):
    assert not T.is_win(truth_3_7, (1, 2, 3))      # (1,2,3): P
    assert T.is_win(truth_3_7, (1, 2, 4))          # N: z. B. der 4er-Haufen auf 3 gibt (1,2,3)
    assert T.is_win(truth_3_7, (3, 4, 5))
    assert T.winning_moves(truth_3_7, (3, 4, 5)) == [(0, 1)]      # nur Haufen 1: 3 auf 1 gibt (1,4,5), P
    assert not T.is_win(truth_3_7, (1, 4, 5))
    assert T.winning_moves(truth_3_7, (4, 3, 5)) == [(1, 1)]      # dieselbe Multimenge, andere Reihenfolge
    assert T.winning_moves(truth_3_7, (1, 2, 3)) == []


def test_haufen_7_11_13_haben_drei_gewinnzuege():
    truth = T.solve_multiset(3, 13)
    assert T.winning_moves(truth, (7, 11, 13)) == [(0, 6), (1, 10), (2, 12)]


def test_option_multisets_zeigt_jede_verschiedene_haufengroesse_einmal():
    assert sorted(T.option_multisets((1, 1, 2))) == [(0, 1, 1), (0, 1, 2), (1, 1, 1)]
    assert list(T.option_multisets((0, 0))) == []


def test_arrangements_von_hand():
    assert T.arrangements((1, 2, 3)) == 6 and T.arrangements((1, 1, 2)) == 3 and T.arrangements((2, 2, 2)) == 1 and T.arrangements((0, 0, 1, 1)) == 6
    assert sum(T.arrangements(t) for t in T.solve_multiset(3, 7)) == 8 ** 3


def test_p_count_von_hand_k2_und_k3():
    assert T.p_count(T.solve_multiset(2, 3)) == 4                 # die Diagonale
    assert T.p_count(T.solve_multiset(3, 3)) == 16                # 4^2: Handbeispiel und Zählung 2^(b(k-1)) mit b = 2


@pytest.mark.parametrize("k,n", [(1, 4), (2, 5), (3, 4), (4, 3)])
def test_eigenschaften_p_hat_nur_n_optionen_n_hat_eine_p_option(k, n):
    truth = T.solve_multiset(k, n)
    for position, wins in truth.items():
        options = list(T.option_multisets(position))
        if wins:
            assert any(not truth[o] for o in options), position
        else:
            assert all(truth[o] for o in options), position
        assert all(sum(o) < sum(position) for o in options)       # jeder Zug nimmt Steine


@pytest.mark.parametrize("k,n", [(2, 6), (3, 5), (4, 4)])
def test_multimengen_wahrheit_stimmt_mit_der_geordneten_rekursion_ueberein(k, n):
    truth = T.solve_multiset(k, n)
    for position in itertools.product(range(n + 1), repeat=k):
        assert truth[T.canonical(position)] == nim_gewinnt(position), position
    ordered_p = sum(1 for p in itertools.product(range(n + 1), repeat=k) if not nim_gewinnt(p))
    assert T.p_count(truth) == ordered_p


def test_ungueltige_eingaben_werden_abgelehnt():
    with pytest.raises(ValueError):
        T.solve_multiset(-1, 3)
    with pytest.raises(ValueError):
        T.solve_multiset(2, -1)
    with pytest.raises(KeyError):
        T.is_win(T.solve_multiset(2, 2), (0, 5))
