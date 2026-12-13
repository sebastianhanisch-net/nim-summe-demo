"""Regeln und Zählungen (nim_core.py) gegen die Wahrheit und gegen Handrechnung; der Satz von Bouton wird auf jeder Stellung der Zellen geprüft."""

from fractions import Fraction
from math import comb

import pytest

import nim_core as C
import nim_truth as T

BOUTON_CELLS = [(2, 7), (3, 7), (4, 7), (5, 7), (2, 100), (3, 40), (4, 20), (5, 12), (6, 9), (3, 15), (4, 10), (6, 7), (7, 5), (8, 4), (9, 3), (10, 3)]
P_COUNTS = {(2, 100): 101, (3, 40): 1267, (4, 20): 6585, (5, 12): 23221, (6, 9): 65440, (3, 15): 256, (4, 10): 965, (6, 7): 32768,
            (7, 5): 35008, (8, 4): 49649, (9, 3): 65536, (10, 3): 262144}


def test_nim_sum_von_hand():
    assert C.nim_sum((1, 2, 3)) == 0 and C.nim_sum((3, 4, 5)) == 2 and C.nim_sum((7, 11, 13)) == 1 and C.nim_sum(()) == 0 and C.nim_sum((6,)) == 6


def test_gewinnzug_von_hand_3_4_5():
    """s = 2: nur der Haufen 3 hat Bit 1 (3 XOR 2 = 1 < 3; 4 XOR 2 = 6 > 4; 5 XOR 2 = 7 > 5), Ziel (1, 4, 5)."""
    assert C.xor_winning_moves((3, 4, 5)) == [(0, 1)]
    assert C.xor_winning_moves((1, 2, 3)) == []
    assert C.xor_winning_moves((7, 11, 13)) == [(0, 6), (1, 10), (2, 12)]
    assert C.top_bit_count((3, 4, 5)) == 1 and C.top_bit_count((7, 11, 13)) == 3 and C.top_bit_count((1, 2, 3)) == 0


@pytest.mark.parametrize("k,n", BOUTON_CELLS)
def test_bouton_gegen_wahrheit_auf_jeder_stellung_der_zelle(k, n):
    truth = T.solve_multiset(k, n)
    for position, wins in truth.items():
        assert (not wins) == (C.nim_sum(position) == 0), position
        if wins:
            moves = C.xor_winning_moves(position)
            assert moves, position
            i, new = moves[0]
            assert not truth[T.canonical(position[:i] + (new,) + position[i + 1:])], position
    if (k, n) in P_COUNTS:
        assert T.p_count(truth) == P_COUNTS[(k, n)]
    assert len(truth) == comb(n + k, k)


def test_p_zahlen_n_gleich_7_sind_8_hoch_k_minus_1():
    assert [T.p_count(T.solve_multiset(k, 7)) for k in (2, 3, 4, 5)] == [8, 64, 512, 4096]


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_anteil_p_ist_zwei_hoch_minus_b_bei_n_gleich_zwei_hoch_b_minus_1(b):
    n = 2 ** b - 1
    for k in range(2, 7):
        nP = T.p_count(T.solve_multiset(k, n))
        assert nP == 2 ** (b * (k - 1)), (k, n)
        assert Fraction(nP, (n + 1) ** k) == Fraction(1, 2 ** b)


def test_p_zahlen_k3_fuer_n_bis_15():
    expected = [4, 7, 16, 19, 28, 43, 64, 67, 76, 91, 112, 139, 172, 211, 256]
    assert [T.p_count(T.solve_multiset(3, n)) for n in range(1, 16)] == expected


@pytest.mark.parametrize("k,n,p_total,missed_mirror,false_p_sum", [
    (2, 7, 8, 0, 24), (2, 15, 16, 0, 112), (2, 30, 31, 0, 450), (3, 7, 64, 42, 192), (3, 15, 256, 210, 1792), (3, 30, 931, 840, 13965),
    (4, 7, 512, 336, 1536), (4, 15, 4096, 3360, 28672), (5, 7, 4096, 3360, 12288), (5, 12, 23221, 21060, 162426), (6, 7, 32768, 26880, 98304)])
def test_kandidatenregeln_gegen_die_wahrheit(k, n, p_total, missed_mirror, false_p_sum):
    cmps = C.compare_rules(T.solve_multiset(k, n))
    assert cmps["xor"]["p_total"] == p_total and cmps["xor"]["missed"] == 0 and cmps["xor"]["false_p"] == 0
    assert cmps["spiegel"]["missed"] == missed_mirror and cmps["spiegel"]["false_p"] == 0          # hinreichend, nicht notwendig
    assert cmps["gerade"]["missed"] == 0 and cmps["gerade"]["false_p"] == false_p_sum              # notwendig, nicht hinreichend
    assert cmps["xor"]["total"] == (n + 1) ** k


def test_kleinste_gegenbeispiele_von_hand():
    assert C.compare_rule(T.solve_multiset(3, 7), "spiegel")["smallest"] == (1, 2, 3)      # P, aber kein Paar
    assert C.compare_rule(T.solve_multiset(2, 7), "gerade")["smallest"] == (0, 2)          # Summe 2 gerade, aber N (der Haufen 2 wird genommen)
    assert C.compare_rule(T.solve_multiset(2, 7), "xor")["smallest"] is None
    assert C.compare_rule(T.solve_multiset(2, 30), "spiegel")["smallest"] is None          # bei zwei Haufen gleichwertig
    assert C.compare_rule(T.solve_multiset(2, 1), "gerade")["smallest"] is None            # (0,1) und (1,1): die Regel stimmt bei n = 1


def test_regeln_von_hand():
    assert C.rule_mirror((0, 2, 2)) and C.rule_mirror((0, 0, 0)) and not C.rule_mirror((1, 2, 3)) and C.rule_mirror((1, 1, 2, 2)) and not C.rule_mirror((1, 1, 1))
    assert C.rule_even_total((1, 3)) and not C.rule_even_total((1, 2)) and C.rule_even_total(())


GEWINNZUG_CELLS = {(3, 7): (448, 336, 3), (3, 15): (3840, 2880, 3), (4, 10): (13676, 10576, 3), (5, 7): (28672, 8960, 5)}


@pytest.mark.parametrize("k,n", list(GEWINNZUG_CELLS))
def test_zahl_der_gewinnzuege_ist_zahl_der_haufen_mit_dem_hoechsten_bit(k, n):
    import itertools

    truth = T.solve_multiset(k, n)
    n_stellungen = genau_eins = maximum = 0
    for position in itertools.product(range(n + 1), repeat=k):
        if T.is_win(truth, position):
            moves = T.winning_moves(truth, position)
            assert len(moves) == C.top_bit_count(position), position
            assert sorted(moves) == sorted(C.xor_winning_moves(position)), position
            n_stellungen += 1
            genau_eins += len(moves) == 1
            maximum = max(maximum, len(moves))
    assert (n_stellungen, genau_eins, maximum) == GEWINNZUG_CELLS[(k, n)]


def test_zustandszahlen_von_hand():
    assert C.state_counts(5, 12) == {"geordnet": 371293, "multimengen": 6188, "komponenten": 65}      # 13^5, C(17,5), 5*13
    assert C.state_counts(6, 9) == {"geordnet": 1000000, "multimengen": 5005, "komponenten": 60}
    assert C.state_counts(3, 78) == {"geordnet": 493039, "multimengen": 85320, "komponenten": 237}     # 79^3, C(81,3), 3*79
    assert C.state_counts(10, 9)["geordnet"] == 10 ** 10 and C.state_counts(10, 9)["multimengen"] == 92378
    assert round(371293 / 6188, 1) == 60.0 and round(10 ** 6 / 5005, 1) == 199.8


def test_live_grenze_je_k():
    """Größtes n mit höchstens 100 000 Multimengen-Zuständen, ohne Obergrenze des Reglers (n_cap sehr groß): Tabelle 2 des Plans, nachgerechnet."""
    assert [C.max_n_live(k, 100_000, 10 ** 6) for k in range(2, 13)] == [445, 82, 36, 23, 16, 13, 11, 10, 9, 8, 7]
    assert C.max_n_live(2, 100_000, 100) == 100 and C.max_n_live(1, 100_000, 100) == 100        # die Obergrenze des Reglers
    for k in range(2, 13):
        n = C.max_n_live(k, 100_000, 10 ** 6)
        assert comb(n + k, k) <= 100_000 < comb(n + 1 + k, k)
