"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): k = 1, n = 0, n = 1, 2^b - 1 gegen 2^b, leere Belegung, n = 2 der Münzfalle, Eingabetexte."""

import pytest

import nim_coins as K
import nim_core as C
import nim_scenario as S
import nim_truth as T


def test_ein_haufen_nur_der_leere_haufen_ist_p():
    truth = T.solve_multiset(1, 6)
    assert [h for (h,), wins in truth.items() if not wins] == [0]
    assert T.winning_moves(truth, (4,)) == [(0, 0)] and C.xor_winning_moves((4,)) == [(0, 0)]


def test_n_gleich_null_nur_die_leere_stellung_und_sie_ist_p():
    for k in (1, 2, 5):
        truth = T.solve_multiset(k, 0)
        assert truth == {(0,) * k: False} and T.p_count(truth) == 1
        cmp = C.compare_rules(truth)
        assert all(r["missed"] == r["false_p"] == 0 and r["smallest"] is None for r in cmp.values())


def test_n_gleich_eins_p_genau_bei_gerader_zahl_einzelner_steine():
    """Haufen 0 oder 1 (Misère-frei im Normalspiel): P genau, wenn die Zahl der Einser gerade ist, also Nim-Summe 0."""
    for k in range(1, 7):
        truth = T.solve_multiset(k, 1)
        assert all((not wins) == (sum(p) % 2 == 0) for p, wins in truth.items())
        assert T.p_count(truth) == 2 ** (k - 1)


def test_anteil_springt_zwischen_zwei_hoch_b_minus_1_und_zwei_hoch_b():
    """k = 3: n = 7 hat 64 von 512 P (1/8), n = 8 nur 67 von 729 (0,0919): der Anteil ist an den Zahlen 2^b - 1 am größten."""
    assert T.p_count(T.solve_multiset(3, 7)) * 729 > T.p_count(T.solve_multiset(3, 8)) * 512
    assert T.p_count(T.solve_multiset(3, 8)) == 67


def test_zustandszahlen_an_den_raendern():
    assert C.state_counts(1, 0) == {"geordnet": 1, "multimengen": 1, "komponenten": 1}
    assert C.state_counts(10, 1)["multimengen"] == 11
    assert C.max_n_live(12, 100_000, 100) == 7 and C.max_n_live(10, 100_000, 100) == 9 and C.max_n_live(1, 100_000, 100) == 100
    assert C.max_n_live(3, 1, 100) == 1       # selbst bei zu kleinem Limit höchstens die untere Reglergrenze


def test_leere_belegung_und_n_gleich_null_bei_den_muenzen():
    for game in K.GAMES:
        win = K.solve_coins(game, 0)
        assert list(win) == [0] and K.p_count(win) == 1 and K.deviations(win, 0, "turtles") == 0
        assert K.solve_coins(game, 3)[0] == 0                              # keine Köpfe: P
    with pytest.raises(ValueError):
        K.solve_coins("turtles", -1)


def test_n_gleich_zwei_die_falle_greift_noch_nicht():
    t, r = K.solve_coins("turtles", 2), K.solve_coins("ruler", 2)
    assert list(t) == list(r) and K.deviations(t, 2, "ruler") == 0 and K.deviations(r, 2, "turtles") == 0


def test_ein_kopf_bei_zwei_koepfe_ist_p_und_eine_einzelne_muenze_hat_wert_null():
    assert K.solve_coins("zwei", 5)[0b00100] == 0 and K.coin_value_via_product("zwei", 5) == 0


def test_stellung_lesen_formatieren_und_wuerfeln():
    assert S.parse_stellung("3, 4, 5") == (3, 4, 5) and S.parse_stellung("3 4;5") == (3, 4, 5) and S.parse_stellung("  7 ") == (7,)
    assert S.parse_stellung("") is None and S.parse_stellung("a, 2") is None and S.parse_stellung("-1, 2") is None and S.parse_stellung("1.5") is None
    assert S.format_stellung((3, 4, 5)) == "3, 4, 5"
    assert S.draw_stellung(4, 7, 35) == S.draw_stellung(4, 7, 35) and all(0 <= h <= 7 for h in S.draw_stellung(4, 7, 35))
    assert S.draw_stellung(5, 0, 1) == (0,) * 5
    assert S.draw_stellung(6, 100, 1) != S.draw_stellung(6, 100, 2)
    with pytest.raises(ValueError):
        S.draw_stellung(0, 5, 1)


def test_stellung_passt_oder_wird_durch_die_gewuerfelte_ersetzt():
    assert S.fit_stellung("1, 2, 3", 3, 7, 35) == ((1, 2, 3), True)
    position, accepted = S.fit_stellung("1, 2, 3", 4, 7, 35)                # falsche Länge
    assert not accepted and position == S.draw_stellung(4, 7, 35)
    assert S.fit_stellung("1, 2, 9", 3, 7, 35)[1] is False                  # Haufen größer als n
    assert S.fit_stellung("", 3, 7, 35)[1] is False and S.fit_stellung("0, 0, 0", 3, 0, 35) == ((0, 0, 0), True)
