"""Münzspiele (nim_coins.py) gegen Handrechnung, Orakel über Mengen von Köpfen und die Aussagen des Plans."""

from math import comb

import numpy as np
import pytest

import nim_coins as K
from helpers_nim import menge_aus_maske, mex, muenz_gewinnt


def _wins_to_set(win, n):
    return {m for m in range(1 << n) if win[m]}


def test_optionen_von_hand_n3():
    """Köpfe auf Platz 2 und 3 (Maske 0b110). Turtles: Platz 2 allein (0b100) oder mit Platz 1 (0b101); Platz 3 allein (0b010) oder mit 1 (0b011) oder mit 2 (0b000)."""
    assert sorted(K.options_turtles(0b110, 3)) == sorted([0b100, 0b101, 0b010, 0b011, 0b000])
    # Ruler: Platz 2 ist Kopf: Plätze {2} oder {1, 2} drehen gibt 0b100 und 0b101; Platz 3 ist Kopf: {3}, {2, 3}, {1, 2, 3} drehen gibt 0b010, 0b000, 0b001
    assert sorted(K.options_ruler(0b110, 3)) == sorted([0b100, 0b101, 0b010, 0b000, 0b001])
    assert sorted(K.options_zwei(0b111, 3)) == sorted([0b100, 0b010, 0b001])
    assert list(K.options_zwei(0b001, 3)) == []                      # ein Kopf: kein Zug


def test_handwerte_aus_dem_plan():
    t = K.solve_coins("turtles", 4)
    assert t[0b0101] == 1 and 0 in [o for o in K.options_turtles(0b0101, 4) if not t[o]]       # Köpfe auf 1 und 3: N, beide umdrehen
    assert t[0] == 0
    r = K.solve_coins("ruler", 4)
    assert r[0b1100] == 1 and 0 in [o for o in K.options_ruler(0b1100, 4) if not r[o]]          # Köpfe auf 3 und 4: N
    z = K.solve_coins("zwei", 3)
    assert (z[0b111], z[0b011], z[0b001], z[0]) == (1, 1, 0, 0)                                  # drei Köpfe N, zwei N, ein Kopf P


def test_einzelwerte_ueber_das_produktspiel_ohne_mex():
    assert [K.coin_value_via_product("turtles", i) for i in range(1, 9)] == list(range(1, 9))
    assert [K.coin_value_via_product("ruler", i) for i in range(1, 9)] == [1, 2, 1, 4, 1, 2, 1, 8]
    assert [K.coin_value_via_product("zwei", i) for i in range(1, 7)] == [0] * 6


def test_einzelwerte_gegen_mex_rekursion_erst_nach_der_wahrheit():
    """Zweiter Weg: Grundy-Werte per mex aus den Optionswerten (Ruler-Münze 4: Optionswerte 0, 1, 3, 2, also mex 4)."""
    g_t, g_r = {}, {}
    for i in range(1, 17):
        g_t[i] = mex({0} | {g_t[j] for j in range(1, i)})
        opts, x = set(), 0
        for length in range(1, i + 1):
            if length > 1:
                x ^= g_r[i - length + 1]
            opts.add(x)
        g_r[i] = mex(opts)
    assert [g_r[i] for i in range(1, 9)] == [1, 2, 1, 4, 1, 2, 1, 8]
    assert {0, g_r[3], g_r[2] ^ g_r[3], g_r[1] ^ g_r[2] ^ g_r[3]} == {0, 1, 3, 2}
    for i in range(1, 11):
        assert K.coin_value_via_product("turtles", i) == g_t[i] and K.coin_value_via_product("ruler", i) == g_r[i]


@pytest.mark.parametrize("game", K.GAMES)
@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 7])
def test_wahrheit_gegen_orakel_ueber_mengen_von_koepfen(game, n):
    win = K.solve_coins(game, n)
    for m in range(1 << n):
        assert bool(win[m]) == muenz_gewinnt(game, menge_aus_maske(m, n), n), (game, n, m)


@pytest.mark.parametrize("n", range(2, 15))
def test_turtles_und_ruler_haben_keine_abweichung_mit_den_richtigen_werten(n):
    t, r = K.solve_coins("turtles", n), K.solve_coins("ruler", n)
    assert K.deviations(t, n, "turtles") == 0 and K.deviations(r, n, "ruler") == 0
    assert K.p_count(t) == K.p_count(r) == 2 ** (n - n.bit_length())               # P-Zahl 2^(n - Bitlänge von n)
    assert K.deviations(t, n, "ruler") == K.deviations(r, n, "turtles")            # die Falle ist symmetrisch
    assert (K.deviations(t, n, "ruler") > 0) == (n >= 3)                           # greift erst ab n = 3
    zwei = K.solve_coins("zwei", n)
    assert K.deviations(zwei, n, "null") == sum(comb(n, h) for h in range(n + 1) if h % 4 in (2, 3))
    assert all((not zwei[m]) == K.zwei_law_p(m) for m in range(1 << n))


def test_falle_bei_n_3_hat_zwei_abweichungen_von_hand():
    """n = 3, Turtles-Wahrheit gegen die Ruler-Werte (1, 2, 1): wahr ist P für {} und {1, 2, 3} (1 XOR 2 XOR 3 = 0), vorhergesagt wird P für {} und {1, 3} (1 XOR 1 = 0)."""
    t = K.solve_coins("turtles", 3)
    assert [m for m in range(8) if not t[m]] == [0b000, 0b111]
    assert [m for m in range(8) if K.values_xor_array(3, "ruler")[m] == 0] == [0b000, 0b101]
    assert K.deviations(t, 3, "ruler") == 2
    assert K.deviations(K.solve_coins("turtles", 2), 2, "ruler") == 0       # bei n = 2 stimmen beide Tabellen überein (Werte 1, 2)


@pytest.mark.parametrize("n,p,falle,zwei", [(8, 16, 24, 120), (12, 256, 448, 2080), (14, 1024, 1792, 8256), (16, 2048, 3584, 32640)])
def test_tabelle_3_des_plans_neu_gerechnet(n, p, falle, zwei):
    t = K.solve_coins("turtles", n)
    assert (K.p_count(t), K.deviations(t, n, "ruler")) == (p, falle)
    assert K.deviations(K.solve_coins("zwei", n), n, "null") == zwei


def test_values_xor_array_von_hand():
    """n = 3, Turtles-Werte 1, 2, 3: Belegung 0b101 (Köpfe 1 und 3) hat 1 XOR 3 = 2, 0b111 hat 1 XOR 2 XOR 3 = 0."""
    arr = K.values_xor_array(3, "turtles")
    assert arr.tolist() == [0, 1, 2, 3, 3, 2, 1, 0]
    assert K.values_xor_array(4, "ruler")[0b1100] == 1 ^ 4 and K.values_xor_array(2, "null").tolist() == [0, 0, 0, 0]


def test_maske_und_koepfe_sind_umkehrbar():
    assert K.mask_from_heads([1, 3], 4) == 0b0101 and K.heads_of(0b0101, 4) == [1, 3] and K.mask_from_heads([], 3) == 0
    with pytest.raises(ValueError):
        K.mask_from_heads([4], 3)
    with pytest.raises(ValueError):
        K.mask_from_heads([0], 3)


def test_winning_options_fuehren_in_p_belegungen():
    win = K.solve_coins("turtles", 6)
    for m in range(1 << 6):
        opts = K.winning_options("turtles", m, 6, win)
        assert bool(opts) == bool(win[m]) and all(not win[o] for o in opts)


def test_deviations_ist_vektorisiert_gleich_der_schleife():
    n = 7
    win = K.solve_coins("ruler", n)
    for table in K.TABLES:
        loop = 0
        for m in range(1 << n):
            x = 0
            for i in range(1, n + 1):
                if m >> (i - 1) & 1:
                    x ^= K.VALUE_FUNCTIONS[table](i)
            loop += (not win[m]) != (x == 0)
        assert K.deviations(win, n, table) == loop
    assert isinstance(K.values_xor_array(3, "turtles"), np.ndarray)
