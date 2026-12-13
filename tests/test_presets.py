"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset zeigt, was sein Name sagt."""

import pytest

import nim_constants as C
import nim_core as CORE
import nim_evaluation as ev
import nim_presets as P
import nim_truth as T
from nim_scenario import parse_stellung


def _full(name):
    """Alle Einstellungen eines Presets (fehlende Schlüssel bekommen den Standardwert)."""
    return {key: C.PRESETS[name].get(key, C.DEFAULT_SETTINGS[key]) for key in P.PRESET_KEYS}


def test_every_preset_has_help_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_first_preset_is_the_default_and_equals_the_default_settings():
    assert C.PRESETS[next(iter(C.PRESETS))] == {}
    assert set(C.DEFAULT_SETTINGS) == set(P.PRESET_KEYS)
    for state_key, spec in P.SETTING_SPECS.items():
        assert C.DEFAULT_SETTINGS[P.KEY_OF_STATE[state_key]] == spec.default


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_values_are_inside_the_bounds(name):
    full = _full(name)
    for key, value in full.items():
        spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
        if spec.lo is not None:
            assert spec.lo <= value <= spec.hi, (name, key)
        if spec.choices is not None:
            assert value in spec.choices, (name, key)
    assert full["n"] <= P.n_limit(full["k"]), name
    position = parse_stellung(full["stellung"])
    assert position is not None and len(position) == full["k"] and all(0 <= h <= full["n"] for h in position), name
    heads = parse_stellung(full["koepfe"])
    assert heads is not None and all(1 <= i <= full["muenz_n"] for i in heads) and len(set(heads)) == len(heads), name


def test_jedes_preset_zeigt_was_sein_name_sagt():
    """Je Preset die Zahl, die sein Name behauptet, aus der Rechnung (Verdikt-Zeile: Experimente und Reiter)."""
    full = _full("Zwei Haufen")
    assert full["k"] == 2 and C.PRESETS["Zwei Haufen"]["stellung"] == "3, 5"
    t = T.solve_multiset(2, 7)
    assert T.is_win(t, (3, 5)) and [h for (h, g), w in t.items() if not w and h == g] == list(range(8))
    assert not T.is_win(T.solve_multiset(3, 7), (1, 2, 3)) and _full("(1, 2, 3) ist P")["stellung"] == "1, 2, 3"
    full = _full("Sieben Steine (1/8)")
    assert (full["k"], full["n"]) == (5, 7) and T.p_count(T.solve_multiset(5, 7)) * 8 == 8 ** 5
    full = _full("Falle: Spiegelregel bei drei Haufen")
    cmp = CORE.compare_rule(T.solve_multiset(full["k"], full["n"]), full["regel"])
    assert (full["k"], full["n"], full["regel"]) == (3, 30, "spiegel") and (cmp["missed"], cmp["p_total"], cmp["false_p"]) == (840, 931, 0)
    kind, text = ev.verdict_rule(full["regel"], full["k"], full["n"], cmp)
    assert kind == "warning" and "840 von 931" in text.replace(" ", " ")
    for name, game, table, kind_expected in (("Turtles n = 8", "turtles", "turtles", "success"), ("Falle: Ruler-Werte auf Turtles", "turtles", "ruler", "warning"),
                                             ("Gegenfall: zwei Köpfe", "zwei", "null", "warning")):
        full = _full(name)
        assert (full["reiter"], full["spiel"], full["tabelle"], full["muenz_n"]) == ("verkleidung", game, table, 8)
    assert _full("Netz k = 5")["reiter"] == "lernen" and _full("Netz k = 9")["netz_k"] == 9 and _full("Netz k = 9")["kod"] == "binaer"


def test_n_limit_haelt_die_live_grenze_ein():
    from math import comb

    for k in range(C.K_MIN, C.K_MAX + 1):
        n = P.n_limit(k)
        assert C.N_MIN <= n <= C.N_CAP and (n == C.N_CAP or comb(n + k, k) <= C.LIVE_LIMIT < comb(n + 1 + k, k))
    assert P.n_limit(10) == 9 and P.n_limit(3) == 82 and P.n_limit(1) == 100


def test_permalink_und_adressen_sind_eindeutig():
    params = [spec.url_param for spec in P.SETTING_SPECS.values()]
    assert len(params) == len(set(params))
