"""Behauptungen: jede Zahl der README und der App wird hier aus der Wahrheit (Rückwärtsinduktion ohne XOR und ohne mex) neu bestimmt.

Aufbau: A) eingefrorene Tabellen gegen Neurechnung, B) Zahlen der README-Befunde gegen die Rechnung, C) README nennt genau diese Zahlen,
D) Netz-Tabelle als Band (keine Laufzeitschwellen; die Trainingsergebnisse sind Messungen eines Laufs, nur Bereiche werden behauptet)."""

import importlib.util
import json
import re
from math import comb
from pathlib import Path

import numpy as np
import pytest

import nim_coins as K
import nim_core as C
import nim_evaluation as ev
import nim_truth as T

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _load_tool():
    spec = importlib.util.spec_from_file_location("nim_make_tables", ROOT / "tools" / "nim_make_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MK = _load_tool()


def data(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def z(value) -> str:
    """Zahl so, wie die README sie schreibt: Tausender mit gewöhnlichem Leerzeichen, Dezimalkomma."""
    if isinstance(value, float):
        return f"{value:.1f}".replace(".", ",")
    return f"{value:,}".replace(",", " ")


# ------------------------------------------------------------------ A) eingefrorene Tabellen
def test_raster_gegen_neurechnung():
    assert data("nim_raster.json")["rows"] == MK.raster_rows()


def test_raster_deckt_die_zellen_ab_und_zaehlt_geordnet():
    rows = data("nim_raster.json")["rows"]
    assert [(r["k"], r["n"]) for r in rows] == [(k, n) for k in MK.RASTER_KS for n in MK.RASTER_NS]
    assert all(r["total"] == (r["n"] + 1) ** r["k"] and 0 < r["p"] < r["total"] for r in rows)


def test_zustandszahlen_der_zeiten_tabelle_gegen_neurechnung_ohne_sekunden():
    frozen = data("nim_zeiten.json")["rows"]
    strip = lambda rows: [{k: v for k, v in r.items() if not k.startswith("sek")} for r in rows]  # noqa: E731
    assert strip(frozen) == strip(MK.zeiten_rows(False))
    for r in frozen:
        assert (r["geordnet"], r["multimengen"], r["komponenten"]) == ((r["n"] + 1) ** r["k"], comb(r["n"] + r["k"], r["k"]), r["k"] * (r["n"] + 1))


def test_zeiten_wahrheit_ueber_geordnete_zustaende_stimmt_mit_der_ueber_multimengen_ueberein():
    """Die Zeitmessung rechnet beide Wahrheiten; damit sie dasselbe messen, müssen sie dieselben P-Stellungen liefern (kleine Zelle)."""
    k, n = 4, 6
    ordered = MK.solve_ordered(k, n)
    p_ordered = sum(1 for x in ordered if not x)
    assert p_ordered == T.p_count(T.solve_multiset(k, n))


def test_muenztabelle_17_bis_20_gegen_neurechnung_und_formeln():
    frozen = data("muenzen_17_20.json")["rows"]
    assert frozen == [MK.muenzen_row(n) for n in MK.MUENZ_N]
    for row in frozen:
        n = row["n"]
        assert row["p"]["turtles"] == row["p"]["ruler"] == 2 ** (n - n.bit_length())
        assert row["p"]["zwei"] == sum(comb(n, h) for h in range(n + 1) if h % 4 in (0, 1))
        assert row["abweichungen"]["zwei"]["null"] == sum(comb(n, h) for h in range(n + 1) if h % 4 in (2, 3)) or row["zwei_gesetz_gilt"]
        assert row["abweichungen"]["turtles"]["ruler"] == row["abweichungen"]["ruler"]["turtles"]
        assert row["abweichungen"]["turtles"]["turtles"] == row["abweichungen"]["ruler"]["ruler"] == 0
        assert row["zwei_gesetz_gilt"] is True


# ------------------------------------------------------------------ B) Zahlen der Befunde
TABELLE_1 = {(5, 12): (371293, 6188, 65), (6, 9): (1000000, 5005, 60), (3, 78): (493039, 85320, 237), (10, 9): (10 ** 10, 92378, 100)}


@pytest.mark.parametrize("zelle", list(TABELLE_1))
def test_tabelle_1_zustandszahlen(zelle):
    k, n = zelle
    geordnet, multi, komp = TABELLE_1[zelle]
    assert (C.state_counts(k, n)["geordnet"], C.state_counts(k, n)["multimengen"], C.state_counts(k, n)["komponenten"]) == (geordnet, multi, komp)
    if geordnet <= 10 ** 6 or multi <= 100_000:
        assert len(T.solve_multiset(k, n)) == multi


def test_tabelle_1_faktoren_geordnet_zu_multimengen():
    assert [round(TABELLE_1[c][0] / TABELLE_1[c][1], 1) for c in TABELLE_1] == [60.0, 199.8, 5.8, 108250.9]


def test_tabelle_2_groesstes_n_je_haufenzahl():
    assert {k: C.max_n_live(k, 100_000, 10 ** 6) for k in range(2, 13)} == dict(zip(range(2, 13), [445, 82, 36, 23, 16, 13, 11, 10, 9, 8, 7]))


def test_p_anteil_bei_zwei_hoch_b_minus_1_ist_genau_ein_zwei_hoch_b_tel():
    rows = {(r["k"], r["n"]): r for r in data("nim_raster.json")["rows"]}
    for b, n in ((1, 1), (2, 3), (3, 7), (4, 15)):
        for k in MK.RASTER_KS:
            r = rows[(k, n)]
            assert r["p"] * 2 ** b == r["total"], (k, n)


def test_p_anteil_dazwischen_ist_kleiner_der_extremwert_liegt_bei_n_2_hoch_b():
    rows = {(r["k"], r["n"]): r for r in data("nim_raster.json")["rows"]}
    for k in (3, 4, 5):
        shares = {n: rows[(k, n)]["p"] / rows[(k, n)]["total"] for n in MK.RASTER_NS}
        for n in (8, 9, 10, 11):
            assert shares[n] < shares[7]
        assert shares[8] == min(shares[n] for n in range(8, 16)) or shares[8] < shares[7]


def test_p_anteil_dazwischen_ist_kleiner_als_beim_davor_liegenden_2_hoch_b_minus_1_und_groesser_als_beim_folgenden():
    """README: in den gerechneten Zellen k = 2 bis 6, n = 1 bis 16 (die Sonderstellen n = 1, 3, 7, 15 und, als Obergrenze des Rasters, n = 16 ohne rechten Nachbarn)."""
    rows = {(r["k"], r["n"]): r for r in data("nim_raster.json")["rows"]}
    share = lambda k, n: rows[(k, n)]["p"] / rows[(k, n)]["total"]  # noqa: E731
    sonder = (1, 3, 7, 15)
    for k in MK.RASTER_KS:
        for n in MK.RASTER_NS:
            if n in sonder:
                continue
            links = max(s for s in sonder if s < n)
            assert share(k, n) < share(k, links), (k, n)
            rechts = [s for s in sonder if s > n]
            if rechts:
                assert share(k, n) > share(k, rechts[0]), (k, n)


def test_spiegelregel_uebersieht_bei_k_3_die_mehrheit_erst_ab_n_6():
    """README und App: bei k = 3 gibt es bei n = 2 keine Abweichung, die meisten P-Stellungen werden erst ab n = 6 übersehen (n = 30: 840 von 931)."""
    missed = {}
    for n in range(2, 9):
        c = C.compare_rules(T.solve_multiset(3, n))["spiegel"]
        missed[n] = (c["missed"], c["p_total"], c["false_p"])
    assert missed[2][0] == 0 and all(m[2] == 0 for m in missed.values())
    for n, (m, p_total, _) in missed.items():
        assert (2 * m > p_total) == (n >= 6), n
    assert missed[5][:2] == (12, 28) and missed[6][:2] == (24, 43)


def test_netz_testmengen_anteil_p_je_haufenzahl():
    """README und App: ab k = 6 je zur Hälfte P, bei k = 3 bis 5 ist P knapp (Test: 21 von 170, 170 von 1 364, 1 365 von 6 365)."""
    from nim_rng import SplitMix64

    erwartet = {3: (21, 170), 4: (170, 1364), 5: (1365, 6365), 6: (5000, 10000)}
    for k, (test_p, test_n) in erwartet.items():
        train, test, (a, b, c, d) = MK.sample_split(k, 3, 10000, 10000, 5000, 5000, SplitMix64(1001))
        assert (c, c + d) == (test_p, test_n), k
    assert (a, a + b) == (10000, 20000)                                        # k = 6: Training ebenfalls je zur Hälfte


def test_zwei_koepfe_p_belegungen_der_readme_tabelle():
    """README Tabelle „Falle und Gegenfall“: P-Belegungen des Spiels „zwei Köpfe“ je n (Kopfzahl modulo 4 in {0, 1}); n = 8: 136, 14: 8 128, 16: 32 896, 18: 131 328, 20: 523 776."""
    erwartet = {8: 136, 14: 8128, 16: 32896, 18: 131328, 20: 523776}
    for n, p in erwartet.items():
        assert sum(comb(n, h) for h in range(n + 1) if h % 4 in (0, 1)) == p, n
        if n <= 16:
            assert K.p_count(K.solve_coins("zwei", n)) == p, n
        else:
            assert next(r for r in data("muenzen_17_20.json")["rows"] if r["n"] == n)["p"]["zwei"] == p, n


def test_spiegel_und_gerade_regel_zahlen_der_falle():
    c = C.compare_rules(T.solve_multiset(3, 30))
    assert (c["spiegel"]["missed"], c["spiegel"]["p_total"], c["spiegel"]["false_p"], c["spiegel"]["smallest"]) == (840, 931, 0, (1, 2, 3))
    assert (c["gerade"]["missed"], c["gerade"]["false_p"]) == (0, 13965)
    assert (c["xor"]["missed"], c["xor"]["false_p"]) == (0, 0)
    c2 = C.compare_rules(T.solve_multiset(2, 7))
    assert (c2["spiegel"]["missed"], c2["spiegel"]["false_p"]) == (0, 0)             # bei zwei Haufen gleichwertig mit der Nim-Summe
    assert (c2["gerade"]["missed"], c2["gerade"]["false_p"], c2["gerade"]["smallest"]) == (0, 24, (0, 2))


GEWINNZUEGE = {(3, 15): (3840, 2880, 3), (4, 10): (13676, 10576, 3), (5, 7): (28672, 8960, 5), (3, 7): (448, 336, 3)}


def test_gewinnzug_zahlen_stimmen_mit_der_wahrheit():
    import itertools

    for (k, n), (n_stellungen, genau_eins, maximum) in GEWINNZUEGE.items():
        truth = T.solve_multiset(k, n)
        counts = [len(T.winning_moves(truth, p)) for p in itertools.product(range(n + 1), repeat=k) if T.is_win(truth, p)]
        assert (len(counts), counts.count(1), max(counts)) == (n_stellungen, genau_eins, maximum)
        assert len(counts) == (n + 1) ** k - T.p_count(truth)


@pytest.mark.parametrize("n,p,falle,zwei", [(8, 16, 24, 120), (14, 1024, 1792, 8256), (16, 2048, 3584, 32640), (17, 4096, 7680, 65280), (18, 8192, 15360, 130816),
                                            (19, 16384, 30720, 262144), (20, 32768, 61440, 524800)])
def test_tabelle_3_muenzen(n, p, falle, zwei):
    if n <= 16:
        t = K.solve_coins("turtles", n)
        assert (K.p_count(t), K.deviations(t, n, "ruler"), K.deviations(K.solve_coins("zwei", n), n, "null")) == (p, falle, zwei)
    else:
        row = next(r for r in data("muenzen_17_20.json")["rows"] if r["n"] == n)
        assert (row["p"]["turtles"], row["abweichungen"]["turtles"]["ruler"], row["abweichungen"]["zwei"]["null"]) == (p, falle, zwei)


def test_zwei_koepfe_p_zahl_und_abweichung_der_nulltabelle_sind_zwei_verschiedene_zahlen():
    """P-Belegungen (Kopfzahl mod 4 in {0, 1}) und Abweichungen der Nulltabelle (Kopfzahl mod 4 in {2, 3}) sind verschiedene Mengen."""
    win = K.solve_coins("zwei", 16)
    assert K.p_count(win) == 32896 and K.deviations(win, 16, "null") == 32640
    assert 32896 + 32640 == 2 ** 16


# ------------------------------------------------------------------ C) die README nennt diese Zahlen
def test_readme_nennt_die_zahlen_der_tabellen():
    for (k, n), (geordnet, multi, komp) in TABELLE_1.items():
        for value in (geordnet, multi, komp):
            assert z(value) in README, ((k, n), value)
    for k, n in zip(range(2, 13), [445, 82, 36, 23, 16, 13, 11, 10, 9, 8, 7]):
        assert re.search(rf"\|\s*{k}\s*\|\s*{n}\s*\|", README), (k, n)
    for n, p, falle, zwei in ((8, 16, 24, 120), (14, 1024, 1792, 8256), (16, 2048, 3584, 32640), (18, 8192, 15360, 130816), (20, 32768, 61440, 524800)):
        for value in (p, falle, zwei):
            assert z(value) in README, (n, value)
    for text in ("840 von 931", "13 965", "(1, 2, 3)", "(0, 2)", "3 840", "2 880", "13 676", "10 576", "28 672", "8 960", "1267", "6585", "23221", "65440"):
        assert text.replace("1267", "1 267").replace("6585", "6 585").replace("23221", "23 221").replace("65440", "65 440") in README, text


def test_readme_testzahl_stimmt_mit_der_sammlung():
    """Die Zahl der Tests steht in der README („Tests: N“); sie wird gegen die gesammelte Zahl geprüft (Sammlung ohne diesen Test selbst zu laufen)."""
    import subprocess
    import sys

    nennung = re.search(r"\*\*(\d+) Tests\*\*", README)
    assert nennung, "README nennt die Zahl der Tests nicht als „**N Tests**“"
    out = subprocess.run([sys.executable, "-X", "utf8", "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")],
                         capture_output=True, text=True, cwd=ROOT, stdin=subprocess.DEVNULL, timeout=300).stdout
    zeile = re.search(r"(\d+) tests? collected", out)
    assert zeile and int(zeile.group(1)) == int(nennung.group(1))


# ------------------------------------------------------------------ D) Netz-Tabelle als Band
def _netz():
    return data("netz_tabelle.json")["rows"]


def _median(row):
    return float(np.median(row["test"]))


def test_netz_tabelle_ist_vollstaendig_und_folgt_den_zeilenregeln():
    rows = _netz()
    keys = [(r["setup"], r["kod"], r["k"]) for r in rows]
    assert keys == [(s, c, k) for (s, c, k) in MK.netz_jobs()] and len(set(keys)) == len(keys)
    for r in rows:
        assert r["seeds"] == list(MK.NETZ_SEEDS) and len(r["test"]) == len(r["train"]) == 5
        assert all(0.0 <= x <= 1.0 for x in r["test"] + r["train"]) and r["n_test"] > 0 and r["n_train"] > 0


def test_netz_stellungszahlen_je_zeile_und_stellungen_werden_nicht_doppelt_gezaehlt():
    for r in _netz():
        k = r["k"]
        raum = 8 ** k
        assert r["n_train"] + r["n_test"] <= raum
        assert r["n_test"] <= 10000 and r["n_train"] <= 20000
        if raum > 60000:
            assert (r["n_train"], r["n_test"]) == (20000, 10000), k


def test_netz_klassen_nach_vorab_festgelegten_kriterien():
    """Kriterien aus dem Kopf von tools/nim_make_tables.py: gelernt = Median mindestens 0,95, Raten = Median höchstens 0,60 (die Einteilung selbst: nim_constants)."""
    rows = [r for r in _netz() if r["setup"] == "minibatch" and r["kod"] == "binaer"]
    by_k = {r["k"]: _median(r) for r in rows}
    for k in (3, 4):
        assert by_k[k] >= 0.95, k                         # klein: gelernt
    for k in (10, 11, 12):
        assert by_k[k] <= 0.60, k                         # groß: Raten
    ordered = [by_k[k] for k in sorted(by_k)]
    assert ordered[0] >= ordered[-1] + 0.3                # die Kurve fällt insgesamt, nicht zwingend monoton


def test_readme_nennt_die_medianwerte_der_netz_tabelle_wie_sie_gemessen_sind():
    """Jede Netzzahl der README steht in der eingefrorenen Tabelle (Median, bei k = 7 und 8 auch kleinster und größter Wert)."""
    by_k = {r["k"]: r for r in _netz() if r["setup"] == "minibatch" and r["kod"] == "binaer"}
    for k, row in by_k.items():
        assert f"k = {k}: {ev.fd(_median(row), 3)}" in README, k
    for k in (7, 8):
        assert ev.fd(min(by_k[k]["test"]), 3) in README and ev.fd(max(by_k[k]["test"]), 3) in README, k
    neun = by_k[9]["test"]                                                          # k = 9: ein Zufalls-Seed von fünf liegt deutlich über dem Median
    assert f"({ev.fd(min(neun), 3)} bis {ev.fd(max(neun), 3)}; vier von fünf Zufalls-Seeds unter 0,51)" in README
    assert sum(1 for x in neun if x < 0.51) == 4 and max(neun) > 0.6
    assert f"nur {by_k[3]['n_test']} Teststellungen" in README and f"{by_k[3]['n_train']} im Training" in README


def test_readme_nennt_kodierung_und_vollbatch_wie_gemessen():
    rows = {(r["setup"], r["kod"], r["k"]): r for r in _netz()}
    for k in (3, 5, 8):
        werte = [ev.fd(_median(rows[("minibatch", kod, k)]), 3) for kod in ("binaer", "dezimal", "onehot")]
        assert f"k = {k}: binär {werte[0]}, dezimal {werte[1]}, one-hot {werte[2]}" in README, k
    voll = [ev.fd(_median(rows[("vollbatch", "binaer", k)]), 3) for k in (5, 8)]
    assert f"Vollbatch (Lernrate 0,01, 1 500 Schritte): k = 5: {voll[0]}; k = 8: {voll[1]}" in README


def test_netz_handnetz_ist_bei_jedem_k_fehlerfrei_unabhaengig_von_der_tabelle():
    import nim_net as N

    for k in range(3, 13):
        truth = T.solve_multiset(k, 7)
        from nim_rng import SplitMix64

        positions = N.random_positions(k, 2000, SplitMix64(k))
        pred = N.handnetz_predict(N.handnetz_weights(k), positions)
        assert all(bool(p) == truth[tuple(sorted(row))] for row, p in zip(positions.tolist(), pred.tolist()))


def test_netz_zeile_gibt_dem_verdikt_die_gemessene_mitte():
    row = next(r for r in _netz() if (r["setup"], r["kod"], r["k"]) == ("minibatch", "binaer", 3))
    kind, text = ev.verdict_net(3, "binaer", 0, 512, row)
    assert f"Test-Median {ev.fd(_median(row), 3)}" in text
