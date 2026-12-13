"""AppTest über die Ansichten: jedes Preset zeigt die Verdikt-Zeile, die sein Name sagt; jeder Reiter, die Reglerränder und die Worst-Case-Zellen laufen ohne Fehler.

Zeiten werden nicht geprüft (nur das Timeout als Netz gegen Hänger)."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import nim_constants as C
import nim_presets as P
from nim_scenario import draw_stellung

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
NB = " "


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texts(at) -> str:
    """Alle Verdikt- und Hinweiszeilen (success, info, warning, error) einer Seite, geschützte Leerzeichen als gewöhnliche."""
    parts = []
    for gruppe in (at.success, at.info, at.warning, at.error):
        parts.extend(el.value for el in gruppe)
    return "\n".join(parts).replace(NB, " ")


def _alle_texte(at) -> str:
    return (_texts(at) + "\n" + "\n".join(m.value for m in at.markdown) + "\n" + "\n".join(c.value for c in at.caption)).replace(NB, " ")


ERWARTETE_DIAGRAMME = {"nim": ["p_slices", "rule_bars", "count_bars", "raster_map"], "verkleidung": ["coin_bars"], "lernen": ["net_curve"]}

PRESET_VERDIKTE = {
    "Drei Haufen (3, 4, 5)": ["k = 3, n = 7: 64 von 512 Stellungen sind P (12,5 %)", "(3, 4, 5) ist N und hat genau 1 Gewinnzug",
                              "Nim-Summe gleich 0, k = 3, n = 7: 0 Abweichungen auf allen 512 Stellungen (64 davon P)"],
    "Zwei Haufen": ["k = 2, n = 7: 8 von 64 Stellungen sind P (12,5 %)", "(3, 5) ist N und hat genau 1 Gewinnzug"],
    "(1, 2, 3) ist P": ["(1, 2, 3) ist P: Der Ziehende verliert, es gibt keinen Gewinnzug"],
    "Sieben Steine (1/8)": ["k = 5, n = 7: 4 096 von 32 768 Stellungen sind P (12,5 %)", "Über alle eingefrorenen Zellen k = 2 bis 6 bei n = 7: genau 1/8"],
    "Falle: Spiegelregel bei drei Haufen": ["840 von 931 P-Stellungen werden als N eingestuft; keine falsche P-Aussage; kleinste abweichende Stellung: (1, 2, 3)"],
    "Turtles n = 8": ["Turning Turtles, n = 8, Wertetabelle „Wert i (Turtles-Werte)“: 0 von 256 Belegungen weichen ab, 16 Belegungen sind P"],
    "Falle: Ruler-Werte auf Turtles": ["24 von 256 Belegungen weichen ab", "Das ist nicht die Wertetabelle dieses Spiels"],
    "Gegenfall: zwei Köpfe": ["Zwei Köpfe auf einmal, n = 8", "120 von 256 Belegungen weichen ab", "Kopfzahl modulo 4 in {0, 1}: gilt für alle Belegungen"],
    "Netz k = 5": ["Handnetz k = 5 (15 Einheiten): 0 Fehler auf 32 768 Stellungen", "gelernt (Median mindestens 0,95)"],
    "Netz k = 9": ["Handnetz k = 9 (27 Einheiten): 0 Fehler auf 20 000 Stellungen", "im Bereich des Ratens (Raten liegt bei 0,500)"],
}


def test_jedes_preset_hat_eine_erwartete_verdiktzeile():
    assert set(PRESET_VERDIKTE) == set(C.PRESETS)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_die_verdikt_zeile_seines_namens(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    text = _texts(at)
    for erwartet in PRESET_VERDIKTE[name]:
        assert erwartet in text, (name, erwartet, text)


def test_standardansicht_zeigt_ergebnis_kernfrage_und_alle_drei_experimente():
    at = _app()
    ueberschriften = " ".join(m.value for m in at.markdown)
    for erwartet in ("Ergebnis: Rückwärts rechnen", "Kernfrage: Ist eine Stellung genau dann P", "Wo die Annahmen enden"):
        assert erwartet in ueberschriften or erwartet in " ".join(s.value for s in at.subheader), erwartet
    assert [s.value for s in at.subheader] == ["🔬 Eine Regel aus einer Zelle (die Falle)", "🔬 Was kostet die Wahrheit?", "🔬 Wie selten ist P?", "🚧 Wo die Annahmen enden"]
    assert len(at.get("plotly_chart")) == 4
    assert "📐 Mathematische Formulierung" in [e.label for e in at.expander] and "So funktioniert Nim und die Nim-Summe" in [e.label for e in at.expander]


@pytest.mark.parametrize("reiter", C.REITER)
def test_jeder_reiter_laeuft_und_zeigt_diagramme(reiter):
    at = _app()
    at.radio(key="reiter").set_value(reiter).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert [el.key for el in at.get("plotly_chart")] == ERWARTETE_DIAGRAMME[reiter]
    assert "Wo die Annahmen enden" in " ".join(s.value for s in at.subheader)


def test_zwei_haufen_zeigt_die_karte_drei_haufen_die_schnitte_und_mehr_die_liste():
    at = _app()
    keys = lambda a: [el.key for el in a.get("plotly_chart")]  # noqa: E731
    assert any("p_slices" in k for k in keys(at))
    at.slider(key="k_slider").set_value(2).run()
    assert not at.exception and any("p_map" in k for k in keys(at))
    at.slider(key="k_slider").set_value(4).run()
    assert not at.exception and not any(("p_map" in k or "p_slices" in k) for k in keys(at)) and len(at.dataframe) >= 2


def test_ungueltige_stellung_wird_durch_die_gewuerfelte_ersetzt_und_gemeldet():
    at = _app()
    at.text_input(key="stellung").set_value("1, 2").run()
    assert not at.exception
    erwartet = ", ".join(str(h) for h in draw_stellung(3, 7, C.DEFAULT_SEED))
    assert "Die Eingabe passt nicht zu k = 3 und n = 7" in _texts(at) and f"({erwartet})" in _texts(at)


def test_wuerfelknopf_setzt_stellung_und_zufalls_seed_zusammen():
    at = _app()
    at.sidebar.button[len(C.PRESETS)].click().run()                     # der erste Knopf nach den Presets: „Stellung würfeln“
    assert not at.exception
    seed = at.number_input(key="seed_input").value
    assert at.text_input(key="stellung").value == ", ".join(str(h) for h in draw_stellung(3, 7, seed))
    assert "gewürfelte" not in _texts(at)                                # die Eingabe passt, es wird nichts ersetzt


def test_zeitmessung_zeigt_drei_laeufe_als_groessenordnung():
    at = _app()
    zeit_knopf = next(b for b in at.button if b.key == "zeit_knopf")
    zeit_knopf.click().run()
    assert not at.exception
    assert any("Sekunden (nur eine Größenordnung, kein Befund)" in c.value for c in at.caption)


def test_alle_regler_am_minimum_und_am_maximum():
    for kante in ("min", "max"):
        at = _app()
        for slider in at.slider:
            slider.set_value(slider.min if kante == "min" else slider.max)
        at.run()
        assert not at.exception, (kante, [str(e) for e in at.exception])
        for reiter in C.REITER:
            at.radio(key="reiter").set_value(reiter).run()
            assert not at.exception, (kante, reiter, [str(e) for e in at.exception])


@pytest.mark.parametrize("k,n", [(10, 9), (3, 82), (2, 100), (1, 100), (7, 13)])
def test_worst_case_der_live_rechnung_an_der_live_grenze(k, n):
    """An der Reglergrenze (höchstens 100 000 Multimengen): kein Hänger, kein Fehler; geprüft wird nicht die Zeit."""
    at = _app()
    at.slider(key="k_slider").set_value(k).run()
    assert at.slider(key="n_slider").max == min(n, P.n_limit(k))
    at.slider(key="n_slider").set_value(n).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert f"k = {k}, n = {n}:" in _texts(at)


def test_worst_case_muenzen_und_netz_am_reglermaximum():
    at = _app()
    at.radio(key="reiter").set_value("verkleidung").run()
    for spiel in ("turtles", "ruler", "zwei"):
        at.selectbox(key="spiel").set_value(spiel)
        at.slider(key="muenz_n").set_value(C.MUENZ_N_MAX).run(timeout=TIMEOUT)
        assert not at.exception, (spiel, [str(e) for e in at.exception])
        assert "von 65 536 Belegungen weichen ab" in _texts(at)
    at.radio(key="reiter").set_value("lernen").run()
    at.slider(key="netz_k").set_value(C.NETZ_K_MAX).run(timeout=TIMEOUT)
    assert not at.exception and "Handnetz k = 12 (36 Einheiten): 0 Fehler auf 20 000 Stellungen" in _texts(at)


def test_muenz_beispielbelegung_und_fehleingabe():
    at = _app()
    at.radio(key="reiter").set_value("verkleidung").run()
    assert "Beispielbelegung" in _alle_texte(at) and "Die Beispielbelegung passt nicht" not in _alle_texte(at)
    at.text_input(key="koepfe").set_value("1, 99").run()
    assert not at.exception and "Die Beispielbelegung passt nicht" in _texts(at)
    at.text_input(key="koepfe").set_value("").run()
    assert not at.exception and "Beispielbelegung" in _alle_texte(at) and "keinem Platz" in _alle_texte(at)


def test_dezimal_und_one_hot_sind_nur_bei_k_3_5_8_gemessen():
    at = _app()
    at.radio(key="reiter").set_value("lernen").run()
    at.selectbox(key="kod").set_value("onehot").run()
    assert not at.exception
    at.slider(key="netz_k").set_value(9).run()
    assert not at.exception and "Trainiertes Netz (one-hot): für k = 9 nicht gemessen." in _texts(at)
    at.slider(key="netz_k").set_value(8).run()
    assert not at.exception and "Trainiertes Netz (one-hot, 5 Zufalls-Seeds)" in _texts(at)
