"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text); die Tests setzen die Zahlen direkt, damit Schwellen und Zähler im Text einzeln geprüft werden."""

import nim_evaluation as ev

S = " "  # geschütztes Leerzeichen als Tausendertrenner und vor dem Prozentzeichen


def test_formatierung():
    assert ev.fi(371293) == f"371{S}293" and ev.fi(64) == "64" and ev.fi(1048576) == f"1{S}048{S}576"
    assert ev.fd(0.6666, 3) == "0,667" and ev.fd(60.0, 1) == "60,0"
    assert ev.fp(12.5) == f"12,5{S}%" and ev.fp(0.0) == f"0,0{S}%"


def test_verdict_truth_n_stellung_mit_einem_gewinnzug():
    kind, text = ev.verdict_truth(3, 7, 64, 512, 512, (3, 4, 5), True, 1)
    assert kind == "success"
    assert text == f"k = 3, n = 7: 64 von 512 Stellungen sind P (12,5{S}%); die Nim-Summe stimmt in 512 von 512 überein; (3, 4, 5) ist N und hat genau 1 Gewinnzug."


def test_verdict_truth_p_stellung_und_mehrere_gewinnzuege():
    kind, text = ev.verdict_truth(3, 7, 64, 512, 512, (1, 2, 3), False, 0)
    assert kind == "success" and text.endswith("(1, 2, 3) ist P: Der Ziehende verliert, es gibt keinen Gewinnzug.")
    assert ev.verdict_truth(3, 15, 256, 4096, 4096, (7, 11, 13), True, 3)[1].endswith("(7, 11, 13) ist N und hat genau 3 Gewinnzüge.")


def test_verdict_truth_meldet_einen_fehler_wenn_die_regel_abweicht():
    kind, text = ev.verdict_truth(3, 7, 64, 512, 511, (1, 2, 3), False, 0)
    assert kind == "error" and "stimmt in 511 von 512 überein" in text


def test_verdict_rule_ohne_abweichung():
    kind, text = ev.verdict_rule("xor", 3, 7, {"total": 512, "p_total": 64, "missed": 0, "false_p": 0, "smallest": None})
    assert kind == "success" and text == "Nim-Summe gleich 0, k = 3, n = 7: 0 Abweichungen auf allen 512 Stellungen (64 davon P)."


def test_verdict_rule_spiegelregel_uebersieht_nur():
    kind, text = ev.verdict_rule("spiegel", 3, 30, {"total": 29791, "p_total": 931, "missed": 840, "false_p": 0, "smallest": (1, 2, 3)})
    assert kind == "warning"
    assert "840 von 931 P-Stellungen werden als N eingestuft; keine falsche P-Aussage; kleinste abweichende Stellung: (1, 2, 3)." in text
    assert text.startswith("Spiegelregel (die positiven Haufen zerfallen in gleiche Paare), k = 3, n = 30: ")


def test_verdict_rule_gerade_steinzahl_meldet_nur_falsche_p():
    kind, text = ev.verdict_rule("gerade", 2, 7, {"total": 64, "p_total": 8, "missed": 0, "false_p": 24, "smallest": (0, 2)})
    assert kind == "warning"
    assert "keine übersehene P-Stellung; 24 von 56 N-Stellungen werden als P gemeldet; kleinste abweichende Stellung: (0, 2)." in text


def test_verdict_counts_nennt_alle_drei_einheiten_und_den_faktor():
    kind, text = ev.verdict_counts(5, 12, {"geordnet": 371293, "multimengen": 6188, "komponenten": 65})
    assert kind == "info"
    assert text.startswith(f"k = 5, n = 12: 371{S}293 geordnete Stellungen, 6{S}188 Multimengen (Faktor 60,0), 65 Komponentenzustände.")
    assert "nicht gemessen" in text


ROWS_N7 = [{"k": k, "n": 7, "p": 8 ** (k - 1), "total": 8 ** k} for k in range(2, 7)]
ROWS_N8 = [{"k": 2, "n": 8, "p": 9, "total": 81}, {"k": 3, "n": 8, "p": 67, "total": 729}]


def test_verdict_raster_gleicher_anteil_in_allen_zellen():
    kind, text = ev.verdict_raster(5, 7, 4096, 32768, ROWS_N7)
    assert kind == "success" and text == f"k = 5, n = 7: 4{S}096 von 32{S}768 Stellungen sind P (0,1250). Über alle eingefrorenen Zellen k = 2 bis 6 bei n = 7: genau 1/8."


def test_verdict_raster_verschiedene_anteile_und_fehlende_zelle():
    kind, text = ev.verdict_raster(3, 8, 67, 729, ROWS_N8)
    assert kind == "info" and "(0,0919)" in text and "von 0,0919 bis 0,1111" in text
    assert "keine Zelle eingefroren" in ev.verdict_raster(3, 30, 931, 29791, ROWS_N8)[1]


def test_verdict_coins_ohne_abweichung_und_mit_falle():
    kind, text = ev.verdict_coins("turtles", "turtles", 16, 0, 2048, None)
    assert kind == "success" and text == f"Turning Turtles, n = 16, Wertetabelle „Wert i (Turtles-Werte)“: 0 von 65{S}536 Belegungen weichen ab, 2{S}048 Belegungen sind P."
    kind, text = ev.verdict_coins("turtles", "ruler", 16, 3584, 2048, None)
    assert kind == "warning" and f"3{S}584 von 65{S}536 Belegungen weichen ab" in text and text.endswith("Das ist nicht die Wertetabelle dieses Spiels.")


def test_verdict_coins_zwei_koepfe_nennt_das_gesetz_nur_wenn_es_gemessen_ist():
    kind, text = ev.verdict_coins("zwei", "null", 16, 32640, 32896, True)
    assert kind == "warning" and "Kopfzahl modulo 4 in {0, 1}: gilt für alle Belegungen." in text and "Das ist nicht" not in text      # „null“ ist die Tabelle dieses Spiels
    assert "gilt nicht für alle Belegungen" in ev.verdict_coins("zwei", "null", 4, 5, 3, False)[1]
    assert "modulo 4" not in ev.verdict_coins("zwei", "null", 4, 5, 3, None)[1]


def _row(test, k=8, kod="binaer"):
    return {"setup": "minibatch", "kod": kod, "k": k, "test": test, "train": [1.0] * len(test), "n_train": 20000, "n_test": 10000}


def test_verdict_net_schwellen():
    assert ev.verdict_net(5, "binaer", 0, 32768, _row([1.0, 0.95, 1.0], 5))[0] == "success"       # Median 1,0
    assert ev.verdict_net(5, "binaer", 0, 32768, _row([0.95, 0.95, 0.95], 5))[0] == "success"      # genau 0,95: gelernt
    assert ev.verdict_net(7, "binaer", 0, 20000, _row([0.949, 0.949, 0.949], 7))[0] == "info"
    assert ev.verdict_net(8, "binaer", 0, 20000, _row([0.60, 0.60, 0.60]))[0] == "warning"          # genau 0,60: Raten
    assert ev.verdict_net(8, "binaer", 0, 20000, _row([0.601, 0.601, 0.601]))[0] == "info"
    assert ev.verdict_net(8, "binaer", 3, 20000, _row([0.5, 0.5, 0.5]))[0] == "error"                # Handnetz mit Fehlern
    assert ev.verdict_net(5, "binaer", 1, 32768, _row([1.0, 1.0, 1.0], 5))[0] == "error"


def test_verdict_net_text():
    kind, text = ev.verdict_net(8, "binaer", 0, 20000, _row([0.667, 0.5, 0.7, 0.55, 0.62]))
    assert kind == "info"
    assert text == (f"Handnetz k = 8 (24 Einheiten): 0 Fehler auf 20{S}000 Stellungen. Trainiertes Netz (binär, 5 Zufalls-Seeds): "
                    "Test-Median 0,620 [0,500; 0,700] auf ungesehenen Stellungen: teilweise gelernt.")
    kind, text = ev.verdict_net(9, "onehot", 0, 20000, None)
    assert kind == "info" and text.endswith("Trainiertes Netz (one-hot): für k = 9 nicht gemessen.")
    assert ev.verdict_net(9, "binaer", 0, 20000, _row([0.499, 0.5, 0.498], 9))[1].endswith("im Bereich des Ratens (Raten liegt bei 0,500).")
    assert ev.verdict_net(5, "binaer", 0, 32768, _row([1.0, 1.0, 1.0], 5))[1].endswith("gelernt (Median mindestens 0,95).")


def test_net_row_und_raster_cell_suchen_die_richtige_zeile():
    rows = [_row([1.0], 3), {**_row([0.5], 3), "kod": "onehot"}, {**_row([0.4], 3), "setup": "vollbatch"}]
    assert ev.net_row(rows, "binaer", 3)["test"] == [1.0] and ev.net_row(rows, "onehot", 3)["test"] == [0.5]
    assert ev.net_row(rows, "binaer", 3, "vollbatch")["test"] == [0.4] and ev.net_row(rows, "binaer", 4) is None
    assert ev.raster_cell(ROWS_N8, 3, 8) == (67, 729) and ev.raster_cell(ROWS_N8, 4, 8) is None
