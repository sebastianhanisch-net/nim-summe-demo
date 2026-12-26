# Nim und die Nim-Summe – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-nim-summe-demo.streamlit.app/)**

Stück der Linie **Kombinatorische Spiele** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Es ist die Wurzel der Linie: Nim im Normalspiel, die Nim-Summe als Regel und
die Frage, was man an einer Regel prüfen kann und was nicht. Die Spiele sind hier selbst das Vehikel, es gibt keine Kulisse aus Logistik oder Betrieb. Würfel-Stellungen und Trainingsstichproben sind erfundene Zufallsdaten.

## Warum dieses Problem

Nim ist ein unparteiisches Spiel mit sehr einfachen Regeln: k Haufen, ein Zug nimmt mindestens einen Stein aus genau einem Haufen, wer nicht mehr ziehen kann, verliert (Normalspiel). Die Kernfrage: **Ist eine Stellung genau dann verloren für den Ziehenden (P), wenn die Nim-Summe (XOR der Haufengrößen) 0 ist, und wie sicher kann man das aus Zellen kleiner Größe wissen?**
Drei Reiter: **Nim** (Wahrheit gegen Regel, dazu die Falle „Regel aus einer Zelle“), **Nim in Verkleidung** (Münzspiele, in denen die Summe versteckt ist, und ein Gegenfall) und **Nim lernen** (ein Netz kann die Regel darstellen; in dem gemessenen Aufbau lernt ein trainiertes Netz sie nur bis etwa k = 6).

## Modell

* **Wahrheit:** vollständige Rückwärtsinduktion über alle Stellungen, ohne XOR und ohne mex. P: jeder Zug führt nach N; N: ein Zug führt nach P; die Stellung ohne Zug ist P. Gerechnet wird über Multimengen (die Reihenfolge der Haufen spielt keine Rolle), gezählt in geordneten Stellungen (Gewichte k!/∏ Vielfachheiten).
* **Regel:** Nim-Summe gleich 0 (Bouton, Annals of Mathematics 1901/02), erst nach der Wahrheit dagegen gehalten; Gewinnzug: ein Haufen h mit h ⊕ s < h wird auf h ⊕ s verkleinert (s ist die Nim-Summe).
* **Drei Zähleinheiten, nie vermischt:** geordnete Stellungen (n+1)^k, Multimengen C(n+k, k), Komponentenzustände k(n+1). Die Live-Rechnung ist auf höchstens 100 000 Multimengen begrenzt.
* **Münzspiele:** Münzen in einer Reihe, ein Zug dreht einen Kopf auf Zahl und ändert höchstens Plätze links davon. Turning Turtles (Münze links davon mitdrehen, Wert der Münze i ist i), Ruler (beliebig viele aufeinanderfolgende Münzen, die rechte muss Kopf sein; Wert ist die größte Zweierpotenz, die i teilt) und als Gegenfall die eigene Variante „zwei Köpfe auf einmal“. Wahrheit über alle 2^n Belegungen; die Einzelwerte der Münzen werden ohne mex aus der Summe mit einem Nim-Haufen bestimmt.
* **Netz:** k Haufen zu je 3 Bit (Größe 0 bis 7). Das Handnetz (3k ReLU-Einheiten, von Hand gebaut, nicht trainiert) bildet je Bit-Spalte die Parität der Spaltensumme ab. Das trainierte Netz hat eine verdeckte Schicht mit 128 tanh-Einheiten (Adam, Minibatch 256, Lernrate 0,003, 20 000 Schritte) und wird nur auf Stellungen getestet, die nicht im Training stehen. Training und Test sind ab k = 6 je zur Hälfte P; bei k = 3 bis 5 ist P knapp (Test bei k = 3: 21 P von 170 Stellungen, bei k = 4: 170 von 1 364, bei k = 5: 1 365 von 6 365).
  Die Kennzahl „Test-Median“ ist das Mittel aus Trefferquote auf P und Trefferquote auf N (je Zufalls-Seed, dann der Median über 5 Zufalls-Seeds); die Spalte „Training“ ist die einfache Trefferquote.
  Das Training steht ausschließlich in `tools/nim_make_tables.py`; die App trainiert nie, die Tests nur in einem Mini-Lauf (k = 2, 16 Einheiten, 200 Schritte) zur Prüfung des Optimierers.

Die Formeln stehen im Expander „📐 Mathematische Formulierung“ der App.

## Methodik

* **Kern gegen Orakel:** die Wahrheit über Multimengen (`nim_truth.py`) gegen eine rekursive Wahrheit über geordnete Stellungen mit ausdrücklich erzeugten Zügen (`tests/helpers_nim.py`); die Münzwahrheit über Bitmasken gegen eine über Mengen von Köpfen.
* **Regeln gegen Wahrheit mit Richtung:** je Kandidatenregel getrennt, wie viele P-Stellungen sie übersieht und wie viele N-Stellungen sie fälschlich P nennt, und die kleinste abweichende Stellung.
* **Eingefrorene Tabellen** (`data/*.json`) für alles, was die App nicht live rechnet: P-Anteil-Raster, Zeiten, Münzen n = 17 bis 20, Netz-Tabelle. Der Erzeuger `tools/nim_make_tables.py --check` rechnet sie neu und vergleicht (die Netz-Tabelle als Band, weil Gleitkomma-Ergebnisse des Trainings plattformabhängig sind).
* **Reproduzierbarer Zufall** nur über SplitMix64 (Kopie der Vorlage, Test mit gespeichertem Hash): die Stellung zu einem Zufalls-Seed und das Training (Zufalls-Seeds 1 bis 5). Der Knopf „Stellung würfeln“ zieht den Zufalls-Seed selbst mit Python-`random`; erst die Stellung zu diesem Zufalls-Seed kommt aus SplitMix64.
* **Entscheidungskriterien vor dem Lauf** (Kopf von `tools/nim_make_tables.py`): „gelernt“ heißt Test-Median mindestens 0,95, „Raten“ Test-Median höchstens 0,60 (für diese Kennzahl, das Mittel aus Trefferquote auf P und auf N, liegt Raten bei 0,500); dazwischen steht „teilweise gelernt“.

## Befunde (gemessen, keine Behauptungen)

Alle Zählzahlen sind in den Tests (`tests/test_claims.py` und die dort genannten Tests) aus der Rückwärtsinduktion neu bestimmt; die Prozentangaben folgen aus diesen Zählern. Eingefrorene Tabellen werden gegen die Neurechnung geprüft, die Netz-Tabelle nur als Band, Zeiten sind nicht Teil der Tests.

| Frage | Befund | Test |
|---|---|---|
| Stimmt „P genau bei Nim-Summe 0“ und der Gewinnzug „h ⊕ s“? | Ja, auf **jeder** Stellung von 16 Zellen mit 2 bis 10 Haufen: (k, n) = (2, 7), (3, 7), (4, 7), (5, 7), (2, 100), (3, 40), (4, 20), (5, 12), (6, 9), (3, 15), (4, 10), (6, 7), (7, 5), (8, 4), (9, 3), (10, 3); 0 Abweichungen. Geprüft nur in diesen Zellen, kein Beweis. | `test_core.py::test_bouton_gegen_wahrheit_auf_jeder_stellung_der_zelle`, `test_oracle_nim.py` |
| Wie viele P-Stellungen haben diese Zellen (geordnet gezählt)? | (2, 100): 101; (3, 40): 1 267; (4, 20): 6 585; (5, 12): 23 221; (6, 9): 65 440; (3, 15): 256; (4, 10): 965; (6, 7): 32 768; (7, 5): 35 008; (8, 4): 49 649; (9, 3): 65 536; (10, 3): 262 144 | `test_core.py` |
| Wie groß ist der Anteil P? | Bei n = 2^b − 1 genau 1/2^b: Haufen bis 7 sind in jeder gerechneten Zelle k = 2 bis 6 genau 1/8 (P-Zahlen 8, 64, 512, 4 096, 32 768). Dazwischen kleiner als beim davor liegenden 2^b − 1 (in den gerechneten Zellen k = 2 bis 6, n = 1 bis 16, auch größer als beim folgenden, soweit es im Raster liegt): bei k = 3 ist der Anteil bei n = 8 gleich 67/729 = 0,0919 und bei n = 16 gleich 259/4 913 = 0,0527. | `test_claims.py` |
| Wie viele Gewinnzüge hat eine N-Stellung? | So viele, wie Haufen das höchste Bit der Summe besitzen. Genau einen Gewinnzug haben bei (3, 15) 2 880 von 3 840 N-Stellungen (75,0 %), bei (4, 10) 10 576 von 13 676 (77,3 %), bei (5, 7) 8 960 von 28 672 (31,3 %); Maximum 3, 3 und 5. | `test_core.py`, `test_claims.py` |
| Wie weit gilt eine Regel aus einer Zelle? | Die **Spiegelregel** (die positiven Haufen zerfallen in gleiche Paare) stimmt bei zwei Haufen und übersieht bei k = 3, n = 30 840 von 931 P-Stellungen (90,2 %), nie eine falsche P-Aussage; kleinste Abweichung (1, 2, 3). Die Zahl hängt von n ab: bei k = 3 gibt es bei n = 2 keine Abweichung, und die Mehrheit der P-Stellungen wird erst ab n = 6 übersehen. Die **gerade Steinzahl** ist notwendig, aber nicht hinreichend: bei k = 3, n = 30 meldet sie 13 965 N-Stellungen fälschlich als P; schon bei k = 2 weicht sie ab, kleinste Abweichung (0, 2) (n = 7: 24 von 56 N-Stellungen als P gemeldet). | `test_core.py`, `test_claims.py` |
| Zustandszahlen in den drei Einheiten | k = 5, n = 12: 371 293 geordnet, 6 188 Multimengen, 65 Komponentenzustände; k = 6, n = 9: 1 000 000 / 5 005 / 60; k = 3, n = 78: 493 039 / 85 320 / 237; k = 10, n = 9: 10 000 000 000 / 92 378 / 100. Die Faktoren geordnet zu Multimengen (60,0; 199,8; 5,8; 108 250,9) sind Symmetrie, kein Vergleich zweier Verfahren. | `test_claims.py`, `test_core.py` |
| Größtes n je Haufenzahl bei höchstens 100 000 Multimengen | k = 2 bis 12: 445, 82, 36, 23, 16, 13, 11, 10, 9, 8, 7 (die App begrenzt n zusätzlich auf 100) | `test_core.py`, `test_claims.py` |
| Münzen: Turtles und Ruler | Mit den richtigen Werten **0 Abweichungen auf allen 2^n Belegungen bis n = 20**; P-Zahl 2^(n − Bitlänge von n). Einzelwerte (ohne mex aus der Summe mit einem Nim-Haufen, Münzen 1 bis 10): Turtles 1 bis 10, Ruler 1, 2, 1, 4, 1, 2, 1, 8, 1, 2. | `test_coins.py`, `test_claims.py` |
| Münzen: die Falle und der Gegenfall (Abweichungen) | Abweichungen unter allen 2^n Belegungen, je Spiel mit seinen P-Belegungen: n = 8: 24 (Ruler-Werte auf Turtles, 16 P-Belegungen) und 120 (zwei Köpfe, alle Werte 0, dort 136 P-Belegungen); n = 14: 1 792 (1 024 P) und 8 256 (8 128 P); n = 16: 3 584 (2 048 P) und 32 640 (32 896 P); n = 18: 15 360 (8 192 P) und 130 816 (131 328 P); n = 20: 61 440 (32 768 P) und 524 800 (523 776 P). Zwei Köpfe auf einmal: P genau bei Kopfzahl modulo 4 in {0, 1} (n bis 20), P-Zahl 32 896 bei n = 16. Das ist keine Summe von Einzelmünzen. | `test_coins.py`, `test_claims.py` |
| Nim lernen: Handnetz | Mit 3k ReLU-Einheiten **0 Fehler** auf allen 8^k Stellungen für k = 2 bis 5 und auf Zufallsstellungen für k = 6 bis 12; die Regel ist darstellbar. | `test_net.py`, `test_claims.py` |
| Nim lernen: trainiertes Netz (Test auf ungesehenen Stellungen, Test-Median über 5 Zufalls-Seeds; Kennzahl je Zufalls-Seed: Mittel aus Trefferquote auf P und auf N) | k = 3: 0,976 (nur 170 Teststellungen); k = 4: 1,000; k = 5: 1,000; k = 6: 1,000; k = 7: 0,873 (kleinster 0,722, größter 0,969); k = 8: 0,654 (0,510 bis 0,716); k = 9: 0,501 (0,493 bis 0,639; vier von fünf Zufalls-Seeds unter 0,51); k = 10: 0,506; k = 11: 0,496; k = 12: 0,502. Der Übergang liegt in diesem Aufbau bei k = 7 bis 9 und ist verschmiert; welcher Regler ihn verursacht, ist nicht getrennt. | `test_claims.py` (Band), `tools/nim_make_tables.py --check --netz` |
| Nim lernen: Kodierung und Vollbatch (Test-Median, 5 Zufalls-Seeds) | k = 3: binär 0,976, dezimal 0,698, one-hot 0,619; k = 5: binär 1,000, dezimal 0,523, one-hot 0,998; k = 8: binär 0,654, dezimal 0,499, one-hot 0,500 (nur bei k = 3, 5 und 8 gemessen). Vollbatch (Lernrate 0,01, 1 500 Schritte): k = 5: 1,000; k = 8: 0,500. Bei k = 8 erreicht keine der drei Kodierungen den Median 0,95, bei k = 5 erreichen ihn nur binär und one-hot; bei k = 3 liegt die Zahl der Teststellungen bei nur 170. | `test_claims.py` |

Größtes n je Haufenzahl k bei höchstens 100 000 Multimengen (ohne die Reglergrenze n ≤ 100):

| k | größtes n |
|---|---|
| 2 | 445 |
| 3 | 82 |
| 4 | 36 |
| 5 | 23 |
| 6 | 16 |
| 7 | 13 |
| 8 | 11 |
| 9 | 10 |
| 10 | 9 |
| 11 | 8 |
| 12 | 7 |

## Befunde und Korrekturen

Vergleich mit dem Plan (alle Plan-Zahlen waren Vormessungen, im Bau neu gemessen):

* Bestätigt: Bouton auf allen 16 Zellen, P-Anteil 1/8 bei n = 7, Spiegelregel 840 von 931, Tabelle 1 und 2, alle Münzzahlen der Tabelle 3, Gewinnzugzahlen.
* **Kleinste Abweichung der Regel „gerade Steinzahl“:** der Plan nannte (1, 3); die kleinste Stellung in aufsteigender Ordnung ist (0, 2) (Summe 2 gerade, der Haufen 2 wird genommen: N). Beide sind Abweichungen; die Zahl 24 von 56 N-Stellungen bei k = 2, n = 7 gilt unverändert.
* **Netz, k = 7:** der Plan erwartete 0,958 (3 Zufalls-Seeds, Spanne 0,845 bis 0,973); mit 5 Zufalls-Seeds ist der Median 0,873 (0,722 bis 0,969). k = 7 liegt damit unter der vorab festgelegten Schwelle 0,95 und heißt „teilweise gelernt“, nicht „gelernt“. Die Kernaussage (bei k = 3 bis 6 gelernt, ab k = 9 Raten, dazwischen verschmiert; nur für diesen Aufbau) bleibt, der Übergang beginnt aber schon bei k = 7.
* **Teststellungen bei k = 3:** der Raum hat nur 512 Stellungen, davon 340 im Training und 170 im Test; die Tabelle nennt die Zahl der Trainings- und Teststellungen je Zeile (der Plan sprach von 10 000 Teststellungen, das gilt erst ab k = 6).
* **Kodierung bei k = 3:** dezimal (0,698) und one-hot (0,619) lernen die Regel nicht (nur 170 Teststellungen); der Plan hatte die Kodierungen nur bei k = 5 und 8 genannt.
* **Zufalls-Seeds:** 5 statt 3 je Zelle.

## Ehrliche Grenzen

* Bouton ist hier an 16 Zellen und den Zellen der App geprüft, nicht bewiesen; die App gibt nur eine Begründung in Kurzform. Der Satz stammt von Bouton (1901/02): Er führt den Beweis für drei Haufen aus und gibt die Regel für beliebig viele an.
* Nur das Normalspiel; Misère ist nicht gemessen.
* Zeiten: eine Größenordnung dieses Rechners, in einem Test nie geprüft; die Laufzeit auf der Streamlit Cloud ist nicht gemessen.
* Das trainierte Netz ist **ein** Aufbau (128 tanh-Einheiten, Adam, Lernrate 0,003, 3 Bit je Haufen). Dezimal und one-hot sind nur bei k = 3, 5 und 8, der Vollbatch-Aufbau nur bei k = 5 und 8 gemessen. Welcher Regler (Daten, Größe, Schritte, Kodierung) den Übergang bei k = 7 bis 9 verursacht, ist nicht getrennt; „Netze können Nim nicht lernen“ gilt nicht (bei k = 3 bis 6 lernen sie es, in diesem Aufbau); ebenso wenig gilt „ein Netz lernt Nim nur bis zu einer festen Haufenzahl“ allgemein, denn die Schwelle gehört zu diesem einen Aufbau. Bei k = 1 und 2 wurde nicht trainiert.
* Die Netz-Tabelle ist die Messung eines Laufs; die Gleitkomma-Ergebnisse des Trainings hängen von der Plattform ab. Geprüft wird sie nur als Band.
* Die Münzspiele sind bis n = 20 gerechnet; für größere n macht die Demo keine Aussage.
* Literatur: C. L. Bouton, „Nim, a game with a complete mathematical theory“, Annals of Mathematics (2) 3 (1901/02), S. 35 bis 39; M. Ishikawa, T. Ohmoto, H. Tagawa, Y. Takayama, „Coin turning games on partially ordered sets“, arXiv 2602.13558 (2026; Turning Turtles und Ruler, die Zerlegung in Einzelmünzen nach H. Lenstra und der Wert der Münze beim Ruler). Den Wert i der Münze bei Turning Turtles nennt keine der beiden Arbeiten; die Demo rechnet ihn selbst.

## Verifikation

**305 Tests** in `tests/` (pytest, Wahrheit und Orakel ohne XOR und mex, Behauptungen, AppTest):

- **Kern:** Wahrheit gegen Handrechnung und gegen ein Orakel über geordnete Stellungen; Bouton auf jeder Stellung von 16 Zellen; Münzwahrheit gegen ein Orakel über Mengen von Köpfen; Einzelwerte aus der Summe mit einem Nim-Haufen gegen eine mex-Rekursion als zweiten Weg; Randfälle (k = 1, n = 0, n = 1, 2^b − 1 gegen 2^b, leere Belegung).
- **Netz:** Handnetz gegen Wahrheit und gegen den skalaren Rechenweg, Rückwärtsschritt gegen finite Differenzen, Trennung von Trainings- und Teststellungen (mit den Anteilen P je Haufenzahl), vektorisierter Zufallsblock bitgleich zur Einzelziehung, Mutationsprobe mit einem verstellten Gewicht.
- **Behauptungen:** jede Zählzahl dieser README in `tests/test_claims.py` oder den dort genannten Tests; eingefrorene Tabellen gegen Neurechnung; die Netz-Tabelle als Band; Zeiten gar nicht.
- **Presets:** vollständig, Werte innerhalb der Reglergrenzen, Standard-Preset gleich Standardeinstellung, jedes Preset zeigt die Verdikt-Zeile, die sein Name sagt.
- **Oberfläche:** AppTest (jeder Button, jeder Regler an seinen Grenzen, jeder Reiter, Worst-Case-Zellen der Live-Grenze) und Footer-Test.
- **Layout:** Schnellstart oben in der Seitenleiste, fester Kopf, aktives Preset hervorgehoben; jede Änderung eines Reglers hebt die Markierung auf (`tests/test_layout.py`).
- **Zufall:** SplitMix64 als Kopie der Vorlage mit gespeichertem Hash.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik, kein Port) |
| `app.py` | Streamlit-App mit den drei Reitern |
| `modul_frisch.py` | Neuladen der Hilfsmodule nach einem Update |
| `nim_truth.py` | Wahrheit: Rückwärtsinduktion über Multimengen, Gewichte, Gewinnzüge |
| `nim_core.py` | Nim-Summe, Kandidatenregeln, Vergleich mit der Wahrheit, Zähleinheiten, Live-Grenze |
| `nim_coins.py` | Münzspiele: Wahrheit über Bitmasken, Wertetabellen, Einzelwerte aus der Summe mit einem Nim-Haufen |
| `nim_net.py` | Kodierung, Handnetz, Zufallsblöcke aus SplitMix64 |
| `nim_rng.py` | SplitMix64 (unveränderte Kopie der Vorlage) |
| `nim_constants.py` | Regler-Grenzen, feste Annahmen, Presets |
| `nim_evaluation.py` | Verdikte und Formatierung |
| `nim_layout.py` | Fester Kopf (Stylesheet) |
| `nim_presets.py` | Permalink, Presets (Schnellstart in der Seitenleiste), Zufalls-Seed-Knopf |
| `nim_scenario.py` | Stellung lesen, formatieren, würfeln |
| `nim_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `data/` | eingefrorene Tabellen (Raster, Zeiten, Münzen n = 17 bis 20, Netz) |
| `tools/nim_make_tables.py` | Erzeuger und Prüfer der Tabellen; einziger Ort des Netz-Trainings |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt): Streamlit, NumPy, Plotly |
| `tests/` | Kern, Orakel, Münzen, Netz, Behauptungen, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **PDF-Export:** nicht gebaut; die Kernfrage und die Befunde stehen in der App selbst.
* **Misère-Nim, Nim mit anderen Zugregeln, unendliche Haufen:** gehören nicht zu diesem Stück.
* **Ursachentrennung beim Netz** (Daten, Größe, Schritte, Kodierung, Lernrate einzeln und gemeinsam): nicht gemessen, daher keine Aussage über die Ursache des Übergangs.
* **Münzspiele über n = 20:** nicht gerechnet.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die App ist für Python 3.14 gedacht; die CI rechnet auf Linux mit Python 3.12.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die eingefrorenen Tabellen werden mit `python tools/nim_make_tables.py --check` neu gerechnet und verglichen (`--netz` trainiert ein Teilraster der Netz-Tabelle neu und vergleicht als Band).

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
