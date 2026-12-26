"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Rechenbudget (DEMO-PLAYBOOK §1c): Die Wahrheit läuft live über Multimengen, höchstens LIVE_LIMIT Zustände (Komplexität am Maximum: O(C(n+k, k) · k · n)
Optionen; k = 10, n = 9: 92 378 Zustände, rund eine halbe Sekunde auf dem Entwicklerrechner). Münzen live bis MUENZ_N_MAX = 16 (2^16 = 65 536 Belegungen,
O(2^n · n^2) Optionen im ungünstigen Fall); größere n und alles Trainieren stehen eingefroren unter data/."""

REITER = ("nim", "verkleidung", "lernen")
REITER_LABELS = {"nim": "Nim", "verkleidung": "Nim in Verkleidung (Münzspiele)", "lernen": "Nim lernen (Netze)"}

K_MIN, K_MAX, DEFAULT_K = 1, 10, 3
N_MIN, N_CAP, DEFAULT_N = 1, 100, 7          # N_CAP: Obergrenze des Reglers n; die Live-Grenze (LIVE_LIMIT) schränkt je k weiter ein
LIVE_LIMIT = 100_000                           # höchstens so viele Multimengen-Zustände rechnet die App live
SEED_MAX, DEFAULT_SEED = 999_999, 35
DEFAULT_STELLUNG = "3, 4, 5"
DEFAULT_REGEL = "xor"

MUENZ_N_MIN, MUENZ_N_MAX, DEFAULT_MUENZ_N = 2, 16, 8
MUENZ_FROZEN_N = (17, 18, 19, 20)
DEFAULT_SPIEL, DEFAULT_TABELLE, DEFAULT_KOEPFE = "turtles", "turtles", "1, 3"
VALUE_COINS_MAX = 10                           # Einzelwerte aus der Summe mit einem Nim-Haufen für die Münzen 1 bis 10 (Nim-Haufen bis 16)
HEAP_LIMIT_PRODUCT = 16

NETZ_K_MIN, NETZ_K_MAX, DEFAULT_NETZ_K = 2, 12, 5
NETZ_BITS = 3
HANDNETZ_FULL_MAX_K = 5                        # bis k = 5 prüft die App alle 8^k Stellungen, darüber eine Zufallsstichprobe
HANDNETZ_SAMPLE = 20_000
HANDNETZ_SAMPLE_SEED = 1
DEFAULT_KOD = "binaer"
LEARNED_AT = 0.95                              # „gelernt“: Test-Median mindestens so hoch
GUESSING_AT = 0.60                             # „Raten“: Test-Median höchstens so hoch (Raten liegt bei 0,500)

DATA_FILES = {
    "raster": "data/nim_raster.json",
    "zeiten": "data/nim_zeiten.json",
    "muenzen": "data/muenzen_17_20.json",
    "netz": "data/netz_tabelle.json",
}

COLOR_P = "#2F6B65"
COLOR_N = "rgba(150,150,150,0.35)"
COLOR_LINE = "#4c78a8"
COLOR_ACCENT = "#e8a33d"
COLOR_BAD = "#b5453a"

DEFAULT_SETTINGS = {
    "reiter": "nim",
    "k": DEFAULT_K,
    "n": DEFAULT_N,
    "stellung": DEFAULT_STELLUNG,
    "seed": DEFAULT_SEED,
    "regel": DEFAULT_REGEL,
    "spiel": DEFAULT_SPIEL,
    "tabelle": DEFAULT_TABELLE,
    "muenz_n": DEFAULT_MUENZ_N,
    "koepfe": DEFAULT_KOEPFE,
    "netz_k": DEFAULT_NETZ_K,
    "kod": DEFAULT_KOD,
}

PRESETS = {
    "Drei Haufen (3, 4, 5)": {},
    "Zwei Haufen": {"k": 2, "stellung": "3, 5"},
    "(1, 2, 3) ist P": {"stellung": "1, 2, 3"},
    "Sieben Steine (1/8)": {"k": 5, "n": 7, "stellung": "1, 2, 3, 4, 5"},
    "Falle: Spiegelregel bei drei Haufen": {"n": 30, "stellung": "1, 2, 3", "regel": "spiegel"},
    "Turtles n = 8": {"reiter": "verkleidung"},
    "Falle: Ruler-Werte auf Turtles": {"reiter": "verkleidung", "tabelle": "ruler"},
    "Gegenfall: zwei Köpfe": {"reiter": "verkleidung", "spiel": "zwei", "tabelle": "null", "koepfe": "1, 2, 3"},
    "Netz k = 5": {"reiter": "lernen"},
    "Netz k = 9": {"reiter": "lernen", "netz_k": 9},
}
PRESET_HELP = {
    "Drei Haufen (3, 4, 5)": "Voreinstellung: drei Haufen mit höchstens 7 Steinen, Stellung (3, 4, 5). Sie ist N mit genau einem Gewinnzug.",
    "Zwei Haufen": "Zwei Haufen: P-Stellungen sind genau die mit gleich großen Haufen (die Diagonale der Karte), Stellung (3, 5).",
    "(1, 2, 3) ist P": "Die Stellung (1, 2, 3) ist P: Der Ziehende verliert, es gibt keinen Gewinnzug. Ihre Nim-Summe ist 0.",
    "Sieben Steine (1/8)": "Haufen bis 7: In jeder Zelle k = 2 bis 6 ist genau 1/8 aller Stellungen P (Experiment „Wie selten ist P?“). Hier k = 5, Stellung (1, 2, 3, 4, 5) ist N.",
    "Falle: Spiegelregel bei drei Haufen": "Die Spiegelregel stimmt bei zwei Haufen, bei drei Haufen und Haufen bis 30 übersieht sie die meisten P-Stellungen (Experiment „Eine Regel aus einer Zelle“).",
    "Turtles n = 8": "Turning Turtles mit 8 Münzen und den richtigen Werten (Münze i hat den Wert i): keine Abweichung. Reiter „Nim in Verkleidung“.",
    "Falle: Ruler-Werte auf Turtles": "Dieselben 8 Münzen von Turning Turtles, aber mit der Wertetabelle des Ruler-Spiels: Die Vorhersage weicht bei einem Teil der Belegungen ab.",
    "Gegenfall: zwei Köpfe": "Zwei Köpfe auf einmal ist keine Summe von Einzelmünzen: Mit allen Werten 0 weicht die Vorhersage bei vielen Belegungen ab.",
    "Netz k = 5": "Reiter „Nim lernen“: Bei 5 Haufen zu 3 Bit lernt das trainierte Netz die Regel auf ungesehene Stellungen; das Handnetz stimmt auf allen Stellungen.",
    "Netz k = 9": "Reiter „Nim lernen“: Bei 9 Haufen liegt der Test-Median des trainierten Netzes auf ungesehenen Stellungen beim Raten (vier von fünf Zufalls-Seeds, einer bei 0,639); das Handnetz stimmt weiterhin.",
}

ANNAHMEN = """
| Annahme | Was passiert, wenn sie verletzt ist | Wo es gemessen ist |
|---|---|---|
| **Normalspiel:** wer nicht mehr ziehen kann, verliert | In der Misère-Variante (wer den letzten Stein nimmt, verliert) gilt eine andere Regel; die Aussagen dieser Demo betreffen nur das Normalspiel | Misère ist hier nicht gemessen |
| **Endlich viele endliche Haufen,** ein Zug nimmt aus genau einem Haufen | Dürfte ein Zug mehrere Haufen ändern (wie in den Münzspielen „zwei Köpfe“), zerfällt das Spiel nicht mehr in Einzelkomponenten | Reiter „Nim in Verkleidung“, Gegenfall zwei Köpfe |
| **Die Regel wird an Zellen geprüft,** nicht bewiesen | Eine Regel, die in einer Zelle stimmt, kann in der nächsten kippen: die Spiegelregel stimmt bei k = 2 und übersieht bei k = 3 und Haufen bis 30 die meisten P-Stellungen (840 von 931; bei kleinerem n weniger, bei n = 2 keine) | Experiment „Eine Regel aus einer Zelle“ |
| **Münzspiele nur bis n = 16 live, bis n = 20 eingefroren** | Für größere n macht die Demo keine Aussage | Reiter „Nim in Verkleidung“ |
| **Trainiertes Netz: ein Aufbau** (eine tanh-Schicht mit 128 Einheiten, Adam, Lernrate 0,003; Vollbatch nur bei k = 5 und 8 mit 0,01; 3 Bit je Haufen) | Andere Aufbauten, Lernraten und Trainingsbudgets sind nicht gemessen; die Ursache des Übergangs ist nicht getrennt | Reiter „Nim lernen“ |
| **Erfundene Zufallsdaten:** Würfel-Stellungen und Trainingsstichproben stammen aus einem Zufallsgenerator | Es sind keine echten Spiele oder Spielstände | überall |
"""
