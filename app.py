"""Nim und die Nim-Summe - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Nim im Normalspiel: Die Wahrheit ist die vollständige Rückwärtsinduktion über alle Stellungen (ohne XOR und ohne mex); die Nim-Summe wird erst danach dagegen gehalten.
Dazu: eine Regel, die in einer Zelle stimmt und in der nächsten kippt, Münzspiele, die Nim in Verkleidung sind, und ein Netz, das die Regel darstellen kann; in dem gemessenen Aufbau
lernt ein trainiertes Netz sie nur bis etwa k = 6.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import time
from statistics import median

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import nim_coins as K
import nim_constants as C
import nim_core as CORE
import nim_evaluation as EV
import nim_net as NET
import nim_truth as TR
import nim_visualization as VIZ
from nim_layout import dunkles_design, kopf_css
from nim_presets import (
    bounds,
    clamp_state,
    init_session_state_defaults,
    load_permalink_settings,
    n_limit,
    roll_stellung,
    sidebar_presets,
    sync_query_params,
)
from nim_scenario import fit_stellung, format_stellung, parse_stellung
from nim_truth import arrangements

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Nim und die Nim-Summe – Sebastian Hanisch", layout="wide")


# ---------------------------------------------------------------- zwischengespeicherte Rechnungen (Schlüssel: alle Eingaben)
@st.cache_resource(show_spinner="Die Wahrheit wird über alle Multimengen gerechnet (je nach Größe bis zu einigen Sekunden) ...", max_entries=6)
def _truth(k, n):
    return TR.solve_multiset(k, n)


@st.cache_data(show_spinner=False)
def _rules(k, n):
    return CORE.compare_rules(_truth(k, n))


@st.cache_data(show_spinner=False)
def _p_map(k, n):
    """Die ersten P-Multimengen mit ihrer Anordnungszahl (für k ab 4)."""
    rows = [(format_stellung(t), arrangements(t)) for t, wins in _truth(k, n).items() if not wins]
    return rows[:25], len(rows)


@st.cache_resource(show_spinner="Die Wahrheit über alle Belegungen wird gerechnet (bis n = 16 rund eine Sekunde) ...", max_entries=6)
def _coin_truth(game, n):
    return K.solve_coins(game, n)


@st.cache_data(show_spinner=False)
def _coin_summary(game, n):
    win = _coin_truth(game, n)
    devs = {table: K.deviations(win, n, table) for table in K.TABLES}
    law = all((not win[m]) == K.zwei_law_p(m) for m in range(1 << n)) if game == "zwei" else None
    return devs, K.p_count(win), law


@st.cache_data(show_spinner="Die Einzelwerte der Münzen werden über das Produktspiel mit einem Nim-Haufen gerechnet (rund eine Sekunde) ...")
def _coin_values(game):
    return [K.coin_value_via_product(game, i, C.HEAP_LIMIT_PRODUCT) for i in range(1, C.VALUE_COINS_MAX + 1)]


@st.cache_data(show_spinner=False)
def _handnetz(k):
    """Handnetz gegen die Wahrheit (Haufen bis 7): bis k = 5 alle 8^k Stellungen, darüber 20 000 Zufallsstellungen (SplitMix64)."""
    from nim_rng import SplitMix64

    truth = TR.solve_multiset(k, 7)
    if k <= C.HANDNETZ_FULL_MAX_K:
        positions = NET.all_positions(k)
    else:
        positions = NET.random_positions(k, C.HANDNETZ_SAMPLE, SplitMix64(C.HANDNETZ_SAMPLE_SEED + k))
    predicted = NET.handnetz_predict(NET.handnetz_weights(k), positions)
    errors = sum(1 for row, pred in zip(positions.tolist(), predicted.tolist()) if truth[tuple(sorted(row))] != pred)
    return errors, len(positions), "alle" if k <= C.HANDNETZ_FULL_MAX_K else "Zufalls"


def _show(verdict):
    kind, text = verdict
    getattr(st, kind)(text)


# ---------------------------------------------------------------- Kopf, Einleitung, Erklärung
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Nim und die Nim-Summe")
st.markdown(
    """
**Nim** ist das einfachste unparteiische Spiel: **k Haufen** Steine, wer am Zug ist, nimmt mindestens einen Stein aus **einem** Haufen, und **wer nicht mehr ziehen kann, verliert**
(Normalspiel). Diese Demo rechnet zuerst die **Wahrheit** (vollständige Rückwärtsinduktion über alle Stellungen, ohne XOR) und hält danach die **Nim-Summe** (das XOR der
Haufengrößen) dagegen. Drei Reiter: **Nim** (dazu die Falle „Regel aus einer Zelle“), **Nim in Verkleidung** (Münzspiele, in denen die Summe versteckt ist) und
**Nim lernen** (ein Netz kann die Regel darstellen; in dem gemessenen Aufbau lernt ein trainiertes Netz sie nur bis etwa k = 6).

Die Spiele sind hier selbst das Vehikel; gewürfelte Stellungen und Trainingsstichproben sind erfundene Zufallsdaten, nichts davon ist Beratung. Zum Einstieg gibt es den Expander **💬 In einfachen Worten** (ohne Fachwörter). Weiter unten: **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/nim-summe-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Bei Nim liegen Haufen von Steinen auf dem Tisch, und wer am Zug ist, nimmt aus einem Haufen so viele Steine, wie er will. Wer den letzten Stein nimmt, gewinnt. Die Demo rechnet für jede Aufstellung von hinten her aus, wer bei fehlerfreiem Spiel gewinnt, und hält erst danach die Regel dagegen: Man addiert jede Zweierstelle der Haufengrößen einzeln ohne Übertrag (die Nim-Summe), und bei null verliert, wer am Zug ist. Außerdem zeigt sie, wo Regeln aus kleinen Fällen versagen, wie dieselbe Rechnung in Münzspielen steckt und bis zu welcher Haufenzahl ein kleines Netz die Regel lernt. Alle Aufstellungen sind erfundene Zufallsdaten.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/nim-summe-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Nim und die Nim-Summe", expanded=True):
    st.markdown(
        """
1. **Wahrheit durch Rückwärtsinduktion.** Eine Stellung ist **P** (der Ziehende verliert), wenn jeder Zug in eine **N**-Stellung führt, und **N** (der Ziehende gewinnt), wenn ein Zug in eine P-Stellung führt.
   Die Stellung ohne Zug ist P. Die Demo rechnet das für alle Stellungen aus, ohne eine Formel zu benutzen.
2. **Nim-Summe.** Man schreibt die Haufengrößen binär und addiert stellenweise ohne Übertrag (XOR). Beispiel: 1 ⊕ 2 ⊕ 3 = 0.
3. **Satz von Bouton (1901/02):** Eine Stellung ist P genau dann, wenn die Nim-Summe 0 ist. In jeder N-Stellung gibt es einen Zug nach P: einen Haufen $h_i$ mit $h_i \\oplus s < h_i$ auf $h_i \\oplus s$ verkleinern ($s$ ist die Nim-Summe).
4. **Warum das funktioniert:** Aus Summe 0 ändert jeder Zug genau einen Haufen und damit die Summe (also Summe ungleich 0). Bei Summe $s \\neq 0$ hat mindestens ein Haufen das höchste gesetzte Bit von $s$; dieser Haufen lässt sich verkleinern.
   Die Demo prüft das nicht als Beweis, sondern auf jeder Stellung der gewählten Zelle (k Haufen, Größe bis n).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()
clamp_state()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Nim** (wirkt im Reiter „Nim“)")
    k = st.slider("Haufenzahl k", *bounds("k_slider"), key="k_slider", help="Wie viele Haufen. Die Live-Rechnung ist auf höchstens 100 000 Multimengen-Stellungen begrenzt.")
    n = st.slider("Größte Haufengröße n", C.N_MIN, n_limit(k), key="n_slider", help=f"Jeder Haufen hat 0 bis n Steine. Für k = {k} rechnet die App live bis n = {n_limit(k)}.")
    st.text_input("Stellung (Haufengrößen, durch Komma getrennt)", key="stellung", help="Genau k Zahlen von 0 bis n. Passt die Eingabe nicht, zeigt die App die gewürfelte Stellung zum Zufalls-Seed.")
    seed = st.number_input("Zufalls-Seed der gewürfelten Stellung", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Stellung würfeln", width="stretch", on_click=roll_stellung)
    st.selectbox("Regel (Experiment „Eine Regel aus einer Zelle“)", CORE.RULES, key="regel", format_func=lambda r: CORE.RULE_LABELS[r])
    st.markdown("**Münzspiel** (wirkt im Reiter „Nim in Verkleidung“)")
    st.selectbox("Spiel", K.GAMES, key="spiel", format_func=lambda g: K.GAME_LABELS[g])
    st.selectbox("Wertetabelle der Vorhersage", K.TABLES, key="tabelle", format_func=lambda t: K.TABLE_LABELS[t],
                 help="Welchen Wert die Vorhersage jeder Münze zuordnet. Die passende Tabelle gehört zum Spiel; die anderen sind die Falle.")
    st.slider("Zahl der Münzen n", *bounds("muenz_n"), key="muenz_n", help="Alle 2^n Belegungen werden gerechnet (bis n = 16 live).")
    st.text_input("Köpfe auf den Plätzen (Beispielbelegung)", key="koepfe", help="Plätze 1 bis n von links, durch Komma getrennt; leer heißt: alle Münzen Zahl.")
    st.markdown("**Netz** (wirkt im Reiter „Nim lernen“)")
    st.slider("Haufenzahl k des Netzes", *bounds("netz_k"), key="netz_k", help="Haufen zu je 3 Bit (Größe 0 bis 7).")
    st.selectbox("Kodierung der Eingabe", NET.ENCODINGS, key="kod", format_func=lambda e: NET.ENCODING_LABELS[e],
                 help="Binär: 3 Eingänge je Haufen. Dezimal: ein Eingang je Haufen (Größe geteilt durch 7). One-hot: 8 Eingänge je Haufen. Gemessen sind dezimal und one-hot nur bei k = 3, 5 und 8.")

settings_values = {key: st.session_state[key] for key in (
    "reiter", "k_slider", "n_slider", "stellung", "seed_input", "regel", "spiel", "tabelle", "muenz_n", "koepfe", "netz_k", "kod")}
sync_query_params(settings_values)

st.radio("Reiter", C.REITER, key="reiter", format_func=lambda r: C.REITER_LABELS[r], horizontal=True)
reiter = st.session_state["reiter"]

# ================================================================ Reiter Nim
if reiter == "nim":
    position, accepted = fit_stellung(st.session_state["stellung"], int(k), int(n), int(seed))
    truth = _truth(int(k), int(n))
    cmps = _rules(int(k), int(n))
    xor_cmp = cmps["xor"]
    total = xor_cmp["total"]
    p_total = xor_cmp["p_total"]
    agree = total - xor_cmp["missed"] - xor_cmp["false_p"]
    wins = TR.is_win(truth, position)
    moves = TR.winning_moves(truth, position)
    rule_moves = CORE.xor_winning_moves(position)

    st.markdown("## 🎯 Ergebnis: Rückwärts rechnen")
    if not accepted:
        st.info(f"Die Eingabe passt nicht zu k = {k} und n = {n} (genau {k} Zahlen von 0 bis {n}); gezeigt wird die gewürfelte Stellung {format_stellung(position)} zum Zufalls-Seed {seed}.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("P-Stellungen", EV.fi(p_total), delta=f"von {EV.fi(total)} Stellungen", delta_color="off")
    m2.metric("Anteil P", EV.fp(100 * p_total / total), delta="gezählt in geordneten Stellungen", delta_color="off")
    m3.metric(f"Stellung {format_stellung(position)}", "N (Ziehender gewinnt)" if wins else "P (Ziehender verliert)", delta=f"Nim-Summe {CORE.nim_sum(position)}", delta_color="off")
    m4.metric("Gewinnzüge", len(moves), delta=f"Zählformel (Haufen mit dem höchsten Bit der Summe): {CORE.top_bit_count(position)}", delta_color="off")
    if k == 2:
        st.plotly_chart(VIZ.build_p_map(truth, int(n), position), width="stretch", key="p_map")
        st.caption("Karte aller Stellungen mit zwei Haufen: grün sind die P-Stellungen, grau die N-Stellungen, das Kreuz ist die gewählte Stellung.")
    elif k == 3:
        st.plotly_chart(VIZ.build_slices(truth, int(n), position), width="stretch", key="p_slices")
        st.caption("Schnitte durch den Würfel der Stellungen mit drei Haufen (Haufen 3 = 0 bis höchstens 7): grün P, grau N, das Kreuz ist die gewählte Stellung, falls ihr dritter Haufen gezeigt wird.")
    else:
        rows, count = _p_map(int(k), int(n))
        st.markdown(f"Die P-Multimengen bei k = {k}, n = {n} ({EV.fi(count)} Multimengen, davon die ersten {len(rows)} in aufsteigender Reihenfolge):")
        st.dataframe([{"Haufen": text, "Zahl der Anordnungen": EV.fi(arr)} for text, arr in rows], hide_index=True, width="stretch")
    if moves:
        st.markdown("**Gewinnzüge aus der Wahrheit** (Haufen i von a auf b Steine): " + "; ".join(f"Haufen {i + 1}: {position[i]} → {b}" for i, b in moves)
                    + (f". Nach der Regel („h XOR s < h“) dieselben {len(rule_moves)} Züge." if sorted(moves) == sorted(rule_moves) else ". **Die Regel nennt andere Züge.**"))
    st.markdown("## ❓ Kernfrage: Ist eine Stellung genau dann P, wenn die Nim-Summe 0 ist?")
    _show(EV.verdict_truth(int(k), int(n), p_total, total, agree, position, wins, len(moves)))

    st.markdown("---")
    st.subheader("🔬 Eine Regel aus einer Zelle (die Falle)")
    st.markdown(
        """
Wer nur eine kleine Zelle ansieht, findet leicht eine Regel, die dort stimmt. Hier stehen drei Kandidaten gegen die Wahrheit derselben Zelle (k und n wie links):

| Regel | Sie sagt | Was gemessen wird |
|---|---|---|
| **Nim-Summe gleich 0** | P genau dann, wenn das XOR der Haufengrößen 0 ist | Bouton-Regel |
| **Spiegelregel** | P, wenn die positiven Haufen in gleiche Paare zerfallen (der Zweite spiegelt jeden Zug) | stimmt bei k = 2, hinreichend, aber nicht notwendig ab k = 3 mit Haufen bis mindestens 3 |
| **Gerade Steinzahl** | P, wenn die Gesamtzahl der Steine gerade ist | notwendig, aber nicht hinreichend |
        """
    )
    rule = st.session_state["regel"]
    st.plotly_chart(VIZ.build_rule_bars(cmps, int(k), int(n)), width="stretch", key="rule_bars")
    st.caption("Je Regel: wie viele geordnete Stellungen sie anders einstuft als die Wahrheit, getrennt nach Richtung. Die Nim-Summe hat keine Abweichung.")
    _show(EV.verdict_rule(rule, int(k), int(n), cmps[rule]))

    st.markdown("---")
    st.subheader("🔬 Was kostet die Wahrheit?")
    counts = CORE.state_counts(int(k), int(n))
    st.plotly_chart(VIZ.build_count_bars(counts), width="stretch", key="count_bars")
    st.caption("Drei Zähleinheiten für dieselbe Zelle: geordnete Stellungen (n+1)^k, Multimengen C(n+k, k) (die Reihenfolge der Haufen spielt keine Rolle) und Komponentenzustände k(n+1) (so viele, wie die Haufen einzeln haben).")
    _show(EV.verdict_counts(int(k), int(n), counts))
    if st.button("⏱ Zeit der Rückwärtsinduktion messen (3 Läufe, Größenordnung)", key="zeit_knopf"):
        with st.spinner("Rechnet drei Läufe der Wahrheit über alle Multimengen (je nach Zelle bis zu einigen Sekunden) ..."):
            seconds = []
            for _ in range(3):
                start = time.perf_counter()
                TR.solve_multiset(int(k), int(n))
                seconds.append(time.perf_counter() - start)
        st.session_state["zeit"] = {"k": int(k), "n": int(n), "sek": seconds}
    zeit = st.session_state.get("zeit")
    if zeit and (zeit["k"], zeit["n"]) == (int(k), int(n)):
        st.caption(f"Gemessen für k = {k}, n = {n} auf dem Rechner, der diese Seite ausliefert: {', '.join(EV.fd(s, 2) for s in zeit['sek'])} Sekunden (nur eine Größenordnung, kein Befund).")
    zeiten = EV.load_data("zeiten")["rows"]
    st.markdown("**Eingefroren: Zustandszahlen und Zeiten** (Zahlen exakt; Sekunden: Größenordnung auf dem Entwicklerrechner, mehrere Läufe nebeneinander):")
    st.dataframe([{"k": r["k"], "n": r["n"], "geordnet": EV.fi(r["geordnet"]), "Multimengen": EV.fi(r["multimengen"]), "Komponenten": EV.fi(r["komponenten"]),
                   "Sekunden geordnet (kleinster/größter Lauf)": "nicht gerechnet" if r["sek_geordnet"] is None else f"{EV.fd(min(r['sek_geordnet']), 2)} / {EV.fd(max(r['sek_geordnet']), 2)}",
                   "Sekunden Multimengen": "–" if r["sek_multimengen"] is None else f"{EV.fd(min(r['sek_multimengen']), 2)} / {EV.fd(max(r['sek_multimengen']), 2)}"} for r in zeiten],
                 hide_index=True, width="stretch")

    st.markdown("---")
    st.subheader("🔬 Wie selten ist P?")
    raster = EV.load_data("raster")["rows"]
    st.plotly_chart(VIZ.build_raster_heatmap(raster, (int(k), int(n))), width="stretch", key="raster_map")
    st.caption("Eingefroren: P-Anteil (geordnete Stellungen) für k = 2 bis 6 und n = 1 bis 16. Das Quadrat markiert die gewählte Zelle, falls sie im Raster liegt; ihr Wert unten wird live gerechnet.")
    _show(EV.verdict_raster(int(k), int(n), p_total, total, raster))

# ================================================================ Reiter Nim in Verkleidung
elif reiter == "verkleidung":
    game, table, coins = st.session_state["spiel"], st.session_state["tabelle"], int(st.session_state["muenz_n"])
    st.markdown("## 🎯 Ergebnis: Münzspiele, in denen Nim steckt")
    st.markdown(
        """
Münzen liegen in einer Reihe (Platz 1 bis n von links), jede mit Kopf oder Zahl. Ein Zug dreht einen Kopf auf Zahl und ändert höchstens Plätze links davon, also endet das Spiel.

| Spiel | Zug | Vorhersage (Wert der Münze auf Platz i) |
|---|---|---|
| **Turning Turtles** | ein Kopf wird Zahl, wahlweise dreht man eine Münze links davon mit | $i$ |
| **Ruler** | beliebig viele (mindestens eine) aufeinanderfolgende Münzen umdrehen, die rechte muss Kopf sein | größte Zweierpotenz, die $i$ teilt |
| **Zwei Köpfe auf einmal** (eigene Variante) | zwei beliebige Köpfe werden Zahl | Gegenfall: kein Wert passt |

Die Vorhersage lautet: Eine Belegung ist **P genau dann, wenn das XOR der Werte aller Köpfe 0 ist**. Gerechnet wird die Wahrheit über alle $2^n$ Belegungen ohne XOR und ohne mex.
        """
    )
    devs, p_count, law = _coin_summary(game, coins)
    st.plotly_chart(VIZ.build_coin_bars(game, coins, devs, 2 ** coins), width="stretch", key="coin_bars")
    st.caption("Abweichungen der Vorhersage von der Wahrheit bei den drei Wertetabellen; grün heißt keine Abweichung. Die Tabelle des anderen Spiels ist die Falle.")

    shown = min(coins, C.VALUE_COINS_MAX)
    values_product = _coin_values(game)[:shown]
    table_values = [K.VALUE_FUNCTIONS[table](i) for i in range(1, shown + 1)]
    st.markdown(f"**Wert je Münze** (Münzen 1 bis {shown}): links der Einzelwert über das Produktspiel mit einem Nim-Haufen (die Haufengröße, bei der „Münze i allein auf Kopf“ plus Haufen P ist), rechts die gewählte Wertetabelle.")
    st.dataframe([{"Münze": i, "Wert aus der Wahrheit (Produktspiel)": v, "Wert der gewählten Tabelle": t} for i, v, t in zip(range(1, shown + 1), values_product, table_values)],
                 hide_index=True, width="stretch")

    heads = parse_stellung(st.session_state["koepfe"]) if st.session_state["koepfe"].strip() else ()
    if heads is not None and all(1 <= i <= coins for i in heads) and len(set(heads)) == len(heads):
        mask = K.mask_from_heads(heads, coins)
        win = _coin_truth(game, coins)
        predicted_p = CORE.nim_sum([K.VALUE_FUNCTIONS[table](i) for i in heads]) == 0
        if win[mask]:
            options = K.winning_options(game, mask, coins, win)
            st.markdown(f"**Beispielbelegung** (Köpfe auf {', '.join(map(str, heads)) if heads else 'keinem Platz'}): N, der Ziehende gewinnt. Ein Gewinnzug führt zur Belegung mit Köpfen auf "
                        f"{', '.join(map(str, K.heads_of(options[0], coins))) or 'keinem Platz'} (P). Die Vorhersage sagt: {'P' if predicted_p else 'N'}.")
        else:
            st.markdown(f"**Beispielbelegung** (Köpfe auf {', '.join(map(str, heads)) if heads else 'keinem Platz'}): P, der Ziehende verliert. Die Vorhersage sagt: {'P' if predicted_p else 'N'}.")
    else:
        st.info(f"Die Beispielbelegung passt nicht: erwartet werden verschiedene Plätze von 1 bis {coins}, durch Komma getrennt.")

    st.markdown("## ❓ Kernfrage: Ist das Spiel eine Summe von Einzelmünzen?")
    _show(EV.verdict_coins(game, table, coins, devs[table], p_count, law))
    frozen = EV.load_data("muenzen")["rows"]
    st.markdown(f"**Eingefroren: n = 17 bis 20** ({K.GAME_LABELS[game]}, Wertetabelle „{K.TABLE_LABELS[table]}“; alle 2^n Belegungen, im Erzeugerskript gerechnet):")
    st.dataframe([{"n": r["n"], "Belegungen": EV.fi(r["belegungen"]), "P-Belegungen": EV.fi(r["p"][game]), "Abweichungen der Vorhersage": EV.fi(r["abweichungen"][game][table])} for r in frozen],
                 hide_index=True, width="stretch")

# ================================================================ Reiter Nim lernen
else:
    nk, kod = int(st.session_state["netz_k"]), st.session_state["kod"]
    table_rows = EV.load_data("netz")["rows"]
    aufbau = EV.load_data("netz")["aufbau"]
    st.markdown("## 🎯 Ergebnis: Darstellbarkeit gegen Trainierbarkeit")
    st.markdown(
        f"""
Die Stellungen haben {nk} Haufen zu je 3 Bit (Größe 0 bis 7). Zwei Netze mit je **einer verdeckten Schicht**:

* **Handnetz** (von Hand gebaut, nicht trainiert): $3k$ ReLU-Einheiten, je Bit-Spalte eine Parität der Spaltensumme; es **stellt** die Regel dar. Hier: {3 * nk} Einheiten.
* **Trainiertes Netz:** {aufbau['hidden']} tanh-Einheiten, Adam (Minibatch {aufbau['batch']}, Lernrate {EV.fd(aufbau['lr'], 3)}, {EV.fi(aufbau['steps'])} Schritte), Training und Test ab k = 6 je zur Hälfte auf P-Stellungen (bei k = 3 bis 5 ist P knapp, bei k = 3 sind es 21 von 170 Teststellungen);
  **getestet nur auf Stellungen, die nicht im Training stehen**. Gemessen wird das Mittel aus Trefferquote auf P und auf N (Raten liegt dafür bei 0,500; die Spalte „Training“ ist die einfache Trefferquote). Das Training steht eingefroren in der Tabelle (die App trainiert nie).
        """
    )
    errors, tested, how = _handnetz(nk)
    row = EV.net_row(table_rows, kod, nk)
    st.plotly_chart(VIZ.build_net_curve(table_rows, kod if any(r["kod"] == kod for r in table_rows) else "binaer", nk), width="stretch", key="net_curve")
    st.caption(f"Eingefroren: Test-Median über {len(aufbau['seeds'])} Zufalls-Seeds (Band: kleinster bis größter Wert) für die Kodierung {NET.ENCODING_LABELS[kod]}; gestrichelt das Handnetz. Senkrechte Linie: gewähltes k.")
    st.markdown("## ❓ Kernfrage: Wie weit lässt sich die Regel lernen?")
    st.caption(f"Handnetz-Prüfung: {'alle ' + EV.fi(tested) + ' Stellungen' if how == 'alle' else EV.fi(tested) + ' Zufallsstellungen'} (Haufen bis 7) gegen die Wahrheit der Rückwärtsinduktion über alle Multimengen.")
    _show(EV.verdict_net(nk, kod, errors, tested, row))
    st.markdown("**Tabelle der Messung** (Test auf ungesehenen Stellungen; Zahl der Stellungen je Zelle genannt):")
    shown_rows = [r for r in table_rows if r["kod"] == kod]
    st.dataframe([{"Aufbau": "Minibatch" if r["setup"] == "minibatch" else "Vollbatch (Lernrate 0,01, 1 500 Schritte)", "k": r["k"], "Trainingsstellungen": EV.fi(r["n_train"]), "Teststellungen": EV.fi(r["n_test"]),
                   "Test-Median": EV.fd(median(r["test"])), "kleinster": EV.fd(min(r["test"])), "größter": EV.fd(max(r["test"])),
                   "Training (Median, einfache Trefferquote)": EV.fd(median(r["train"]))} for r in shown_rows], hide_index=True, width="stretch")
    st.info("Der Übergang liegt in diesem Aufbau bei k = 7 bis 9; welcher Regler ihn verursacht (Daten, Größe, Schritte, Kodierung), ist nicht getrennt. Die Darstellbarkeit (Handnetz) ist gesichert, die Trainierbarkeit nur für diesen Aufbau gemessen (bei k = 3 bis 6 lernt das Netz die Regel in diesem Aufbau).")

# ================================================================ gemeinsamer Schluss
st.markdown("---")
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(C.ANNAHMEN)

st.markdown("---")
with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/nim-summe-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $k$ Haufen mit Größen $h = (h_1, \dots, h_k)$, jeder mit $0 \le h_i \le n$. Gesucht ist, ob der Ziehende bei bestem Spiel gewinnt (**N**) oder verliert (**P**), und im Fall N ein Gewinnzug.

| Symbol | Bedeutung |
|---|---|
| $h_i$ | Zahl der Steine im Haufen $i$ |
| $\mathrm{Opt}(h)$ | Menge der Stellungen, die ein Zug erreicht (ein Haufen wird verkleinert) |
| $\oplus$, $s$ | Nim-Summe (XOR) und $s = h_1 \oplus \dots \oplus h_k$ |
| $w_i$ | Wert der Münze auf Platz $i$ in den Münzspielen |
| $S_b$ | Zahl der Haufen, in denen Bit $b$ gesetzt ist (Spaltensumme) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/nim-summe-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind $k$ Haufen mit Größen $h = (h_1, \dots, h_k)$, jeder mit $0 \le h_i \le n$. Gesucht ist, ob der Ziehende bei bestem Spiel gewinnt (**N**) oder verliert (**P**), und im Fall N ein Gewinnzug.

| Symbol | Bedeutung |
|---|---|
| $h_i$ | Zahl der Steine im Haufen $i$ |
| $\mathrm{Opt}(h)$ | Menge der Stellungen, die ein Zug erreicht (ein Haufen wird verkleinert) |
| $\oplus$, $s$ | Nim-Summe (XOR) und $s = h_1 \oplus \dots \oplus h_k$ |
| $w_i$ | Wert der Münze auf Platz $i$ in den Münzspielen |
| $S_b$ | Zahl der Haufen, in denen Bit $b$ gesetzt ist (Spaltensumme) |

**Wahrheit (Rückwärtsinduktion, ohne XOR).**

$$P(h) \iff \forall\, h' \in \mathrm{Opt}(h):\ N(h')$$

$$N(h) \iff \exists\, h' \in \mathrm{Opt}(h):\ P(h')$$

**Satz von Bouton (1901/02), Normalspiel.**

$$P(h) \iff h_1 \oplus h_2 \oplus \dots \oplus h_k = 0$$

**Gewinnzug** in jeder N-Stellung: jeder Haufen mit $h_i \oplus s < h_i$ wird auf $h_i \oplus s$ verkleinert; es gibt so viele Gewinnzüge wie Haufen, in denen das höchste gesetzte Bit von $s$ gesetzt ist.

$$h_i \to h_i \oplus s \quad \text{für jedes } i \text{ mit } h_i \oplus s < h_i$$

**Zählung der Zustände** (drei Einheiten, nie mischen): geordnete Stellungen, Multimengen, Komponentenzustände.

$$(n+1)^k, \qquad \binom{n+k}{k}, \qquad k\,(n+1)$$

**Anteil der P-Stellungen** bei $n = 2^b - 1$ (an den gerechneten Zellen bestätigt):

$$\#P = 2^{\,b\,(k-1)} \quad \text{von} \quad (n+1)^k = 2^{\,b\,k}$$

**Münzspiele.** Eine Belegung ist P genau dann, wenn das XOR der Werte der Köpfe 0 ist; Turtles: $w_i = i$, Ruler: $w_i$ ist die größte Zweierpotenz, die $i$ teilt.

$$P(\text{Belegung}) \iff \bigoplus_{i \,\text{mit Kopf}} w_i = 0$$

**Handnetz.** Jede Bit-Spalte $b$ bildet die Spaltensumme $S_b$ mit $k$ ReLU-Einheiten auf ihre Parität ab; die Stellung ist N, wenn die Summe der Paritäten mindestens $1/2$ ist.

$$\sum_{j=0}^{k-1} a_j \,\mathrm{ReLU}(S_b - j) = S_b \bmod 2, \qquad a_0 = 1,\ a_j = 2\,(-1)^j \ (j \ge 1)$$

**Literatur (aus der Literatur, Zusammenfassung gelesen, vor Veröffentlichung am Original prüfen).** C. L. Bouton, „Nim, a game with a complete mathematical theory“, *Annals of Mathematics* (2) 3 (1901/02), S. 35 bis 39.
Die Münzspiele Turning Turtles und Ruler stehen in Berlekamp, Conway, Guy: *Winning Ways for your Mathematical Plays* (1982); die Seitenangaben sind nicht geprüft. Die Spiegelregel, die Variante „zwei Köpfe auf einmal“ und das Netz sind eigene Messungen dieser Demo.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
