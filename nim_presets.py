"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import nim_constants as C
from nim_core import RULES, max_n_live
from nim_net import ENCODINGS
from nim_coins import GAMES, TABLES
from nim_scenario import draw_stellung, parse_stellung


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    choices: tuple | None = None


SETTING_SPECS = {
    "reiter": SettingSpec("reiter", str, C.DEFAULT_SETTINGS["reiter"], choices=C.REITER),
    "k_slider": SettingSpec("k", int, C.DEFAULT_K, C.K_MIN, C.K_MAX),
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_CAP),
    "stellung": SettingSpec("stellung", str, C.DEFAULT_STELLUNG),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "regel": SettingSpec("regel", str, C.DEFAULT_REGEL, choices=RULES),
    "spiel": SettingSpec("spiel", str, C.DEFAULT_SPIEL, choices=GAMES),
    "tabelle": SettingSpec("tabelle", str, C.DEFAULT_TABELLE, choices=TABLES),
    "muenz_n": SettingSpec("muenz_n", int, C.DEFAULT_MUENZ_N, C.MUENZ_N_MIN, C.MUENZ_N_MAX),
    "koepfe": SettingSpec("koepfe", str, C.DEFAULT_KOEPFE),
    "netz_k": SettingSpec("netz_k", int, C.DEFAULT_NETZ_K, C.NETZ_K_MIN, C.NETZ_K_MAX),
    "kod": SettingSpec("kod", str, C.DEFAULT_KOD, choices=ENCODINGS),
}
PRESET_KEYS = {
    "reiter": "reiter", "k": "k_slider", "n": "n_slider", "stellung": "stellung", "seed": "seed_input", "regel": "regel",
    "spiel": "spiel", "tabelle": "tabelle", "muenz_n": "muenz_n", "koepfe": "koepfe", "netz_k": "netz_k", "kod": "kod",
}
KEY_OF_STATE = {state_key: key for key, state_key in PRESET_KEYS.items()}


def n_limit(k: int) -> int:
    """Größtes n, das die App bei k Haufen live rechnet (höchstens LIVE_LIMIT Multimengen-Zustände, höchstens N_CAP)."""
    return max_n_live(int(k), C.LIVE_LIMIT, C.N_CAP)


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def clamp_state():
    """Vor dem Zeichnen der Regler: n liegt höchstens an der Live-Grenze des gewählten k (sonst stürzt ein Regler mit berechneter Grenze ab)."""
    st.session_state["n_slider"] = max(C.N_MIN, min(int(st.session_state["n_slider"]), n_limit(st.session_state["k_slider"])))


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt; unbekannte Auswahlwerte werden ignoriert."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param not in qp:
            continue
        try:
            value = spec.caster(qp[spec.url_param])
        except (ValueError, TypeError):
            continue
        if spec.choices is not None and value not in spec.choices:
            continue
        if spec.lo is not None:
            value = max(spec.lo, value)
        if spec.hi is not None:
            value = min(spec.hi, value)
        st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler, auch den, zu dem das Preset nichts sagt (er bekommt den Standardwert): Markierung und angezeigter Fall passen zusammen."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert)
    mit dem Session State."""
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(KEY_OF_STATE[state_key], spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def roll_stellung():
    """Neuer Zufalls-Seed und daraus eine gewürfelte Stellung für die aktuellen k und n (Regler und Eingabefeld folgen)."""
    seed = random.randint(0, C.SEED_MAX)
    k = int(st.session_state["k_slider"])
    n = max(C.N_MIN, min(int(st.session_state["n_slider"]), n_limit(k)))
    st.session_state["seed_input"] = seed
    st.session_state["stellung"] = ", ".join(str(h) for h in draw_stellung(k, n, seed))


def stellung_gueltig(text, k, n) -> bool:
    position = parse_stellung(text)
    return position is not None and len(position) == k and all(0 <= h <= n for h in position)
