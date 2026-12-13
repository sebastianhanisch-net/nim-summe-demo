"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

from __future__ import annotations

from statistics import median

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import nim_constants as C
from nim_coins import GAME_LABELS, TABLE_LABELS
from nim_core import RULE_LABELS
from nim_net import ENCODING_LABELS

COLORSCALE_PN = [[0.0, C.COLOR_N], [1.0, C.COLOR_P]]


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_p_map(truth: dict, n: int, position) -> go.Figure:
    """Zwei Haufen: Karte der Stellungen (a, b); P grün, N grau, die gewählte Stellung ist markiert."""
    z = [[0 if truth[tuple(sorted((a, b)))] else 1 for a in range(n + 1)] for b in range(n + 1)]
    fig = go.Figure(go.Heatmap(z=z, x=list(range(n + 1)), y=list(range(n + 1)), colorscale=COLORSCALE_PN, zmin=0, zmax=1, showscale=False,
                               hovertemplate="Haufen 1 = %{x}, Haufen 2 = %{y}: %{customdata}<extra></extra>",
                               customdata=[["P" if cell else "N" for cell in row] for row in z]))
    if len(position) == 2:
        fig.add_trace(go.Scatter(x=[position[0]], y=[position[1]], mode="markers", marker=dict(symbol="x", size=12, color=C.COLOR_ACCENT, line=dict(width=2)),
                                 name="gewählte Stellung", hoverinfo="skip"))
    fig.update_xaxes(title_text="Haufen 1")
    fig.update_yaxes(title_text="Haufen 2", scaleanchor="x", constrain="domain")
    return _base(fig, 420)


def build_slices(truth: dict, n: int, position, max_slices: int = 8) -> go.Figure:
    """Drei Haufen: Schnitte der Stellungen (a, b, c) bei festem dritten Haufen c = 0 bis höchstens 7; P grün, N grau."""
    cs = list(range(min(n, max_slices - 1) + 1))
    cols = min(4, len(cs))
    rows = -(-len(cs) // cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[f"Haufen 3 = {c}" for c in cs], horizontal_spacing=0.04, vertical_spacing=0.12)
    for index, c in enumerate(cs):
        z = [[0 if truth[tuple(sorted((a, b, c)))] else 1 for a in range(n + 1)] for b in range(n + 1)]
        fig.add_trace(go.Heatmap(z=z, colorscale=COLORSCALE_PN, zmin=0, zmax=1, showscale=False,
                                 hovertemplate=f"Haufen 1 = %{{x}}, Haufen 2 = %{{y}}, Haufen 3 = {c}: %{{customdata}}<extra></extra>",
                                 customdata=[["P" if cell else "N" for cell in row] for row in z]), row=index // cols + 1, col=index % cols + 1)
        if len(position) == 3 and position[2] == c:
            fig.add_trace(go.Scatter(x=[position[0]], y=[position[1]], mode="markers", marker=dict(symbol="x", size=9, color=C.COLOR_ACCENT, line=dict(width=2)),
                                     hoverinfo="skip", showlegend=False), row=index // cols + 1, col=index % cols + 1)
    fig.update_layout(height=190 * rows + 60, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_rule_bars(cmps: dict, k: int, n: int) -> go.Figure:
    """Abweichungen der drei Regeln in einer Zelle, getrennt nach Richtung (geordnete Stellungen)."""
    names = list(cmps)
    labels = [RULE_LABELS[name].split(" (")[0] for name in names]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[cmps[name]["missed"] for name in names], name="P-Stellungen, als N eingestuft (übersehen)", marker_color=C.COLOR_LINE))
    fig.add_trace(go.Bar(x=labels, y=[cmps[name]["false_p"] for name in names], name="N-Stellungen, als P gemeldet (falsch)", marker_color=C.COLOR_BAD))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="geordnete Stellungen")
    return _base(fig)


def build_count_bars(counts: dict) -> go.Figure:
    """Die drei Zähleinheiten derselben Zelle (logarithmische Achse; jede Zahl steht an ihrem Balken)."""
    labels = ["geordnete Stellungen", "Multimengen", "Komponentenzustände"]
    values = [counts["geordnet"], counts["multimengen"], counts["komponenten"]]
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=[C.COLOR_LINE, C.COLOR_P, C.COLOR_ACCENT], text=[f"{v:,}".replace(",", " ") for v in values], textposition="outside"))
    fig.update_yaxes(title_text="Zahl der Zustände (logarithmisch)", type="log")
    return _base(fig)


def build_raster_heatmap(rows: list[dict], selected: tuple[int, int]) -> go.Figure:
    """P-Anteil je Zelle (Haufenzahl k, größte Haufengröße n); die gewählte Zelle ist markiert."""
    ks = sorted({r["k"] for r in rows})
    ns = sorted({r["n"] for r in rows})
    share = {(r["k"], r["n"]): r["p"] / r["total"] for r in rows}
    z = [[share[(k, n)] for n in ns] for k in ks]
    fig = go.Figure(go.Heatmap(z=z, x=ns, y=ks, colorscale=[[0, "rgba(150,150,150,0.15)"], [1, C.COLOR_P]], colorbar=dict(title="P-Anteil", tickformat=".0%", nticks=4),
                               hovertemplate="k = %{y}, n = %{x}: P-Anteil %{z:.4f}<extra></extra>"))
    k_sel, n_sel = selected
    fig.add_trace(go.Scatter(x=[n_sel], y=[k_sel], mode="markers", marker=dict(symbol="square-open", size=18, color=C.COLOR_ACCENT, line=dict(width=3)),
                             name="gewählte Zelle", hoverinfo="skip", showlegend=False))
    fig.update_xaxes(title_text="größte Haufengröße n", dtick=1)
    fig.update_yaxes(title_text="Haufenzahl k", dtick=1)
    return _base(fig, 320)


def build_coin_bars(game: str, n: int, devs: dict, total: int) -> go.Figure:
    """Abweichungen der Vorhersage für ein Spiel bei den drei Wertetabellen."""
    labels = [TABLE_LABELS[t].split(" (")[0] for t in devs]
    fig = go.Figure(go.Bar(x=labels, y=list(devs.values()), marker_color=[C.COLOR_P if v == 0 else C.COLOR_BAD for v in devs.values()],
                           text=[f"{v:,}".replace(",", " ") for v in devs.values()], textposition="outside"))
    fig.update_yaxes(title_text=f"Abweichungen von {total:,}".replace(",", " ") + " Belegungen", rangemode="tozero")
    fig.update_xaxes(title_text=f"Wertetabelle ({GAME_LABELS[game]}, n = {n})")
    return _base(fig)


def build_net_curve(rows: list[dict], kod: str, k_selected: int) -> go.Figure:
    """Test-Median des trainierten Netzes je Haufenzahl k (Band: kleinster bis größter Wert über die Zufalls-Seeds), dazu das Handnetz bei 1,0."""
    rows = sorted((r for r in rows if r["kod"] == kod and r["setup"] == "minibatch"), key=lambda r: r["k"])
    ks = [r["k"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ks + ks[::-1], y=[max(r["test"]) for r in rows] + [min(r["test"]) for r in rows][::-1], fill="toself", fillcolor="rgba(76,120,168,0.18)",
                             line=dict(width=0), hoverinfo="skip", name="kleinster bis größter Wert"))
    fig.add_trace(go.Scatter(x=ks, y=[median(r["test"]) for r in rows], mode="lines+markers", line=dict(color=C.COLOR_LINE, width=3), name="trainiertes Netz (Test-Median)",
                             hovertemplate="k = %{x}: %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[min(ks), max(ks)] if ks else [], y=[1.0, 1.0], mode="lines", line=dict(color=C.COLOR_P, dash="dash"), name="Handnetz (alle geprüften Stellungen)", hoverinfo="skip"))
    fig.add_hline(y=0.5, line=dict(color="rgba(128,128,128,0.7)", dash="dot"), annotation_text="Raten (0,5)", annotation_position="bottom right")
    if k_selected in ks:
        fig.add_vline(x=k_selected, line=dict(color=C.COLOR_ACCENT, width=2))
    fig.update_xaxes(title_text="Haufenzahl k", dtick=1)
    fig.update_yaxes(title_text=f"Genauigkeit auf ungesehenen Stellungen ({ENCODING_LABELS[kod]})", range=[0.4, 1.02])
    return _base(fig, 380)
