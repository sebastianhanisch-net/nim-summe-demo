"""Netz für „Nim lernen“: Kodierung der Stellungen und das von Hand gebaute Netz (Darstellbarkeit). Das Training steht nur im Erzeugerskript
tools/nim_make_tables.py; die App trainiert nie, die Tests nur in einem Mini-Lauf (k = 2, 200 Schritte).

Haufen haben 3 Bit (Größe 0 bis 7). Kodierungen: binär (3 Eingänge je Haufen), dezimal (ein Eingang je Haufen: Größe geteilt durch 7), one-hot
(8 Eingänge je Haufen). Handnetz: eine ReLU-Schicht mit 3k Einheiten; Einheit (b, j) rechnet relu(S_b - j), S_b ist die Zahl der Haufen mit gesetztem Bit b
(Spaltensumme), der Ausgang gewichtet die Einheiten einer Spalte mit a_0 = 1 und a_j = 2(-1)^j und bildet S_b so auf die Parität von S_b ab. N (der Ziehende gewinnt)
genau dann, wenn die Summe der Paritäten über die Spalten mindestens 0,5 ist."""

from __future__ import annotations

import numpy as np

BITS = 3
ENCODINGS = ("binaer", "dezimal", "onehot")
ENCODING_LABELS = {"binaer": "binär", "dezimal": "dezimal", "onehot": "one-hot"}


def encode(positions: np.ndarray, kind: str, bits: int = BITS) -> np.ndarray:
    """Eingabematrix (Zeilen: Stellungen, Spalten: Eingänge) für Stellungen der Form (m, k) mit Haufengrößen 0 bis 2^bits - 1."""
    positions = np.asarray(positions, dtype=np.int64)
    size = 1 << bits
    if kind == "binaer":
        return ((positions[:, :, None] >> np.arange(bits)) & 1).reshape(len(positions), -1).astype(float)
    if kind == "dezimal":
        return positions.astype(float) / (size - 1)
    if kind == "onehot":
        out = np.zeros((len(positions), positions.shape[1] * size))
        rows = np.arange(len(positions))
        for j in range(positions.shape[1]):
            out[rows, j * size + positions[:, j]] = 1.0
        return out
    raise ValueError(f"unbekannte Kodierung: {kind}")


def handnetz_weights(k: int, bits: int = BITS) -> dict:
    """Gewichte des Handnetzes für k Haufen: W1 (3k·k Eingänge × bits·k Einheiten) mit Bias b1, Ausgangsgewichte w2 und Bias b2 = -0,5.

    Eingang j·bits + b ist Bit b des Haufens j (Kodierung „binär“); Einheit b·k + jj liest nur die Eingänge der Spalte b."""
    w1 = np.zeros((k * bits, bits * k))
    b1 = np.zeros(bits * k)
    w2 = np.zeros(bits * k)
    for b in range(bits):
        for jj in range(k):
            unit = b * k + jj
            for j in range(k):
                w1[j * bits + b, unit] = 1.0
            b1[unit] = -float(jj)
            w2[unit] = 1.0 if jj == 0 else 2.0 * (-1) ** jj
    return {"w1": w1, "b1": b1, "w2": w2, "b2": -0.5}


def handnetz_predict(weights: dict, positions: np.ndarray, bits: int = BITS) -> np.ndarray:
    """True heißt N (der Ziehende gewinnt): Ausgang des Handnetzes größer als 0 (also Summe der Paritäten mindestens 0,5)."""
    hidden = np.maximum(encode(positions, "binaer", bits) @ weights["w1"] + weights["b1"], 0.0)
    return hidden @ weights["w2"] + weights["b2"] > 0.0


def handnetz_units(k: int, bits: int = BITS) -> int:
    return bits * k


GAMMA = 0x9E3779B97F4A7C15
_MASK64 = (1 << 64) - 1


def u64_block(rng, count: int) -> np.ndarray:
    """Die nächsten `count` Ausgaben von SplitMix64 auf einmal (vektorisiert, bitgleich zu `count` Aufrufen von rng.next_u64()); der Zustand rückt weiter.

    SplitMix64 ist zählerbasiert (Zustand + i·γ), darum lässt sich der Strom ohne Schleife erzeugen. Ganzzahlen: auf jeder Plattform dieselben Bits."""
    steps = np.arange(1, count + 1, dtype=np.uint64)
    z = np.uint64(rng.state) + steps * np.uint64(GAMMA)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    rng.state = (rng.state + count * GAMMA) & _MASK64
    return z


def below_block(rng, count: int, bound: int) -> np.ndarray:
    """`count` Ganzzahlen in 0 bis bound-1 (Rest der Division wie SplitMix64.below)."""
    return (u64_block(rng, count) % np.uint64(bound)).astype(np.int64)


def random_positions(k: int, count: int, rng, size: int = 1 << BITS) -> np.ndarray:
    """`count` gleichverteilte Stellungen mit k Haufen der Größe 0 bis size-1 (Zeilen); gleiche Folge wie Haufen für Haufen gezogene Werte."""
    return below_block(rng, count * k, size).reshape(count, k)


def all_positions(k: int, size: int = 1 << BITS) -> np.ndarray:
    """Alle size^k geordneten Stellungen als Matrix (size^k, k); Zeile r hat die Ziffern von r zur Basis size (erste Ziffer vorn)."""
    index = np.arange(size ** k, dtype=np.int64)
    return np.stack([(index // size ** (k - 1 - j)) % size for j in range(k)], axis=1)
