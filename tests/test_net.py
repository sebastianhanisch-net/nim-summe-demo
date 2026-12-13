"""Netz (nim_net.py) und Erzeugerskript (tools/nim_make_tables.py): Kodierung, Handnetz, Zufallsblock, Stichproben, Rückwärtsschritt. Trainiert wird hier nur in einem Mini-Lauf (k = 2, 200 Schritte, Optimierer-Test)."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

import nim_net as N
import nim_truth as T
from nim_rng import SplitMix64

ROOT = Path(__file__).resolve().parent.parent


def _load_tool():
    spec = importlib.util.spec_from_file_location("nim_make_tables", ROOT / "tools" / "nim_make_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MK = _load_tool()


def handnetz_scalar(heaps, k, bits=3):
    """Dritter Weg, wie im Handbeispiel: Summe der Paritäten über die Spalten, aus den Einheiten relu(S_b - j) mit a_0 = 1, a_j = 2(-1)^j gerechnet."""
    z = 0
    for b in range(bits):
        s = sum(h >> b & 1 for h in heaps)
        for j in range(k):
            z += (1 if j == 0 else 2 * (-1) ** j) * max(s - j, 0)
    return z >= 0.5


def test_kodierung_von_hand():
    assert N.encode(np.array([[5, 2]]), "binaer").tolist() == [[1, 0, 1, 0, 1, 0]]                  # 5 = 101 (niedrigstes Bit zuerst), 2 = 010
    assert N.encode(np.array([[7, 0]]), "dezimal").tolist() == [[1.0, 0.0]]
    assert N.encode(np.array([[1, 7]]), "onehot").sum(axis=1).tolist() == [2.0] and N.encode(np.array([[1, 7]]), "onehot")[0, [1, 15]].tolist() == [1.0, 1.0]
    assert N.encode(np.zeros((4, 5), dtype=int), "onehot").shape == (4, 40) and N.encode(np.zeros((4, 5), dtype=int), "binaer").shape == (4, 15)
    with pytest.raises(ValueError):
        N.encode(np.zeros((1, 2), dtype=int), "unbekannt")


def test_handnetz_bildet_die_spaltensumme_auf_ihre_paritaet_ab():
    """Von Hand: k = 3, Spaltensumme S = 0, 1, 2, 3 ergibt 0, 1, 2 - 2*1 = 0 und 3 - 2*2 + 2*1 = 1."""
    for k in range(1, 9):
        a = [1 if j == 0 else 2 * (-1) ** j for j in range(k)]
        assert [sum(a[j] * max(s - j, 0) for j in range(k)) for s in range(k + 1)] == [s % 2 for s in range(k + 1)]
    assert [sum(a * max(s - j, 0) for j, a in enumerate([1, -2, 2])) for s in range(4)] == [0, 1, 0, 1]


def test_handnetz_hat_3k_einheiten_und_einen_ausgang():
    w = N.handnetz_weights(5)
    assert w["w1"].shape == (15, 15) and w["b1"].shape == (15,) and w["w2"].shape == (15,) and N.handnetz_units(5) == 15
    assert N.handnetz_weights(8)["w1"].shape == (24, 24)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_handnetz_loest_alle_stellungen_exakt(k):
    truth = T.solve_multiset(k, 7)
    positions = N.all_positions(k)
    assert positions.shape == (8 ** k, k)
    predicted = N.handnetz_predict(N.handnetz_weights(k), positions)
    expected = np.array([truth[tuple(sorted(row))] for row in positions.tolist()])
    assert (predicted == expected).all()
    assert len({tuple(r) for r in positions.tolist()}) == 8 ** k                                       # jede Stellung genau einmal


@pytest.mark.parametrize("k", [6, 8, 10, 12])
def test_handnetz_gegen_wahrheit_auf_zufallsstellungen_und_gegen_den_skalaren_weg(k):
    truth = T.solve_multiset(k, 7)
    positions = N.random_positions(k, 3000, SplitMix64(1000 + k))
    predicted = N.handnetz_predict(N.handnetz_weights(k), positions)
    for row, p in zip(positions.tolist(), predicted.tolist()):
        assert p == truth[tuple(sorted(row))] == handnetz_scalar(row, k)


def test_ein_verstelltes_gewicht_wird_gefunden():
    """Mutationsprobe von Hand: a_1 von -2 auf +2 verfälscht die Parität (Spaltensumme 2 würde zu 4)."""
    k = 5
    truth = T.solve_multiset(k, 7)
    w = N.handnetz_weights(k)
    w["w2"][1] = 2.0
    positions = N.all_positions(k)
    predicted = N.handnetz_predict(w, positions)
    expected = np.array([truth[tuple(sorted(row))] for row in positions.tolist()])
    assert (predicted != expected).sum() > 0


def test_u64_block_ist_bitgleich_zur_einzelziehung():
    a, b = SplitMix64(5), SplitMix64(5)
    block = N.u64_block(a, 500)
    assert [int(x) for x in block] == [b.next_u64() for _ in range(500)] and a.state == b.state
    assert N.u64_block(a, 0).shape == (0,) and a.state == b.state
    assert [int(x) for x in N.below_block(a, 50, 8)] == [b.below(8) for _ in range(50)]
    assert SplitMix64(0).next_u64() == 0xE220A8397B1DCDAF and int(N.u64_block(SplitMix64(0), 1)[0]) == 0xE220A8397B1DCDAF       # bekannter Anker (SplitMix64, Zufalls-Seed 0)


def test_random_positions_sind_gleichverteilt_im_bereich():
    positions = N.random_positions(4, 4000, SplitMix64(3))
    assert positions.shape == (4000, 4) and positions.min() == 0 and positions.max() == 7
    counts = np.bincount(positions.ravel(), minlength=8)
    assert counts.min() > 1800 and counts.max() < 2200                                                 # Erwartung 2000 je Größe


@pytest.mark.parametrize("k", [3, 4, 8])
def test_trainings_und_teststellungen_ueberschneiden_sich_nicht_und_die_p_zahlen_stimmen(k):
    rng = SplitMix64(1001)
    train, test, (a, b, c, d) = MK.sample_split(k, 3, 2000, 2000, 500, 500, rng)
    assert not (set(map(tuple, train.tolist())) & set(map(tuple, test.tolist())))
    assert len(train) == a + b and len(test) == c + d
    assert (np.bitwise_xor.reduce(train, axis=1) == 0).sum() == a and (np.bitwise_xor.reduce(test, axis=1) == 0).sum() == c


def test_kleiner_zustandsraum_wird_gedeckelt_wie_im_plan():
    """k = 3: 512 Stellungen, 64 P und 448 N; Test hat Vorrang bis zur Hälfte: Training 340 Stellungen (42 P, 298 N), Test 170 (21 P, 149 N)."""
    train, test, counts = MK.sample_split(3, 3, 10000, 10000, 5000, 5000, SplitMix64(1001))
    assert counts == (42, 298, 21, 149) and len(train) == 340 and len(test) == 170


def test_rueckwaertsschritt_gegen_finite_differenzen():
    rng = SplitMix64(11)
    x = N.encode(N.random_positions(3, 6, rng), "binaer")
    y = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    params = MK.init_params(x.shape[1], 4, rng)
    analytic = MK.gradients(params, x, y)
    for q, g in enumerate(analytic):
        flat = params[q].reshape(-1)
        for i in range(min(flat.size, 6)):
            old = flat[i]
            flat[i] = old + 1e-6
            up = MK.loss(params, x, y)
            flat[i] = old - 1e-6
            down = MK.loss(params, x, y)
            flat[i] = old
            assert abs((up - down) / 2e-6 - g.reshape(-1)[i]) < 1e-6, (q, i)


def test_adam_senkt_den_verlust_auf_einer_kleinen_aufgabe():
    """Ein Schritt-Test ohne Genauigkeitsforderung: nach 200 Schritten ist der Verlust kleiner als zu Beginn (k = 2, 3 Bit, Vollbatch)."""
    rng = SplitMix64(7)
    positions = np.array(list(itertools.product(range(8), repeat=2)))
    y = (np.bitwise_xor.reduce(positions, axis=1) == 0).astype(float)
    x = N.encode(positions, "binaer")
    start = MK.loss(MK.init_params(x.shape[1], 16, SplitMix64(7)), x, y)
    params = MK.train(x, y, 16, 200, None, 0.01, rng)
    assert MK.loss(params, x, y) < start
