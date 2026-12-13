#!/usr/bin/env python3
"""Erzeugt und prüft die eingefrorenen Tabellen unter data/ (teure Läufe, die die App nicht live rechnet).

    python tools/nim_make_tables.py --make raster|zeiten|muenzen|netz|all     # schreibt data/*.json (netz: lange, siehe --partial)
    python tools/nim_make_tables.py --check [--netz]                           # rechnet neu und vergleicht; --netz trainiert ein Teilraster neu (Band)

Wahrheit überall: vollständige Rückwärtsinduktion über alle Zustände ohne XOR und ohne mex (nim_truth, nim_coins); die Regel (XOR) wird erst danach dagegen gehalten.
Das Training des Netzes steht nur hier (die App trainiert nie, die Tests nur in einem Mini-Lauf). Reproduzierbarer Zufall nur über SplitMix64 (nim_rng), Zufalls-Seeds 1 bis 5.
Gleitkomma-Ergebnisse des Trainings sind plattformabhängig (BLAS): die Tabelle ist eine Messung dieses Laufs, `--check --netz` vergleicht als Band.

Entscheidungskriterien (vor dem Lauf festgelegt, nach v07_ursache.py der Vormessung): „gelernt“ = Test-Median mindestens 0,95, „Raten“ = Test-Median höchstens 0,60
(Test-Median = Mittel aus Trefferquote auf P und auf N, dafür liegt Raten bei 0,500); Test nur auf Stellungen, die nicht im Training stehen. Training und Test sind
ab k = 6 je zur Hälfte P; bei k = 3 bis 5 deckelt sample_split die P-Stellungen (P ist dort knapp)."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import nim_coins as K  # noqa: E402
import nim_core as C  # noqa: E402
import nim_net as N  # noqa: E402
import nim_truth as T  # noqa: E402
from nim_rng import SplitMix64  # noqa: E402

DATA = ROOT / "data"
RASTER_KS = (2, 3, 4, 5, 6)
RASTER_NS = tuple(range(1, 17))
ZEITEN_ZELLEN = ((5, 12), (6, 9), (3, 78), (10, 9))
MUENZ_N = (17, 18, 19, 20)
NETZ_SEEDS = (1, 2, 3, 4, 5)
NETZ_KS = tuple(range(3, 13))
NETZ_KOD_KS = (3, 5, 8)
BASIS = dict(bits=3, hidden=128, steps=20000, batch=256, lr=0.003, n_train=20000, n_test=10000, p_share=0.5)
VOLL = dict(batch=None, lr=0.01, steps=1500)


def write_json(name: str, payload: dict) -> None:
    DATA.mkdir(exist_ok=True)
    (DATA / name).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def read_json(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Raster P-Anteil
def raster_rows() -> list[dict]:
    rows = []
    for k in RASTER_KS:
        for n in RASTER_NS:
            truth = T.solve_multiset(k, n)
            p = T.p_count(truth)
            xor_p = sum(T.arrangements(t) for t in truth if C.nim_sum(t) == 0)
            assert p == xor_p, (k, n)
            rows.append({"k": k, "n": n, "p": p, "total": (n + 1) ** k})
    return rows


def make_raster() -> None:
    write_json("nim_raster.json", {"hinweis": "P-Stellungen (geordnet gezählt) aus der Rückwärtsinduktion über alle Multimengen; Nenner (n+1)^k.", "rows": raster_rows()})


# ---------------------------------------------------------------- Zustandszahlen und Zeiten (Tabelle 1)
def solve_ordered(k: int, n: int) -> bytearray:
    """Wahrheit über alle (n+1)^k geordneten Stellungen (nur für die Zeitmessung): Index zur Basis n+1, alle Optionen haben kleineren Index."""
    base = n + 1
    powers = [base ** (k - 1 - i) for i in range(k)]
    win = bytearray(base ** k)
    for index, position in enumerate(itertools.product(range(base), repeat=k)):
        for i in range(k):
            if any(not win[index - d * powers[i]] for d in range(1, position[i] + 1)):
                win[index] = 1
                break
    return win


def timed(function, runs: int) -> list[float]:
    out = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        out.append(round(time.perf_counter() - start, 3))
    return out


def zeiten_rows(with_times: bool) -> list[dict]:
    rows = []
    for k, n in ZEITEN_ZELLEN:
        counts = C.state_counts(k, n)
        row = {"k": k, "n": n, **counts, "sek_geordnet": None, "sek_multimengen": None}
        if with_times:
            if counts["geordnet"] <= 2_000_000:
                row["sek_geordnet"] = timed(lambda: solve_ordered(k, n), 3)
            row["sek_multimengen"] = timed(lambda: T.solve_multiset(k, n), 2)
        rows.append(row)
    return rows


def make_zeiten() -> None:
    write_json("nim_zeiten.json", {
        "hinweis": "Zahlen der Zustände exakt; Sekunden sind eine Größenordnung dieses Rechners (Python, ein Prozess, belastet), kein Befund und nie in einem Test.",
        "rechner": platform.platform() + ", Python " + platform.python_version(),
        "rows": zeiten_rows(True),
    })


# ---------------------------------------------------------------- Münzen n = 17 bis 20
def muenzen_row(n: int) -> dict:
    row = {"n": n, "belegungen": 2 ** n, "p": {}, "abweichungen": {}}
    for game in K.GAMES:
        win = K.solve_coins(game, n)
        row["p"][game] = K.p_count(win)
        row["abweichungen"][game] = {table: K.deviations(win, n, table) for table in K.TABLES}
        if game == "zwei":
            row["zwei_gesetz_gilt"] = all((not win[m]) == K.zwei_law_p(m) for m in range(1 << n))
    return row


def make_muenzen() -> None:
    write_json("muenzen_17_20.json", {"hinweis": "Alle 2^n Belegungen aus der Rückwärtsinduktion; Abweichungen der Vorhersage je Spiel und Wertetabelle.", "rows": [muenzen_row(n) for n in MUENZ_N]})


# ---------------------------------------------------------------- Netz: Stichproben und Training
def sample_split(k: int, bits: int, n_tr_p: int, n_tr_n: int, n_te_p: int, n_te_n: int, rng):
    """Trainings- und Teststellungen, die sich nicht überschneiden, mit vorgegebener Zahl je Klasse (P: Nim-Summe 0). Rückgabe: Train, Test, tatsächliche Zahlen."""
    size = 1 << bits
    space = size ** k
    if space <= 3_000_000:
        positions = N.all_positions(k, size)
        is_p = np.bitwise_xor.reduce(positions, axis=1) == 0
        p_idx, n_idx = np.flatnonzero(is_p), np.flatnonzero(~is_p)
        p_idx = p_idx[np.argsort(N.u64_block(rng, len(p_idx)), kind="stable")]
        n_idx = n_idx[np.argsort(N.u64_block(rng, len(n_idx)), kind="stable")]

        def cap(n_tr, n_te, stock):
            if n_tr + n_te > stock:
                f = stock / (n_tr + n_te)
                n_tr, n_te = int(n_tr * f), int(n_te * f)
            return n_tr, n_te

        n_tr_p, n_te_p = cap(n_tr_p, n_te_p, len(p_idx))
        n_tr_n, n_te_n = cap(n_tr_n, n_te_n, len(n_idx))
        train = positions[np.concatenate([p_idx[:n_tr_p], n_idx[:n_tr_n]])]
        test = positions[np.concatenate([p_idx[n_tr_p:n_tr_p + n_te_p], n_idx[n_tr_n:n_tr_n + n_te_n]])]
        return train, test, (n_tr_p, n_tr_n, n_te_p, n_te_n)

    powers = size ** np.arange(k, dtype=np.int64)

    def draw(want_p: bool, count: int) -> np.ndarray:
        codes = np.empty(0, dtype=np.int64)
        while len(codes) < count:
            heaps = N.below_block(rng, (2 * count + 16) * k, size).reshape(-1, k)
            if want_p:
                heaps[:, -1] = np.bitwise_xor.reduce(heaps[:, :-1], axis=1)
            else:
                heaps = heaps[np.bitwise_xor.reduce(heaps, axis=1) != 0]
            codes = np.unique(np.concatenate([codes, (heaps * powers).sum(axis=1)]))
        return codes[np.argsort(N.u64_block(rng, len(codes)), kind="stable")][:count]

    codes_p, codes_n = draw(True, n_tr_p + n_te_p), draw(False, n_tr_n + n_te_n)
    train_codes = np.concatenate([codes_p[:n_tr_p], codes_n[:n_tr_n]])
    test_codes = np.concatenate([codes_p[n_tr_p:], codes_n[n_tr_n:]])
    assert len(np.intersect1d(train_codes, test_codes)) == 0

    def decode(codes):
        return (codes[:, None] // powers) % size

    return decode(train_codes), decode(test_codes), (n_tr_p, n_tr_n, n_te_p, n_te_n)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def forward(params, x):
    w1, b1, w2, b2 = params
    hidden = np.tanh(x @ w1 + b1)
    return hidden, sigmoid(hidden @ w2 + b2).ravel()


def gradients(params, x, y):
    """Rückwärtsschritt der tanh-Schicht mit Sigmoid-Ausgang und Kreuzentropie (Mittel über die Zeilen)."""
    w1, b1, w2, b2 = params
    hidden, p = forward(params, x)
    g = (p - y) / len(y)
    g_w2 = hidden.T @ g[:, None]
    g_b2 = np.array([g.sum()])
    g_hidden = g[:, None] @ w2.T * (1 - hidden * hidden)
    return [x.T @ g_hidden, g_hidden.sum(0), g_w2, g_b2]


def loss(params, x, y):
    p = np.clip(forward(params, x)[1], 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def init_params(d: int, hidden: int, rng):
    w1 = np.array([rng.normal() for _ in range(d * hidden)]).reshape(d, hidden) / np.sqrt(d)
    w2 = np.array([rng.normal() for _ in range(hidden)]).reshape(hidden, 1) / np.sqrt(hidden)
    return [w1, np.zeros(hidden), w2, np.zeros(1)]


def train(x, y, hidden: int, steps: int, batch, lr: float, rng):
    """Adam (Beta 0,9 und 0,999) mit Minibatch (Indizes aus SplitMix64) oder Vollbatch (batch=None)."""
    params = init_params(x.shape[1], hidden, rng)
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]
    count = len(y)
    for t in range(1, steps + 1):
        if batch is None or batch >= count:
            xb, yb = x, y
        else:
            idx = N.below_block(rng, batch, count)
            xb, yb = x[idx], y[idx]
        for q, g in enumerate(gradients(params, xb, yb)):
            mom[q] = 0.9 * mom[q] + 0.1 * g
            vel[q] = 0.999 * vel[q] + 0.001 * g * g
            params[q] -= lr * (mom[q] / (1 - 0.9 ** t)) / (np.sqrt(vel[q] / (1 - 0.999 ** t)) + 1e-8)
    return params


def accuracy(params, x, y) -> float:
    return float(((forward(params, x)[1] > 0.5) == (y == 1)).mean())


def net_run(k: int, seed: int, kod: str, setup: str) -> dict:
    cfg = dict(BASIS)
    if setup == "vollbatch":
        cfg.update(VOLL)
    rng = SplitMix64(1000 + seed)
    n_p = int(round(cfg["n_train"] * cfg["p_share"]))
    train_pos, test_pos, (a, b, c, d) = sample_split(k, cfg["bits"], n_p, cfg["n_train"] - n_p, cfg["n_test"] // 2, cfg["n_test"] - cfg["n_test"] // 2, rng)
    assert not (set(map(tuple, train_pos.tolist())) & set(map(tuple, test_pos.tolist())))
    y_train = (np.bitwise_xor.reduce(train_pos, axis=1) == 0).astype(float)
    y_test = (np.bitwise_xor.reduce(test_pos, axis=1) == 0).astype(float)
    x_train, x_test = N.encode(train_pos, kod), N.encode(test_pos, kod)
    start = time.perf_counter()
    params = train(x_train, y_train, cfg["hidden"], cfg["steps"], cfg["batch"], cfg["lr"], rng)
    seconds = time.perf_counter() - start
    recall_p = accuracy(params, x_test[y_test == 1], y_test[y_test == 1])
    recall_n = accuracy(params, x_test[y_test == 0], y_test[y_test == 0])
    return {"test": 0.5 * (recall_p + recall_n), "train": accuracy(params, x_train, y_train), "n_train": len(y_train), "n_test": len(y_test), "sekunden": seconds}


def netz_jobs():
    for k in NETZ_KS:
        yield ("minibatch", "binaer", k)
    for kod in ("dezimal", "onehot"):
        for k in NETZ_KOD_KS:
            yield ("minibatch", kod, k)
    for k in (5, 8):
        yield ("vollbatch", "binaer", k)


def make_netz(partial: Path, seeds=NETZ_SEEDS, jobs=None) -> list[dict]:
    done = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[(row["setup"], row["kod"], row["k"])] = row
    rows = []
    for setup, kod, k in (jobs if jobs is not None else netz_jobs()):
        if (setup, kod, k) in done:
            rows.append(done[(setup, kod, k)])
            continue
        runs = []
        for seed in seeds:
            runs.append(net_run(k, seed, kod, setup))
            print(f"{setup} {kod} k={k} seed={seed}: test {runs[-1]['test']:.3f} train {runs[-1]['train']:.3f} ({runs[-1]['sekunden']:.0f} s)", flush=True)
        row = {"setup": setup, "kod": kod, "k": k, "seeds": list(seeds), "test": [round(r["test"], 4) for r in runs], "train": [round(r["train"], 4) for r in runs],
               "n_train": runs[0]["n_train"], "n_test": runs[0]["n_test"], "max_sekunden": round(max(r["sekunden"] for r in runs), 1)}
        rows.append(row)
        with partial.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def write_netz(rows: list[dict]) -> None:
    write_json("netz_tabelle.json", {
        "aufbau": {**BASIS, "vollbatch": VOLL, "kodierung_standard": "binaer", "seeds": list(NETZ_SEEDS), "numpy": np.__version__, "rechner": platform.platform(),
                   "wahrheit": "P genau bei Nim-Summe 0; mit der Rückwärtsinduktion für Haufen bis 7 bei k = 2 bis 12 bestätigt (tests/test_oracle_nim.py)"},
        "rows": rows,
    })


# ---------------------------------------------------------------- Prüfung
def check(netz: bool) -> int:
    errors = 0

    def report(ok, text):
        nonlocal errors
        print(("ok     " if ok else "FEHLER ") + text)
        errors += 0 if ok else 1

    report(read_json("nim_raster.json")["rows"] == raster_rows(), "Raster P-Anteil neu gerechnet")
    frozen = read_json("nim_zeiten.json")["rows"]
    report([{k: v for k, v in r.items() if not k.startswith("sek")} for r in frozen] == [{k: v for k, v in r.items() if not k.startswith("sek")} for r in zeiten_rows(False)],
           "Zustandszahlen der Zeiten-Tabelle (Sekunden werden nicht verglichen)")
    report(read_json("muenzen_17_20.json")["rows"] == [muenzen_row(n) for n in MUENZ_N], "Münzen n = 17 bis 20 neu gerechnet")
    if netz:
        table = read_json("netz_tabelle.json")["rows"]
        for setup, kod, k in ((s, c, k) for (s, c, k) in netz_jobs() if (c, k) in (("binaer", 3), ("binaer", 5), ("binaer", 10))):
            row = next(r for r in table if (r["setup"], r["kod"], r["k"]) == (setup, kod, k))
            new = [net_run(k, seed, kod, setup)["test"] for seed in row["seeds"][:2]]
            median_old, median_new = float(np.median(row["test"])), float(np.median(new))
            report(abs(median_old - median_new) <= 0.1, f"Netz {kod} k={k}: Test-Median frozen {median_old:.3f}, neu (2 Zufalls-Seeds) {median_new:.3f} (Band 0,1)")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--make", choices=["raster", "zeiten", "muenzen", "netz", "all"])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--netz", action="store_true", help="mit --check: Netz teilweise neu trainieren")
    parser.add_argument("--partial", default=str(Path(tempfile.gettempdir()) / "nim_netz_zwischen.jsonl"), help="Zwischenstand des Netz-Trainings (eine Zeile je Zelle, wird fortgesetzt)")
    args = parser.parse_args()
    if args.check:
        return 1 if check(args.netz) else 0
    if args.make in ("raster", "all"):
        make_raster()
    if args.make in ("zeiten", "all"):
        make_zeiten()
    if args.make in ("muenzen", "all"):
        make_muenzen()
    if args.make in ("netz", "all"):
        write_netz(make_netz(Path(args.partial)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
