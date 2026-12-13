"""Aufbau von app.py und der Module: modul_frisch vor und nach den Hilfsimporten, keine Imports aus anderen Demos, kein hash() als Zufalls-Seed, kein server.port."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_app_ruft_modul_frisch_vor_und_nach_den_hilfsimporten():
    app = ROOT / "app.py"
    importe, aufrufe = [], []
    for k in ast.parse(app.read_bytes()).body:
        if isinstance(k, ast.Expr) and ast.unparse(k.value) == "modul_frisch.aktualisieren(__file__)":
            aufrufe.append(k.lineno)
        elif isinstance(k, (ast.Import, ast.ImportFrom)):
            namen = [a.name for a in k.names] if isinstance(k, ast.Import) else [k.module]
            if any(n != "modul_frisch" and (app.parent / f"{n}.py").is_file() for n in namen):
                importe.append((k.lineno, k.end_lineno))
    assert importe and aufrufe and min(aufrufe) < importe[0][0] and max(aufrufe) > importe[-1][1]


def test_keine_importe_aus_anderen_demos_der_linie_und_aus_der_vormessung():
    verboten = re.compile(r"^\s*(?:from|import)\s+(?:grundy|gru_|okt_|wyt_|mis_|ptz_|vormessung|handbeispiele)", re.MULTILINE)
    for path in list(ROOT.glob("*.py")) + list((ROOT / "tests").glob("*.py")) + list((ROOT / "tools").glob("*.py")):
        assert not verboten.search(path.read_text(encoding="utf-8")), path.name


def test_kein_hash_als_zufalls_seed_und_kein_server_port():
    for path in ROOT.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aufrufe = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash"]
        assert not aufrufe, path.name
    assert "port" not in (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8").lower()


def test_die_app_trainiert_nie():
    """Das Training steht nur im Erzeugerskript: kein Modul der App importiert tools/ oder ruft ein Trainingsverfahren auf."""
    for path in ROOT.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        importiert = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        funktionen = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert "nim_make_tables" not in importiert and not {"train", "training", "train_network"} & funktionen, path.name


def test_alle_eingefrorenen_dateien_sind_in_den_konstanten_benannt_und_vorhanden():
    import nim_constants as C

    for name, relative in C.DATA_FILES.items():
        assert (ROOT / relative).is_file(), name
    assert sorted(p.name for p in (ROOT / "data").glob("*.json")) == sorted(Path(r).name for r in C.DATA_FILES.values())
