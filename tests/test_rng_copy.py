"""nim_rng.py ist eine Kopie der Vorlage tools/templates/rng_splitmix64_exact.py des Website-Repos: Quelltext unverändert (gespeicherter Hash) und bitgleiche Ausgaben."""

import hashlib
from pathlib import Path

import pytest

import nim_rng

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
SHA256_OF_TEMPLATE = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def _normalised(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def test_quelltext_der_kopie_hat_den_gespeicherten_hash():
    assert hashlib.sha256(_normalised(ROOT / "nim_rng.py")).hexdigest() == SHA256_OF_TEMPLATE


def test_kopie_gleicht_der_vorlage_falls_sie_vorhanden_ist():
    if not TEMPLATE.is_file():
        pytest.skip("Vorlage nicht vorhanden (Demo allein ausgecheckt)")
    assert _normalised(ROOT / "nim_rng.py") == _normalised(TEMPLATE)


def test_bekannte_ausgaben_der_kopie():
    r = nim_rng.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
    r = nim_rng.SplitMix64(42)
    assert [r.random().hex() for _ in range(2)] == ["0x1.7bae644c5fd6dp-1", "0x1.477f199d93378p-3"]
    assert nim_rng.SplitMix64(42).normal() == 0.4147197504315306
