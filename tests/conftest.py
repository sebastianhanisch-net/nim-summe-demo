"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nim_truth as T  # noqa: E402


@pytest.fixture(scope="session")
def truth_2_3():
    """Zwei Haufen, Größe 0 bis 3: 10 Multimengen; P genau auf der Diagonale (von Hand ausgezählt)."""
    return T.solve_multiset(2, 3)


@pytest.fixture(scope="session")
def truth_3_7():
    """Drei Haufen, Größe 0 bis 7: 120 Multimengen, 512 geordnete Stellungen, davon 64 P."""
    return T.solve_multiset(3, 7)
