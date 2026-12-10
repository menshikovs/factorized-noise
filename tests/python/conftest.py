"""Shared fixtures: the pure-Python reference and the golden vectors."""

import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference"))

GOLDEN_PATH = ROOT / "crates" / "factorized-noise" / "tests" / "data" / "golden_v2.json"


def bits_to_float(text):
    return struct.unpack("<d", struct.pack("<Q", int(text, 16)))[0]


def float_to_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


@pytest.fixture(scope="session")
def golden():
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
