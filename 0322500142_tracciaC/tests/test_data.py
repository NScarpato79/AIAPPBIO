"""Verifica hash e gestione non distruttiva di un download non valido."""

import hashlib
from pathlib import Path

import pytest

from icu_course import data


# Confronta le impronte delle tabelle locali con quelle pubblicate per il demo.
def test_demo_hashes_match():
    root = Path(__file__).resolve().parents[1] / "data/mimic-iv-demo-2.2"
    data.verify_demo_data(root)


# Verifica che un download corrotto preservi il file esistente e rimuova il temporaneo.
def test_failed_download_preserves_previous_file(tmp_path, monkeypatch):
    old = tmp_path / "file.csv"
    old.write_bytes(b"previous")
    monkeypatch.setattr(data, "DEMO_FILES", {"file.csv": hashlib.sha256(b"valid").hexdigest()})
    monkeypatch.setattr(data, "urlretrieve", lambda url, target: Path(target).write_bytes(b"bad"))
    with pytest.raises(ValueError, match="SHA-256"):
        data.ensure_demo_data(tmp_path)
    assert old.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [old]
