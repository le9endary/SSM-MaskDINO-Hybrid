"""DATA_ROOT resolution."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from repo_paths import data_root, repo_root, require_exists


def test_default_data_root_is_repo_data(monkeypatch):
    monkeypatch.delenv("DATA_ROOT", raising=False)
    assert data_root() == (repo_root() / "data").resolve()
    assert repo_root() == ROOT.resolve()


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert data_root() == tmp_path.resolve()


def test_require_exists_message(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(FileNotFoundError, match="DATA_ROOT"):
        require_exists(missing, "PanNuke train JSON")
