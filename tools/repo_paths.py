"""Portable data and repository paths.

Set DATA_ROOT to the directory that contains pannuke/, consep/, busi/, and
cellnuclei/. If DATA_ROOT is unset, <repo>/data is used.
"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def data_root() -> Path:
    env = os.environ.get("DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (repo_root() / "data").resolve()


def require_exists(path: Path | str, what: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"{what} not found: {resolved}\n"
            "Set DATA_ROOT to your datasets directory. See README.md."
        )
    return resolved
