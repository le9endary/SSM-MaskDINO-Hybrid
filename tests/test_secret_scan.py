"""Refuse personal paths, Modal secrets, and compiled CUDA leftovers."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    "docs",
}
SKIP_FILES = {Path(__file__).name}
FORBIDDEN = (
    "/Users/" + "ali.akram",
    "/media/" + "abark",
    "debug-" + "c79066",
    "MODAL_" + "TOKEN",
    "BEGIN OPENSSH PRIVATE KEY",
    "/root/" + "DI-MaskDINO",
)


def test_no_forbidden_strings_in_source():
    hits = []
    for path in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.name in SKIP_FILES:
            continue
        if path.suffix in {".png", ".jpg", ".pdf", ".so", ".pth", ".pkl"}:
            continue
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for token in FORBIDDEN:
            if token in text:
                hits.append(f"{path.relative_to(ROOT)}: {token}")
    assert hits == [], "forbidden strings:\n" + "\n".join(hits)


def test_no_ops_build_dir():
    assert not list(ROOT.glob("**/ops/build"))
