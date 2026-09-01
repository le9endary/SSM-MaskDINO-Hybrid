"""Static release checks for documented files and YAML inheritance."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_all_medical_config_bases_exist():
    missing = []
    for package in ("MaskDINO", "DI-MaskDINO"):
        for path in (ROOT / package / "configs" / "medical").rglob("*.yaml"):
            config = yaml.safe_load(path.read_text()) or {}
            bases = config.get("_BASE_", [])
            if isinstance(bases, str):
                bases = [bases]
            for base in bases:
                if not (path.parent / base).resolve().is_file():
                    missing.append(f"{path.relative_to(ROOT)} -> {base}")
    assert not missing, "missing config bases:\n" + "\n".join(missing)


def test_readme_python_and_shell_paths_exist():
    text = (ROOT / "README.md").read_text()
    candidates = set(re.findall(r"^(?:python|sh)\s+([^\s\\]+)", text, re.MULTILINE))
    missing = []
    for item in sorted(candidates):
        if item.startswith("-"):
            continue
        if (ROOT / item).is_file():
            continue
        if item == "make.sh" and list(ROOT.glob("**/ops/make.sh")):
            continue
        missing.append(item)
    assert not missing, "README references missing commands: " + ", ".join(missing)


def test_documented_result_configs_exist():
    text = (ROOT / "docs" / "CONFIGS.md").read_text()
    explicit = re.findall(r"`((?:MaskDINO|DI-MaskDINO)/configs/[^`]+\.yaml)`", text)
    explicit = [item for item in explicit if not any(char in item for char in "*{")]
    missing = [item for item in explicit if not (ROOT / item).is_file()]
    assert not missing, "CONFIGS.md references missing files: " + ", ".join(missing)
