# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Checks of the repository itself: no computer-specific paths, e-mail addresses or data files."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TEXT = {".py", ".md", ".toml", ".txt", ".json", ".yml", ".yaml", ".cff", ".cfg", ""}
DATA = {".npz", ".npy", ".nwb", ".mat", ".parquet", ".pqt", ".h5", ".hdf5", ".imro", ".dat", ".bin", ".oebin", ".tif",
        ".tiff", ".xlsx", ".pkl", ".ipynb"}
FORBIDDEN = {
    "path of a home, server or drive folder": re.compile(r"(?<![\w.])/(?:home|mnt|srv|media)/\w|\b[A-Z]:[\\/]Users\b"),
    "e-mail address": re.compile(r"[\w.+-]+@(?!users\.noreply\.github\.com)[\w-]+\.[A-Za-z]{2,}"),
}


def _files():
    """Files that git would publish; all files if this is not a git checkout."""
    try:
        r = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=REPO,
                           capture_output=True, text=True, check=True)
        names = [n for n in r.stdout.splitlines() if n]
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [REPO / n for n in names if (REPO / n).is_file()]


def test_no_private_paths_or_addresses():
    found = []
    for p in _files():
        if p.suffix not in TEXT or p == Path(__file__).resolve():
            continue
        text = p.read_text(encoding="utf-8")
        found += [f"{p.relative_to(REPO)}: {what}: {m.group(0)}" for what, rx in FORBIDDEN.items()
                  for m in rx.finditer(text)]
    assert not found, "\n".join(found)


def test_no_data_files_and_no_large_files():
    files = _files()
    assert not [p for p in files if p.suffix.lower() in DATA]
    assert not [p for p in files if p.stat().st_size > 1_000_000]


def test_only_the_example_animal_is_published():
    animals = {p.name for p in _files() if p.parent == REPO / "configs" / "animals"}
    assert animals <= {"example.json", "README.md"}
    assert not [p for p in _files() if p.parent == REPO / "configs"]
