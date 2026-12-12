"""Small file helpers that are safe while another process is reading the same file."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


def _patiently(action):
    """Windows refuses to open or replace a file for a moment while another process is replacing or reading it."""
    for attempt in range(40):
        try:
            return action()
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.025)


def replace(temp: Path, target: Path) -> None:
    """Swap in a finished file. It is forced onto the disk first, or a power cut could leave the new file full of zeros."""
    with temp.open("rb+") as f:
        os.fsync(f.fileno())
    _patiently(lambda: os.replace(temp, target))


def write_json(path: Path, data) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    replace(temp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(_patiently(lambda: path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return default


def sha256(path: Path) -> str:
    """The fingerprint of a file, or of everything in a folder."""
    if path.is_dir():
        whole = hashlib.sha256()
        for file in sorted(p for p in path.rglob("*") if p.is_file()):
            whole.update(f"{file.relative_to(path).as_posix()}:{sha256(file)}\n".encode())
        return whole.hexdigest()
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
