"""Small file helpers that are safe while another process is reading the same file."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


def replace(temp: Path, target: Path) -> None:
    """os.replace, retried: Windows refuses it for a moment while the app is reading the target."""
    for attempt in range(40):
        try:
            os.replace(temp, target)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.025)


def write_json(path: Path, data) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    replace(temp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
