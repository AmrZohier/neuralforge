import os
from pathlib import Path

def get_app_dir() -> Path:
    # Use standard app dirs depending on OS
    if os.name == 'nt':
        base = os.environ.get('APPDATA', os.path.expanduser('~'))
    else:
        base = os.path.expanduser('~/.config')
    
    app_dir = Path(base) / "NeuralForge"
    app_dir.mkdir(parents=True, exist_ok=True)
    return app_dir

def _ensure_subdir(name: str) -> Path:
    p = get_app_dir() / name
    p.mkdir(parents=True, exist_ok=True)
    return p

def get_db_path() -> Path:
    return _ensure_subdir("db") / "data.db"

def get_datasets_dir() -> Path:
    return _ensure_subdir("datasets")

def get_checkpoints_dir() -> Path:
    return _ensure_subdir("checkpoints")

def get_exports_dir() -> Path:
    return _ensure_subdir("exports")
