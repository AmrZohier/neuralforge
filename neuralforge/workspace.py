"""Everything kept on disk: registered datasets, runs, and the processes training them."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import psutil

from .files import read_json, write_json
from .recipe import PROJECT

ACTIVE = ("starting", "running")


class RunRecord:
    """A run as seen from outside the process that trains it."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.id = folder.name
        self.info: dict = read_json(folder / "run.json")
        if self.info["recipe"] == "table":  # runs from before there was a choice of models
            self.info["settings"] = {"model": "mlp"} | self.info["settings"]

    @property
    def name(self) -> str:
        return self.info["name"]

    @property
    def status(self) -> dict:
        """state is one of: queued, starting, running, stopped, finished, failed."""
        status = read_json(self.folder / "status.json", {"state": "queued"})
        if status["state"] in ACTIVE and not _alive(status.get("pid"), status.get("pid_started")):
            # The worker may have written its last word between our two looks.
            status = read_json(self.folder / "status.json", {"state": "queued"})
            if status["state"] in ACTIVE:
                return status | {"state": "failed", "error": "The training process ended unexpectedly. "
                                 "Resume continues from the last finished epoch; console.log has the details."}
        return status


class Workspace:
    def __init__(self, root: Path = PROJECT / "workspace"):
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._datasets_file = self.root / "datasets.json"

    # ---- datasets
    @property
    def datasets(self) -> dict[str, str]:
        return read_json(self._datasets_file, {})

    def datasets_of(self, kind: str) -> list[str]:
        """The names of the tables ("dataset") or of the folders of images ("images")."""
        return [name for name, path in self.datasets.items() if Path(path).is_dir() == (kind == "images")]

    def add_dataset(self, path: Path, name: str = "") -> str:
        path = Path(path).resolve()
        name = name or path.stem
        known = self.datasets
        if known.get(name, str(path)) != str(path):
            raise ValueError(f"There is already a dataset called {name!r}")
        write_json(self._datasets_file, known | {name: str(path)})
        return name

    def remove_dataset(self, name: str) -> None:
        """Forget a dataset. The file itself is left alone."""
        write_json(self._datasets_file, {k: v for k, v in self.datasets.items() if k != name})

    # ---- runs
    def runs(self) -> list[RunRecord]:
        """Newest first."""
        found = [RunRecord(p) for p in self.runs_dir.iterdir() if (p / "run.json").exists()]
        return sorted(found, key=lambda r: (r.info["created"], r.id), reverse=True)

    def create_run(self, recipe: str, settings: dict, name: str = "", parent: str = "",
                   repeats: int = 1) -> RunRecord:
        """Put a run in the queue. `parent` is the run it was copied or adjusted from; `repeats` is how many runs share
        these settings with different seeds."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = f"{stamp}-{re.sub(r'[^A-Za-z0-9_-]+', '-', name or recipe).strip('-') or recipe}"
        folder, n = self.runs_dir / base, 2
        while folder.exists():
            folder, n = self.runs_dir / f"{base}-{n}", n + 1
        folder.mkdir()
        write_json(folder / "status.json", {"state": "queued"})
        write_json(folder / "run.json", {"name": name or recipe, "recipe": recipe, "settings": settings,
                                         "datasets": self.datasets, "parent": parent, "repeats": repeats, "created": time.time()})
        return RunRecord(folder)

    def create_seeds(self, recipe: str, settings: dict, seeds: Iterable[int], name: str, parent: str = "", already: int = 0) -> list[RunRecord]:
        """Queue the same settings once per seed. `already` is how many other seeds of it exist."""
        seeds = list(seeds)
        total = already + len(seeds)
        return [self.create_run(recipe, settings | {"seed": seed}, name if total == 1 else f"{name}, seed {seed}", parent, total) for seed in seeds]

    def start(self, run: RunRecord) -> None:
        """Train a run in its own process, continuing from its last checkpoint if it has one."""
        if run.status["state"] in ACTIVE:
            raise ValueError(f"{run.name} is already running")
        (run.folder / "stop").unlink(missing_ok=True)
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        with (run.folder / "console.log").open("ab") as console:
            process = subprocess.Popen([console_python(), "-m", "neuralforge.worker", str(run.folder)], cwd=PROJECT,
                                       stdin=subprocess.DEVNULL, stdout=console, stderr=subprocess.STDOUT, creationflags=flags)
        # Covers the moment before the worker writes its own first status.
        write_json(run.folder / "status.json", {"state": "starting", "pid": process.pid, "pid_started": _started(process.pid)})

    def requeue(self, run: RunRecord) -> None:
        """Queue a stopped or failed run again. It continues from its last checkpoint."""
        if run.status["state"] in ACTIVE:
            raise ValueError(f"{run.name} is already running")
        write_json(run.folder / "status.json", {"state": "queued"})

    def stop(self, run: RunRecord) -> None:
        """Ask a run to stop, or take it out of the queue."""
        if run.status["state"] == "queued":
            write_json(run.folder / "status.json", {"state": "stopped"})
        else:
            (run.folder / "stop").touch()

    def start_next(self) -> RunRecord | None:
        """Start the oldest queued run if nothing is training. One at a time, so runs don't fight over the GPU."""
        runs = self.runs()
        states = {r.id: r.status["state"] for r in runs}
        if any(s in ACTIVE for s in states.values()):
            return None
        for run in reversed(runs):
            if states[run.id] == "queued":
                self.start(run)
                return run
        return None


def console_python() -> str:
    """The app runs under pythonw.exe, which has no output at all; workers need python.exe."""
    exe = Path(sys.executable)
    return str(exe.with_name("python.exe")) if exe.name.lower() == "pythonw.exe" else str(exe)


def _started(pid: int) -> float | None:
    try:
        return psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:
        return None


def _alive(pid: int | None, started: float | None) -> bool:
    """Compares the start time too, because Windows reuses process ids."""
    return pid is not None and started is not None and _started(pid) == started
