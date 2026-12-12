"""Reads what a run has measured so far, in a form that charts and hints can use."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class StageHistory:
    name: str
    epochs: int
    monitor: str
    goal: str
    reference: dict[str, float]
    parameters: int
    device: str
    steps: list[dict] = field(default_factory=list)
    finished: list[dict] = field(default_factory=list)  # one entry per finished epoch
    diverged: bool = False

    def series(self, part: str, metric: str) -> list[float]:
        """One metric over the finished epochs. part is "train" or "val"."""
        return [e[part][metric] for e in self.finished if metric in e[part]]

    @property
    def best(self) -> dict | None:
        return next((e for e in reversed(self.finished) if e["best"]), None)

    @property
    def progress(self) -> float:
        """Position in epochs, such as 3.4."""
        return self.steps[-1]["at"] if self.steps else float(len(self.finished))

    @property
    def over(self) -> bool:
        return bool(self.finished) and (len(self.finished) >= self.epochs or self.finished[-1]["stopped_early"])


class History:
    def __init__(self, folder: Path):
        self._path = Path(folder) / "metrics.jsonl"
        self.stages: list[StageHistory] = []
        self.final: dict[str, float] | None = None
        self.notes: list[str] = []
        self._size, self._file_id = 0, None
        self.refresh()

    def refresh(self) -> bool:
        """Read anything new. Returns True if there was something."""
        try:
            file = self._path.stat()
        except FileNotFoundError:
            return False
        if file.st_ino != self._file_id:  # first look, or a resume replaced the file with a trimmed one
            self.stages, self.final, self.notes, self._size = [], None, [], 0
            self._file_id = file.st_ino
        if file.st_size == self._size:
            return False
        with self._path.open("rb") as f:
            f.seek(self._size)
            new = f.read()
        new = new[:new.rfind(b"\n") + 1]  # the last line may still be half written
        self._size += len(new)
        for line in new.splitlines():
            self._add(json.loads(line))
        return bool(new)

    def _add(self, event: dict) -> None:
        match event["type"]:
            case "note":
                if event["text"] not in self.notes:  # a resumed run prepares its data, and says this, again
                    self.notes.append(event["text"])
            case "stage":
                self.stages.append(StageHistory(event["stage"], event["epochs"], event["monitor"], event["goal"],
                                                event["reference"], event["parameters"], event["device"]))
            case "step":
                self.stages[-1].steps.append(event)
            case "epoch":
                self.stages[-1].finished.append(event)
            case "diverged":
                self.stages[-1].diverged = True
            case "final":
                self.final = event["metrics"]
