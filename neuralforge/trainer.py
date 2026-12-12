"""Trains any Recipe. This is the one training loop in the project."""
from __future__ import annotations

import itertools
import json
import math
import pickle
import time
from pathlib import Path

import torch

from .files import read_json, replace, sha256, write_json
from .recipe import Recipe, Settings, Stage
from .seeding import random_state, restore_random, same_answer_every_time, seed_everything
from .watch import Watcher

LOG_EVERY_SECONDS = 0.3


class Stopped(Exception):
    """The user asked the run to stop. It can be resumed from the last finished epoch."""


class Diverged(Exception):
    """The loss became infinite or not a number."""


class Run:
    """A training run in progress: what a recipe can use, and where everything is recorded.

    Folder layout: run.json (what was asked for), status.json (where it is), metrics.jsonl
    (everything measured), watch.jsonl (pictures of the model at work), checkpoints/<stage>.best.pt
    and <stage>.last.pt.
    """

    def __init__(self, folder: Path, settings: Settings, datasets: dict[str, str] | None = None):
        self.folder = Path(folder)
        self.settings = settings
        wanted = settings.device
        if wanted == "cuda" and not torch.cuda.is_available():
            raise ValueError("Device is set to cuda, but PyTorch cannot see a GPU")
        self.device = torch.device("cuda" if wanted != "cpu" and torch.cuda.is_available() else "cpu")
        self._datasets = datasets or {}
        self._checkpoints = self.folder / "checkpoints"
        self._checkpoints.mkdir(parents=True, exist_ok=True)
        self._metrics = self.folder / "metrics.jsonl"
        self._watch = self.folder / "watch.jsonl"
        self._stop_file = self.folder / "stop"

    def dataset(self, name: str) -> Path:
        """Path of a registered dataset. The file's fingerprint is recorded, and checked on resume."""
        if name not in self._datasets:
            raise ValueError(f"No dataset called {name!r}. Add it on the Data page.")
        path = Path(self._datasets[name])
        if not path.exists():
            raise FileNotFoundError(f"Dataset {name!r} is missing: {path}")
        record = self.folder / "datasets.json"
        known, digest = read_json(record, {}), sha256(path)
        if known.get(name, {}).get("sha256", digest) != digest:
            raise ValueError(f"Dataset {name!r} has changed since this run started, so resuming would mix two datasets. "
                             "Start a new run instead.")
        write_json(record, known | {name: {"path": str(path), "sha256": digest}})
        return path

    def cache(self, name: str) -> Path:
        """A file that any run may reuse, for things that are slow to make and always come out the same."""
        folder = self.folder.parent / "_cache"
        folder.mkdir(exist_ok=True)
        return folder / name

    def log(self, type: str, **fields) -> None:
        with self._metrics.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"type": type, "time": time.time(), **fields}, default=float) + "\n")

    def show(self, pictures: list[dict], *, stage: str = "test", at: float = 0, kept: bool = True) -> None:
        """Record pictures (see pictures.py). Recipes call this in finish() for pictures of the final test."""
        if pictures:
            with self._watch.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"stage": stage, "at": at, "kept": kept, "pictures": pictures}) + "\n")

    def note(self, text: str) -> None:
        """Tell the user something about the data or model, in plain words. Shown next to the hints."""
        self.log("note", text=text)

    def save_json(self, name: str, data) -> None:
        """Keep something next to the run, such as the preprocessing needed to use the model later."""
        write_json(self.folder / f"{name}.json", data)

    def check_stop(self) -> None:
        if self._stop_file.exists():
            raise Stopped

    def checkpoint(self, stage: str, which: str) -> Path:
        return self._checkpoints / f"{stage}.{which}.pt"

    def forget_after(self, stage: str, epoch: int) -> None:
        """Drop what was recorded after the checkpoint we resume from, so nothing is counted twice."""
        def started_over(event: dict) -> bool:
            return event.get("stage") == stage and (epoch == 0 or event.get("at", event.get("epoch", 0)) > epoch)

        for path in (self._metrics, self._watch):
            if not path.exists():
                continue
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip("\0")]  # zeros are left by a power cut
            kept = itertools.takewhile(lambda line: not started_over(json.loads(line)), lines)
            temp = path.with_suffix(".tmp")
            temp.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
            replace(temp, path)


def train(recipe: Recipe, run: Run) -> dict[str, float]:
    """Train every stage, resuming from whatever is already in the run folder. Returns the final numbers."""
    same_answer_every_time()
    stages = recipe.stages(run)
    names: set[str] = set()
    while True:
        # Seeded per stage, so a resumed run that skips finished stages builds later models identically.
        seed_everything(run.settings.seed * 1000 + len(names))
        stage = next(stages, None)
        if stage is None:
            break
        if stage.name in names:
            raise ValueError(f"Two stages are both called {stage.name!r}; stage names must be different")
        names.add(stage.name)
        _train_stage(run, stage)
    seed_everything(run.settings.seed * 1000 + 999)
    with torch.no_grad():
        final = {k: float(v) for k, v in recipe.finish(run).items()}
    run.log("final", metrics=final)
    return final


def _train_stage(run: Run, stage: Stage) -> None:
    s = run.settings
    model = stage.model.to(run.device)
    last, best = run.checkpoint(stage.name, "last"), run.checkpoint(stage.name, "best")
    saved = _load(last)
    if saved and not _load(best):
        saved = None
    if saved and saved["done"]:
        model.load_state_dict(torch.load(best, map_location=run.device)["model"])
        model.eval()
        return

    epochs = stage.epochs or s.epochs
    batches = len(stage.train)
    if batches == 0:
        raise ValueError(f"Stage {stage.name!r} has no training batches")
    optimizer = _optimizer(s, model, stage.learning_rate or s.learning_rate)
    total = epochs * batches
    shape = (lambda i: 0.5 * (1 + math.cos(math.pi * min(i / total, 1)))) if s.schedule == "cosine" else (lambda i: 1.0)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, shape)
    better = (lambda a, b: a < b) if stage.goal == "min" else (lambda a, b: a > b)
    watcher = Watcher(run, stage)  # before any saved weights are loaded, so it knows where the model started

    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        restore_random(saved["random"])
        first, best_value, since_best = saved["epoch"] + 1, saved["best_value"], saved["since_best"]
        run.forget_after(stage.name, saved["epoch"])
    else:
        first, best_value, since_best = 1, math.inf if stage.goal == "min" else -math.inf, 0
        run.forget_after(stage.name, 0)
        if last.exists():
            run.note(f"The computer stopped while stage {stage.name!r} was being saved and damaged its checkpoint, so that stage started again.")
        run.log("stage", stage=stage.name, epochs=epochs, batches=batches, monitor=stage.monitor, goal=stage.goal,
                reference=stage.reference, about=stage.about, parameters=sum(p.numel() for p in model.parameters()), device=str(run.device))
        watcher.look(0)

    for epoch in range(first, epochs + 1):
        started = time.time()
        model.train()
        averages = _train_epoch(run, stage, model, optimizer, schedule, watcher, epoch, batches)
        model.eval()
        with torch.no_grad():
            scores = {k: float(v) for k, v in stage.evaluate().items()}
        if stage.monitor not in scores:
            raise ValueError(f"Stage {stage.name!r} is judged on {stage.monitor!r}, but evaluate() returned {sorted(scores)}")
        value = scores[stage.monitor]
        if not math.isfinite(value):
            _diverged(run, stage, epoch)

        since_best = 0 if better(value, best_value) else since_best + 1
        is_best = not better(best_value, value)  # a tie goes to the later version, which has trained longer
        best_value = value if is_best else best_value
        if is_best:
            _save(best, {"model": model.state_dict(), "epoch": epoch, stage.monitor: value})
        done = epoch == epochs or bool(s.patience and since_best >= s.patience)
        run.log("epoch", stage=stage.name, epoch=epoch, train=averages, val=scores, best=is_best,
                seconds=time.time() - started, stopped_early=done and epoch < epochs)
        _save(last, {"epoch": epoch, "done": done, "best_value": best_value, "since_best": since_best,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                     "random": random_state()})
        if done:
            break

    model.load_state_dict(torch.load(best, map_location=run.device)["model"])
    model.eval()
    watcher.look(epoch, kept=True)


def _train_epoch(run: Run, stage: Stage, model, optimizer, schedule, watcher: Watcher, epoch: int, batches: int) -> dict[str, float]:
    parameters = [p for p in model.parameters() if p.requires_grad]
    limit = run.settings.grad_clip or math.inf
    totals: dict[str, float] = {}
    pending: list[dict[str, torch.Tensor]] = []
    logged = time.time()

    for i, batch in enumerate(stage.train, 1):
        values = stage.loss(batch)
        optimizer.zero_grad(set_to_none=True)
        values["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, limit)
        rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        schedule.step()
        pending.append({k: torch.as_tensor(v, device=run.device).detach() for k, v in values.items()}
                       | {"gradient_norm": norm.detach(), "clipped": (norm > limit).float()})

        # Reading numbers back from the GPU makes it wait, so do it a few times a second, not every batch.
        if i == batches or time.time() - logged > LOG_EVERY_SECONDS:
            recent = {k: torch.stack([p[k] for p in pending]).double().sum().item() for k in pending[0]}
            if not math.isfinite(recent["loss"]):
                _diverged(run, stage, epoch)
            for k, v in recent.items():
                totals[k] = totals.get(k, 0.0) + v
            run.log("step", stage=stage.name, epoch=epoch, at=epoch - 1 + i / batches, learning_rate=rate,
                    loss=recent["loss"] / len(pending), gradient_norm=recent["gradient_norm"] / len(pending))
            pending, logged = [], time.time()
            watcher.look_if_due(epoch - 1 + i / batches)
            run.check_stop()
    return {k: v / batches for k, v in totals.items()}


def _diverged(run: Run, stage: Stage, epoch: int):
    run.log("diverged", stage=stage.name, epoch=epoch)
    raise Diverged(f"The loss stopped being a number in epoch {epoch} of stage {stage.name!r}")


def _optimizer(s: Settings, model, rate: float):
    if s.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9, weight_decay=s.weight_decay)
    kind = torch.optim.AdamW if s.optimizer == "adamw" else torch.optim.Adam
    return kind(model.parameters(), lr=rate, weight_decay=s.weight_decay)


def _load(path: Path) -> dict | None:
    """A checkpoint, or None if there is none or it can't be read."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, KeyError, EOFError, pickle.UnpicklingError):
        return None


def _save(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    replace(temp, path)
