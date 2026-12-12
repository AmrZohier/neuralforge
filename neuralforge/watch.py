"""Records what a model is doing while it trains, without changing the training."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch

from .pictures import bars
from .seeding import random_state, restore_random

if TYPE_CHECKING:
    from .recipe import Stage
    from .trainer import Run

MAX_LAYERS = 12
MAX_REMEMBERED = 100_000_000  # parameters; beyond this a second copy of the model costs too much memory


class Watcher:
    """Looks often at first, when a model changes fastest, and less and less often later, so a run of any length gets
    one or two hundred pictures. It never spends more than about 4% of the training time."""

    def __init__(self, run: "Run", stage: "Stage"):
        self._run, self._stage = run, stage
        self._layers = _layers(stage.model)
        if sum(p.numel() for p in stage.model.parameters()) > MAX_REMEMBERED:
            self._layers = {}
        self._start = {name: [p.detach().clone() for p in ps] for name, ps in self._layers.items()}
        self._began = self._last = time.time()
        self._wait = 0.0
        self._broken = False

    def look_if_due(self, at: float) -> None:
        if time.time() - self._last >= self._wait:
            self.look(at)

    def look(self, at: float, kept: bool = False) -> None:
        """Take pictures now. `kept` marks the version of the model that was saved as the best one."""
        began = time.time()
        pictures = self._recipe_pictures()
        if self._layers:
            pictures.append(self._movement())
        self._run.show(pictures, stage=self._stage.name, at=at, kept=kept)
        self._last = time.time()
        self._wait = max(1.0, 0.04 * (self._last - self._began), 25 * (self._last - began))

    def _recipe_pictures(self) -> list[dict]:
        if not self._stage.watch or self._broken:
            return []
        model, random = self._stage.model, random_state()
        training = model.training
        model.eval()
        try:
            with torch.no_grad():
                return list(self._stage.watch())
        except Exception as e:  # a mistake in a recipe's pictures must not cost the user their training run
            self._broken = True
            self._run.note(f"The live pictures stopped because of an error in the recipe: {type(e).__name__}: {e}")
            return []
        finally:
            model.train(training)
            restore_random(random)

    def _movement(self) -> dict:
        with torch.no_grad():
            moved = [torch.stack([(p - q).norm() for p, q in zip(now, self._start[name])]).norm()
                     / torch.stack([q.norm() for q in self._start[name]]).norm().clamp(min=1e-8) for name, now in self._layers.items()]
            moved = torch.stack(moved).cpu()
        most = list(self._layers)[int(moved.argmax())]
        return bars("How far each layer has moved", list(self._layers), moved,
                    about="How much the weights of each layer have changed since this stage began. 1 means the change is as big as the "
                          "weights were at the start. Layers that stop moving have settled.",
                    says=f"The layer that has changed most is {most}." if moved.max() > 0 else "Nothing has changed yet.")


def _layers(model: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    """The model's weights by layer, merged into bigger blocks until there are few enough to show."""
    weights = {name.removesuffix(".weight"): p for name, p in model.named_parameters() if p.dim() > 1 and name.endswith(".weight")}
    depth = max((name.count(".") + 1 for name in weights), default=1)
    while True:
        groups: dict[str, list] = {}
        for name, p in weights.items():
            groups.setdefault(".".join(name.split(".")[:depth]), []).append(p)
        if len(groups) <= MAX_LAYERS or depth == 1:
            return dict(list(groups.items())[:MAX_LAYERS])
        depth -= 1
