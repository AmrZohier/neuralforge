"""Learning from examples with known answers, with any model. The recipes for tables, images and time series only say what
their data looks like; the loss, the scores and the pictures are here."""
from __future__ import annotations

import dataclasses
import shutil
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from . import architectures
from .batches import Batches
from .network import Network
from .pictures import Map, actual_vs_predicted, confusion
from .recipe import Recipe, Settings, Stage

WATCHED = 2000  # validation examples in the live pictures
Part = tuple[torch.Tensor, ...]  # what the model reads, then the right answer


@dataclass
class Examples:
    """What a recipe has to know about its data."""

    train: Part
    val: Part
    test: Part
    classes: list[str] | None  # None when the answer is a number
    inputs: type[nn.Module] | object  # called without arguments, makes the module that prepares what the model reads
    preprocessing: dict
    notes: list[str]
    middle: float = 0.0  # of the target, when it is a number
    scale: float = 1.0
    easy_guess: torch.Tensor | None = None  # answers for the validation set that need no model, if there are better ones than the average


def settings_class(base: type[Settings], kind: str, first: str) -> type[Settings]:
    """A recipe's own settings, plus those of every model that reads this kind of data."""
    return dataclasses.make_dataclass(base.__name__, architectures.settings_fields(kind, first), bases=(base,))


class Supervised(Recipe):
    kind = ""  # one of architectures.KINDS
    score_batch: int | None = None  # how many examples to score at once; None is the batch size

    def examples(self, run) -> Examples:
        raise NotImplementedError

    def pictures(self, sample: Part) -> list[dict]:
        """More to watch, for this kind of data."""
        return []

    def final_pictures(self) -> list[dict]:
        return []

    def stages(self, run):
        s, data = run.settings, self.examples(run)
        for note in data.notes:
            run.note(note)
        run.save_json("preprocessing", data.preprocessing)
        self.data, self.classes = data, data.classes
        train, self.val, self.test = (tuple(t.to(run.device) for t in part) for part in (data.train, data.val, data.test))
        self._score_batch = self.score_batch or max(s.batch_size, 256)

        inputs = data.inputs()
        self.model = Network(inputs, architectures.construct(model_of(run, s.model), self.kind, inputs.shape, len(self.classes) if self.classes else 1, s.to_dict()))
        counts = torch.bincount(train[-1], minlength=len(self.classes)).float() if self.classes else None
        weights = counts.sum() / (len(counts) * counts) if self.classes and getattr(s, "class_weights", False) else None

        def loss(batch):
            *x, y = batch
            out = self.answer(*x)
            return {"loss": F.cross_entropy(out, y, weight=weights) if self.classes else F.mse_loss(out[:, 0], y)}

        yield Stage("model", self.model, Batches(train, s.batch_size), loss, lambda: self._score(self.val, "val"),
                    reference=self._trivial_guess(counts), watch=self._watcher())

    def answer(self, *x: torch.Tensor) -> torch.Tensor:
        out, wanted = self.model(*x), (len(x[0]), len(self.classes) if self.classes else 1)
        if not isinstance(out, torch.Tensor) or out.shape != wanted:
            got = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
            raise ValueError(f"The model should answer with a tensor of shape {wanted}, one row per example, but it gave {got}")
        return out

    def finish(self, run):
        run.show([confusion("What it mixes up, on the test set", self._confusion(self.test), self.classes) if self.classes
                  else self._diagonal(self.test, "Real and predicted values, on the test set"), *self.final_pictures()])
        return self._score(self.test, "test", every_class=True)

    # ---- pictures
    def _watcher(self):
        rows = torch.randperm(len(self.val[-1]), generator=torch.Generator().manual_seed(0))[:WATCHED].to(self.val[-1].device)
        sample = tuple(t[rows] for t in self.val)
        seen_as = Map("How it sees the data", sample[-1], self.classes) if self.classes else None

        def watch() -> list[dict]:
            if not self.classes:
                return [self._diagonal(sample, "Real and predicted values"), *self.pictures(sample)]
            features = self._features(tuple(t[:500] for t in sample))
            return [*([seen_as(features)] if features is not None else []), confusion("What it mixes up", self._confusion(sample), self.classes),
                    *self.pictures(sample)]
        return watch

    def _features(self, sample: Part) -> torch.Tensor | None:
        """What the model makes of each example just before its answer: whatever goes into its last linear layer."""
        linear = [m for m in self.model.model.modules() if isinstance(m, nn.Linear)]
        if not linear:
            return None
        seen: list[torch.Tensor] = []
        hook = linear[-1].register_forward_pre_hook(lambda module, x: seen.append(x[0]))
        try:
            self.model(*sample[:-1])
        finally:
            hook.remove()
        return seen[-1].flatten(1) if seen and len(seen[-1]) == len(sample[-1]) else None

    def _diagonal(self, part: Part, title: str) -> dict:
        predicted = self.predict(part)[:, 0]
        error = (predicted - part[-1]).square().mean().sqrt().item() * self.data.scale
        return actual_vs_predicted(title, part[-1] * self.data.scale + self.data.middle, predicted * self.data.scale + self.data.middle,
                                   about="One dot per example: the real value across, the model's answer up. A perfect model puts every dot on "
                                         "the diagonal line.",
                                   says=f"Its answers are typically off by {error:.3g}.")

    # ---- scores
    def predict(self, part: Part) -> torch.Tensor:
        return torch.cat([self.answer(*x) for *x, _ in Batches(part, self._score_batch, shuffle=False)])

    def _confusion(self, part: Part, out: torch.Tensor | None = None) -> torch.Tensor:
        """confusion[i, j]: how many examples of class i the model called class j."""
        n, out = len(self.classes), self.predict(part) if out is None else out
        return torch.bincount(part[-1] * n + out.argmax(1), minlength=n * n).view(n, n).float()

    def _score(self, part: Part, name: str, every_class: bool = False) -> dict[str, float]:
        out, y = self.predict(part), part[-1]
        if not self.classes:
            return self._number_scores(out[:, 0], y, name)
        counts = self._confusion(part, out)
        right, real, claimed = counts.diag(), counts.sum(1), counts.sum(0)
        here = real > 0
        recall = right[here] / real[here]
        scores = {f"{name}_loss": F.cross_entropy(out, y), f"{name}_accuracy": right.sum() / real.sum(),
                  f"{name}_balanced_accuracy": recall.mean()}
        if every_class:
            scores[f"{name}_f1"] = (2 * right[here] / (real + claimed)[here]).mean()
            scores |= {f"recall_{self.classes[i]}": r for i, r in zip(here.nonzero()[:12, 0].tolist(), recall)}
        return scores

    def _number_scores(self, out: torch.Tensor, y: torch.Tensor, name: str) -> dict:
        error = F.mse_loss(out, y)
        return {f"{name}_loss": error, f"{name}_rmse": error.sqrt() * self.data.scale, f"{name}_r2": 1 - error / y.var(correction=0)}

    def _trivial_guess(self, counts: torch.Tensor | None) -> dict[str, float]:
        """The validation score without a model: always the usual class mix, the average, or the recipe's easy guess."""
        y = self.val[-1]
        if counts is None:
            easy = self.data.easy_guess
            guess = torch.zeros_like(y) if easy is None else easy.to(y.device)
            return {k: float(v) for k, v in self._number_scores(guess, y, "val").items()}
        shares = counts / counts.sum()
        return {"val_loss": -shares.log()[y].mean().item(), "val_accuracy": (y == counts.argmax()).float().mean().item(),
                "val_balanced_accuracy": 1 / len(counts)}


def model_of(run, wanted: str) -> architectures.Architecture:
    """The model's file. The run keeps its own copy, so it can always be resumed and its code shown later."""
    kept = run.folder / "model" / f"{wanted}.py"
    if not kept.exists():
        known = architectures.find()[0]
        if wanted not in known:
            raise ValueError(f"The model {wanted!r} is no longer there")
        kept.parent.mkdir(exist_ok=True)
        shutil.copy(known[wanted].path, kept)
    return architectures.read(kept)
