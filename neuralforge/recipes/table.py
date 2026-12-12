"""Predict one column of a table from the others, with a small neural network."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from neuralforge import Model, Recipe, Settings, Stage, setting
from neuralforge.data import Batches, Table, prepare_table
from neuralforge.pictures import Map, actual_vs_predicted, bars, confusion

WATCHED_ROWS, WATCHED_COLUMNS = 2000, 60


@dataclass
class TableSettings(Settings):
    dataset: str = setting("", "The table to learn from.", group="Data", kind="dataset", main=True)
    target: str = setting("", "The column the model should learn to predict.", group="Data", kind="column", main=True)
    ignore: list = setting([], "Columns the model must not see. Leave out IDs, and anything you wouldn't know yet when making a "
                           "real prediction.", label="Columns to leave out", group="Data", kind="columns")
    task: str = setting("auto", "Classification picks one of several classes; regression predicts a number. Auto decides from the "
                        "target column.", group="Data", choices=("auto", "classification", "regression"))
    val_fraction: float = setting(0.15, "Share of rows used to check progress after every epoch. The model never learns from them, "
                                  "but they do decide which version is kept.", label="Validation share", group="Data", low=0.01, high=0.45)
    test_fraction: float = setting(0.15, "Share of rows locked away until the very end. This gives the honest score to report.",
                                   label="Test share", group="Data", low=0.01, high=0.45)
    test_dataset: str = setting("", "Optional: a separate table to use as the test set instead of splitting one off.",
                                label="Separate test table", group="Data", kind="dataset")
    split_seed: int = setting(0, "Fixes which rows go where. Keep it the same when comparing models, so they all face the same test.",
                              group="Data", low=0, high=2**31 - 1)
    hidden_size: int = setting(256, "How many units each layer has. Wider layers can learn more detail, but also memorise more.",
                               low=1, high=16384)
    layers: int = setting(3, "How many layers the data passes through. More layers can combine inputs in more complex ways. 0 makes a plain linear "
                          "model.", low=0, high=64)
    dropout: float = setting(0.1, "Switches off this share of units at random while training, so the model can't lean on any single "
                             "one. The standard defence against overfitting.", low=0.0, high=0.95, without=0.0)
    class_weights: bool = setting(False, "Makes mistakes on rare classes cost more. Useful when some classes have far fewer rows.")


class TableNet(nn.Module):
    def __init__(self, numbers: int, category_sizes: list[int], outputs: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        widths = [min(50, (n + 1) // 2 + 1) for n in category_sizes]
        self.embeddings = nn.ModuleList(nn.Embedding(n, w) for n, w in zip(category_sizes, widths))
        width, blocks = numbers + sum(widths), []
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*blocks, nn.Linear(width, outputs))

    def features(self, numbers: torch.Tensor, categories: torch.Tensor) -> torch.Tensor:
        """What the last hidden layer makes of each row, just before the answer."""
        return self.body[:-1](torch.cat([numbers, *(e(categories[:, i]) for i, e in enumerate(self.embeddings))], dim=1))

    def forward(self, numbers: torch.Tensor, categories: torch.Tensor) -> torch.Tensor:
        return self.body[-1](self.features(numbers, categories))


class TableRecipe(Recipe):
    name = "table"
    title = "Table"
    about = "Predict one column of a CSV or Parquet file from the other columns."
    Settings = TableSettings
    models = (Model("Standard network", "Three layers of 256. A good first choice."),
              Model("Linear", "The simplest model there is. If a network can't beat it, the network isn't needed.", {"layers": 0, "dropout": 0.0}),
              Model("Small network", "Two narrow layers. Quick, and hard to overfit.", {"layers": 2, "hidden_size": 64}),
              Model("Large network", "Four layers of 1,024. Learns more detail, but also memorises more.", {"layers": 4, "hidden_size": 1024}))

    def stages(self, run):
        s = run.settings
        table = prepare_table(run.dataset(s.dataset), s.target, ignore=s.ignore, task=s.task, val_fraction=s.val_fraction,
                              test_fraction=s.test_fraction, split_seed=s.split_seed,
                              test_path=run.dataset(s.test_dataset) if s.test_dataset else None)
        for note in table.notes:
            run.note(note)
        run.save_json("preprocessing", table.preprocessing)

        self.classes, self.scale, self.middle = table.classes, table.target_scale, table.preprocessing["target_mean"]
        train, self.val, self.test = (p.to(run.device) for p in (table.train, table.val, table.test))
        self.model = TableNet(train[0].shape[1], table.category_sizes, len(self.classes) if self.classes else 1,
                              s.hidden_size, s.layers, s.dropout)
        counts = torch.bincount(train[2], minlength=len(self.classes)).float() if self.classes else None
        weights = counts.sum() / (len(counts) * counts) if self.classes and s.class_weights else None

        def loss(batch):
            numbers, categories, y = batch
            out = self.model(numbers, categories)
            return {"loss": F.cross_entropy(out, y, weight=weights) if self.classes else F.mse_loss(out[:, 0], y)}

        yield Stage("model", self.model, Batches(train, s.batch_size), loss, lambda: self._score(self.val, "val"),
                    reference=self._trivial_guess(counts), watch=self._watcher(table))

    def finish(self, run):
        run.show([confusion("What it mixes up, on the test set", self._confusion(self.test), self.classes) if self.classes
                  else self._diagonal(self.test, "Real and predicted values, on the test set")])
        return self._score(self.test, "test", every_class=True)

    # ---- pictures
    def _watcher(self, table: Table):
        rows = torch.randperm(len(self.val[2]), generator=torch.Generator().manual_seed(0))[:WATCHED_ROWS].to(self.val[2].device)
        sample = tuple(t[rows] for t in self.val)
        columns = list(dict.fromkeys(table.number_names + table.category_names))[:WATCHED_COLUMNS]
        seen_as = Map("How it sees the data", sample[2], self.classes) if self.classes else None

        def watch() -> list[dict]:
            reliance = self._reliance(sample, table, columns)
            if not self.classes:
                return [self._diagonal(sample, "Real and predicted values"), reliance]
            return [seen_as(self.model.features(*sample[:2])), confusion("What it mixes up", self._confusion(sample), self.classes), reliance]
        return watch

    def _reliance(self, sample, table: Table, columns: list[str]) -> dict:
        """Permutation importance: shuffle one column at a time and see how much worse the answers get."""
        numbers, categories, y = sample
        error = (lambda n, c: F.cross_entropy(self.model(n, c), y)) if self.classes else (lambda n, c: F.mse_loss(self.model(n, c)[:, 0], y))
        normal, order, rises = error(numbers, categories), torch.randperm(len(y), device=y.device), []
        for column in columns:
            n, c = numbers.clone(), categories.clone()
            for i, name in enumerate(table.number_names):
                if name == column:
                    n[:, i] = n[order, i]
            for i, name in enumerate(table.category_names):
                if name == column:
                    c[:, i] = c[order, i]
            rises.append(error(n, c) - normal)
        ranked = sorted(zip(columns, torch.stack(rises).clamp(min=0).tolist()), key=lambda x: -x[1])[:12]
        names, values = zip(*ranked)
        return bars("Which columns it relies on", names, values,
                    about="How much the loss rises when one column is shuffled, so that it no longer tells the model anything. A long bar "
                          "means the model depends on that column. If one column does all the work, check that it isn't giving the answer away.",
                    says=f"It relies most on {names[0]}" + (f", then {names[1]}." if len(names) > 1 else "."))

    def _diagonal(self, part, title: str) -> dict:
        predicted = self.model(*part[:2])[:, 0]
        error = (predicted - part[2]).square().mean().sqrt().item() * self.scale
        return actual_vs_predicted(title, part[2] * self.scale + self.middle, predicted * self.scale + self.middle,
                                   about="One dot per example: the real value across, the model's answer up. A perfect model puts every dot on "
                                         "the diagonal line.",
                                   says=f"Its answers are typically off by {error:.3g}.")

    # ---- scores
    def _predict(self, part) -> torch.Tensor:
        return torch.cat([self.model(numbers, categories) for numbers, categories, _ in Batches(part, 8192, shuffle=False)])

    def _confusion(self, part, out: torch.Tensor | None = None) -> torch.Tensor:
        """confusion[i, j]: how many rows of class i the model called class j."""
        n, out = len(self.classes), self._predict(part) if out is None else out
        return torch.bincount(part[2] * n + out.argmax(1), minlength=n * n).view(n, n).float()

    def _score(self, part, name: str, every_class: bool = False) -> dict[str, float]:
        out, y = self._predict(part), part[2]
        if not self.classes:
            error = F.mse_loss(out[:, 0], y)
            return {f"{name}_loss": error, f"{name}_rmse": error.sqrt() * self.scale, f"{name}_r2": 1 - error / y.var(correction=0)}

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

    def _trivial_guess(self, counts: torch.Tensor | None) -> dict[str, float]:
        """The validation score without looking at the inputs: always the usual class mix, or the average."""
        y = self.val[2]
        if counts is None:
            error = y.square().mean()
            return {"val_loss": error.item(), "val_rmse": error.sqrt().item() * self.scale, "val_r2": 0.0}
        shares = counts / counts.sum()
        return {"val_loss": -shares.log()[y].mean().item(), "val_accuracy": (y == counts.argmax()).float().mean().item(),
                "val_balanced_accuracy": 1 / len(counts)}
