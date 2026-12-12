"""Predict one column of a table from the others."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
from torch.nn import functional as F

from neuralforge import Model, Settings, setting
from neuralforge.architectures import ready_made
from neuralforge.data import prepare_table
from neuralforge.network import TableInputs, with_new_names
from neuralforge.pictures import bars
from neuralforge.supervised import Examples, Supervised, settings_class

WATCHED_COLUMNS = 60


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
    class_weights: bool = setting(False, "Makes mistakes on rare classes cost more. Useful when some classes have far fewer rows.", group="Training")


class TableRecipe(Supervised):
    name = "table"
    title = "Table"
    about = "Predict one column of a CSV or Parquet file from the other columns."
    kind = "table"
    score_batch = 8192
    Settings = settings_class(TableSettings, "table", "mlp")
    models = (*ready_made("table", "mlp"),
              Model("Linear", "The simplest model there is. If a network can't beat it, the network isn't needed.", {"model": "mlp", "layers": 0, "dropout": 0.0}),
              Model("Small MLP", "Two narrow layers. Quick, and hard to overfit.", {"model": "mlp", "layers": 2, "hidden_size": 64}),
              Model("Large MLP", "Four layers of 1,024. Learns more detail, but also memorises more.", {"model": "mlp", "layers": 4, "hidden_size": 1024}))

    def examples(self, run):
        s = run.settings
        self.table = t = prepare_table(run.dataset(s.dataset), s.target, ignore=s.ignore, task=s.task, val_fraction=s.val_fraction,
                                       test_fraction=s.test_fraction, split_seed=s.split_seed, test_path=run.dataset(s.test_dataset) if s.test_dataset else None)
        train, val, test = (p.to("cpu") for p in (t.train, t.val, t.test))
        return Examples(train, val, test, t.classes, partial(TableInputs, train[0].shape[1], t.category_sizes), t.preprocessing, t.notes,
                        middle=t.preprocessing["target_mean"], scale=t.target_scale)

    def stages(self, run):
        for stage in super().stages(run):
            stage.model.register_load_state_dict_pre_hook(lambda model, state, *_: with_new_names(state))
            yield stage

    def pictures(self, sample):
        """Permutation importance: shuffle one column at a time and see how much worse the answers get."""
        numbers, categories, y = sample
        columns = list(dict.fromkeys(self.table.number_names + self.table.category_names))[:WATCHED_COLUMNS]
        error = (lambda n, c: F.cross_entropy(self.model(n, c), y)) if self.classes else (lambda n, c: F.mse_loss(self.model(n, c)[:, 0], y))
        normal, order, rises = error(numbers, categories), torch.randperm(len(y), device=y.device), []
        for column in columns:
            n, c = numbers.clone(), categories.clone()
            for i, name in enumerate(self.table.number_names):
                if name == column:
                    n[:, i] = n[order, i]
            for i, name in enumerate(self.table.category_names):
                if name == column:
                    c[:, i] = c[order, i]
            rises.append(error(n, c) - normal)
        ranked = sorted(zip(columns, torch.stack(rises).clamp(min=0).tolist()), key=lambda x: -x[1])[:12]
        names, values = zip(*ranked)
        return [bars("Which columns it relies on", names, values,
                     about="How much the loss rises when one column is shuffled, so that it no longer tells the model anything. A long bar "
                           "means the model depends on that column. If one column does all the work, check that it isn't giving the answer away.",
                     says=f"It relies most on {names[0]}" + (f", then {names[1]}." if len(names) > 1 else "."))]
