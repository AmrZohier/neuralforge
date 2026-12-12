"""The data: a table, split at random into training, validation and test rows."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from models.inputs import TableInputs

from .tables import encode, prepare_table, read_table


@dataclass
class Data:
    """Each set is what the model reads, then the right answers."""

    train: tuple[torch.Tensor, ...]
    val: tuple[torch.Tensor, ...]
    test: tuple[torch.Tensor, ...]
    preprocessing: dict  # what was learned from the training rows, to prepare new ones the same way


def load(config: dict) -> Data:
    s = config["data"]
    table = prepare_table(Path(s["dataset"]), s["target"], ignore=s["ignore"], task=s["task"], val_fraction=s["val_fraction"], test_fraction=s["test_fraction"],
                          split_seed=s["split_seed"], test_path=Path(s["test_dataset"]) if s["test_dataset"] else None)
    return Data(*((part.numbers, part.categories, part.target) for part in (table.train, table.val, table.test)), table.preprocessing)


def make_inputs(preprocessing: dict, config: dict) -> TableInputs:
    """The part of the network that turns a row into numbers the model can read."""
    return TableInputs(len(preprocessing["numeric"]) + len(preprocessing["missing_flags"]), [len(known) + 1 for known in preprocessing["categories"].values()])


def read_new(path: Path, preprocessing: dict, config: dict) -> tuple[list[str], tuple[torch.Tensor, ...]]:
    """A name for each row of a new table, and what the model reads."""
    rows = read_table(path)
    return [f"row {i + 1}" for i in range(len(rows))], encode(rows, preprocessing)
