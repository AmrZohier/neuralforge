"""The data: a table whose rows follow each other in time. The newest rows are the test set."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from models.inputs import SeriesInputs

from .series import encode, in_order, prepare_series
from .tables import read_table


@dataclass
class Data:
    """Each set is what the model reads, then the right answers."""

    train: tuple[torch.Tensor, ...]
    val: tuple[torch.Tensor, ...]
    test: tuple[torch.Tensor, ...]
    preprocessing: dict  # what was learned from the training rows, to prepare new ones the same way


def load(config: dict) -> Data:
    s = config["data"]
    series = prepare_series(read_table(Path(s["dataset"])), s["target"], window=s["window"], ahead=s["ahead"], order_by=s["order_by"], ignore=s["ignore"],
                            task=s["task"], val_fraction=s["val_fraction"], test_fraction=s["test_fraction"])
    return Data(series.train, series.val, series.test, series.preprocessing)


def make_inputs(preprocessing: dict, config: dict) -> SeriesInputs:
    columns = len(preprocessing["numeric"]) + sum(len(known) for known in preprocessing["categories"].values())
    return SeriesInputs((preprocessing["window"], columns))


def read_new(path: Path, preprocessing: dict, config: dict) -> tuple[list[str], tuple[torch.Tensor, ...]]:
    """Every stretch of rows in a new table, named after the row it predicts. The last ones lie in the future."""
    windows = encode(in_order(read_table(path), preprocessing["order_by"]), preprocessing)
    first = preprocessing["window"] + preprocessing["ahead"]
    return [f"row {i + first}" for i in range(len(windows))], (windows,)
