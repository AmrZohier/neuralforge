"""Turns a table whose rows follow each other in time into short stretches to learn from."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

MAX_CATEGORIES = 30


@dataclass
class SeriesSet:
    """Each example is the last `window` rows (steps, columns) and the answer `ahead` rows after them."""

    train: tuple[torch.Tensor, torch.Tensor]
    val: tuple[torch.Tensor, torch.Tensor]
    test: tuple[torch.Tensor, torch.Tensor]
    last_known: dict[str, torch.Tensor]  # the target's latest value when each prediction is made, for the trivial guess
    classes: list[str] | None  # None when the target is a number
    target_mean: float
    target_scale: float
    preprocessing: dict
    notes: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.train[0].shape[1:])


def prepare_series(frame: pd.DataFrame, target: str, *, window: int = 24, ahead: int = 1, order_by: str = "", ignore: list[str] = (), task: str = "auto",
                   val_fraction: float = 0.15, test_fraction: float = 0.15) -> SeriesSet:
    """The oldest rows are for training, later ones for validation, and the newest for the test: the model is always judged
    on a future it has not seen. Everything learned from the data, such as averages, comes from the training rows."""
    if target not in frame:
        raise ValueError(f"There is no column called {target!r}" if target else "Choose which column the model should predict")
    notes: list[str] = []
    frame = in_order(frame, order_by)
    numeric_target = pd.api.types.is_numeric_dtype(frame[target]) and not pd.api.types.is_bool_dtype(frame[target])
    if task == "auto":
        task = "regression" if numeric_target else "classification"
    if task == "regression" and not numeric_target:
        raise ValueError(f"{target!r} contains text, so it can't be predicted as a number. Set the task to classification.")

    answers = np.arange(window + ahead - 1, len(frame))
    answers = answers[frame[target].notna().to_numpy()[answers]]
    n_val, n_test = round(len(answers) * val_fraction), round(len(answers) * test_fraction)
    n_train = len(answers) - n_val - n_test
    if min(n_train, n_val, n_test) < 1:
        raise ValueError(f"There are too few rows for windows of {window} steps")
    rows = {"train": answers[:n_train], "val": answers[n_train:n_train + n_val], "test": answers[n_train + n_val:]}
    known = frame.iloc[:rows["train"][-1] + 1]  # the rows training may learn averages and categories from

    numeric = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c]) and c not in ignore and known[c].notna().any()]
    texts = [c for c in frame if c not in numeric and c not in ignore and c != order_by and not pd.api.types.is_datetime64_any_dtype(frame[c])]
    categories = {c: sorted(known[c].dropna().astype(str).unique()) for c in texts}
    if wordy := [c for c, values in categories.items() if len(values) > MAX_CATEGORIES]:
        notes.append(f"Left out {', '.join(wordy)}: more than {MAX_CATEGORIES} different text values is too many to learn from here.")
        categories = {c: v for c, v in categories.items() if c not in wordy}

    numbers = frame[numeric].astype("float64").replace([np.inf, -np.inf], np.nan)
    if gaps := [c for c in numeric if numbers[c].isna().any()]:
        notes.append(f"Some values are missing in {', '.join(gaps)}. Each gap is filled with the last known value before it.")
    middle, scale = numbers.iloc[:len(known)].mean(), numbers.iloc[:len(known)].std(ddof=0).replace(0, 1.0)
    if not numeric and not categories:
        raise ValueError("No usable input columns are left")

    classes, target_mean, target_scale = None, 0.0, 1.0
    if task == "classification":
        classes = sorted(frame[target].iloc[rows["train"]].astype(str).unique())
        if len(classes) < 2:
            raise ValueError(f"Every training row has the same value in {target!r}, so there is nothing to predict")
        codes = pd.Index(classes).get_indexer(frame[target].astype(str))
        if (codes[np.concatenate([rows["val"], rows["test"]])] < 0).any():
            raise ValueError("Later rows have classes that never appear in the training rows, so the model can't know about them")
        values = torch.from_numpy(codes.astype(np.int64))
    else:
        learned = frame[target].iloc[rows["train"]].astype("float64")
        target_mean, target_scale = float(learned.mean()), float(learned.std(ddof=0)) or 1.0
        values = torch.from_numpy(((frame[target].astype("float64").ffill().fillna(target_mean) - target_mean) / target_scale).to_numpy(np.float32))

    preprocessing = {"target": target, "task": task, "classes": classes, "window": window, "ahead": ahead, "order_by": order_by, "numeric": numeric,
                     "categories": categories, "mean": middle.to_dict(), "scale": scale.to_dict(), "target_mean": target_mean, "target_scale": target_scale,
                     "rows": {k: len(v) for k, v in rows.items()}}
    windows = encode(frame, preprocessing)

    def part(name: str) -> tuple[torch.Tensor, torch.Tensor]:
        at = torch.from_numpy(rows[name])
        return windows[at - ahead - window + 1], values[at]

    return SeriesSet(part("train"), part("val"), part("test"), {k: values[torch.from_numpy(v - ahead)] for k, v in rows.items()}, classes, target_mean, target_scale,
                     preprocessing, notes)


def in_order(frame: pd.DataFrame, order_by: str) -> pd.DataFrame:
    if order_by:
        when = frame[order_by]
        frame = frame.iloc[np.argsort((when if pd.api.types.is_numeric_dtype(when) else pd.to_datetime(when)).to_numpy(), kind="stable")]
    return frame.reset_index(drop=True)


def encode(frame: pd.DataFrame, preprocessing: dict) -> torch.Tensor:
    """Every stretch of `window` rows, as (first row, steps, columns). Works on new rows too, with what was learned in training."""
    p = preprocessing
    numbers = frame[p["numeric"]].astype("float64").replace([np.inf, -np.inf], np.nan)
    middle, scale = pd.Series(p["mean"], dtype="float64"), pd.Series(p["scale"], dtype="float64")
    columns = [((numbers.ffill().fillna(middle) - middle) / scale)[p["numeric"]].to_numpy(np.float32),
               *((frame[c].astype(str).to_numpy()[:, None] == np.array(known)).astype(np.float32) for c, known in p["categories"].items())]
    return torch.from_numpy(np.concatenate(columns, axis=1)).unfold(0, p["window"], 1).transpose(1, 2)
