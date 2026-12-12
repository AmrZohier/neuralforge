"""Turns a table file into tensors, without letting validation or test rows influence training."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

MAX_CATEGORIES = 500


class Batches:
    """Batches of tensors that already sit on the device. One pass is one epoch, in a new order each time."""

    def __init__(self, tensors: tuple[torch.Tensor, ...], batch_size: int, shuffle: bool = True):
        self.tensors, self.batch_size, self.shuffle = tensors, batch_size, shuffle
        self.rows = len(tensors[0])

    def __len__(self) -> int:
        return -(-self.rows // self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, ...]]:
        device = self.tensors[0].device
        order = torch.randperm(self.rows, device=device) if self.shuffle else torch.arange(self.rows, device=device)
        for rows in order.split(self.batch_size):
            yield tuple(t[rows] for t in self.tensors)


@dataclass
class Part:
    numbers: torch.Tensor  # rows x numeric inputs
    categories: torch.Tensor  # rows x category inputs, 0 means "not seen in training"
    target: torch.Tensor

    def to(self, device) -> tuple[torch.Tensor, ...]:
        return self.numbers.to(device), self.categories.to(device), self.target.to(device)


@dataclass
class Table:
    train: Part
    val: Part
    test: Part
    category_sizes: list[int]
    classes: list[str] | None  # None for regression
    target_scale: float
    number_names: list[str]  # the column each numeric input comes from
    category_names: list[str]
    preprocessing: dict  # everything needed to prepare new rows the same way
    notes: list[str]


def read_table(path: Path, rows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    kind = path.suffix.lower()
    if kind == ".parquet":
        frame = pd.read_parquet(path)
        return frame.head(rows) if rows else frame
    if kind in (".csv", ".tsv", ".txt"):
        return pd.read_csv(path, sep="\t" if kind == ".tsv" else ",", nrows=rows)
    raise ValueError(f"{path.name} is not a table this can read. Use CSV, TSV or Parquet.")


def prepare_table(path: Path, target: str, *, ignore: list[str] = (), task: str = "auto", val_fraction: float = 0.15,
                  test_fraction: float = 0.15, split_seed: int = 0, test_path: Path | None = None) -> Table:
    """Load, split, then learn the preprocessing from the training rows only."""
    if not target:
        raise ValueError("Choose which column the model should predict")
    notes: list[str] = []
    frame = _with_target(read_table(path), target, path, notes)
    if task == "auto":
        task = _guess_task(frame[target])
    labels = frame[target].astype(str) if task == "classification" else None

    train_rows, val_rows, test_rows = _split(labels, len(frame), val_fraction, 0.0 if test_path else test_fraction, split_seed)
    train, val, test = frame.iloc[train_rows], frame.iloc[val_rows], frame.iloc[test_rows]
    if test_path:
        test = _with_target(read_table(test_path), target, test_path, notes)
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError(f"{Path(path).name} has too few rows to split into training, validation and test sets")

    numeric, categorical = _choose_columns(train, target, ignore, notes)
    if not numeric and not categorical:
        raise ValueError("No usable input columns are left")
    missing = [c for c in numeric + categorical if c not in test]
    if missing:
        raise ValueError(f"The test table has no column called {_names(missing)}")

    numbers = train[numeric].apply(_numbers)
    median = numbers.median()
    gaps = [c for c in numeric if numbers[c].isna().any()]
    filled = numbers.fillna(median)
    mean, scale = filled.mean(), filled.std(ddof=0).replace(0, 1.0)
    categories = {c: sorted(train[c].dropna().astype(str).unique()) for c in categorical}
    if gaps:
        notes.append(f"Some values are missing in {_names(gaps)}. Gaps are filled with the training median, and the model is told "
                     "which values were missing.")

    classes, target_mean, target_scale = None, 0.0, 1.0
    if task == "classification":
        classes = sorted(train[target].astype(str).unique())
        if len(classes) < 2:
            raise ValueError(f"Every row has the same value in {target!r}, so there is nothing to predict")
        unknown = sorted(set(test[target].astype(str)) - set(classes))
        if unknown:
            raise ValueError(f"The test table has classes that never appear in training: {_names(unknown)}")
    else:
        if not pd.api.types.is_numeric_dtype(train[target]):
            raise ValueError(f"{target!r} contains text, so it can't be predicted as a number. Set the task to classification.")
        values = _numbers(train[target])
        target_mean, target_scale = float(values.mean()), float(values.std(ddof=0)) or 1.0

    def part(rows: pd.DataFrame) -> Part:
        raw = rows[numeric].apply(_numbers)
        dense = ((raw.fillna(median) - mean) / scale).to_numpy(np.float32).reshape(len(rows), -1)
        flags = raw[gaps].isna().to_numpy(np.float32).reshape(len(rows), -1)
        codes = np.zeros((len(rows), len(categorical)), np.int64)
        for i, c in enumerate(categorical):
            codes[:, i] = pd.Index(categories[c]).get_indexer(rows[c].astype(str)) + 1
        if classes:
            y = torch.tensor(pd.Index(classes).get_indexer(rows[target].astype(str)).astype(np.int64))
        else:
            y = torch.tensor(((_numbers(rows[target]) - target_mean) / target_scale).to_numpy(np.float32))
        return Part(torch.tensor(np.concatenate([dense, flags], axis=1)), torch.tensor(codes), y)

    return Table(part(train), part(val), part(test), category_sizes=[len(categories[c]) + 1 for c in categorical], classes=classes,
                 target_scale=target_scale, number_names=numeric + gaps, category_names=categorical, notes=notes,
                 preprocessing={"target": target, "task": task, "classes": classes, "numeric": numeric, "missing_flags": gaps,
                                "median": median.to_dict(), "mean": mean.to_dict(), "scale": scale.to_dict(),
                                "categories": categories, "target_mean": target_mean, "target_scale": target_scale,
                                "rows": {"train": len(train), "validation": len(val), "test": len(test)}})


def _guess_task(target: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(target) or pd.api.types.is_bool_dtype(target):
        return "classification"
    whole = (target == target.round()).all()
    return "classification" if whole and target.nunique() <= 20 else "regression"


def _numbers(column: pd.Series) -> pd.Series:
    return column.astype("float64").replace([np.inf, -np.inf], np.nan)


def _names(items: list[str]) -> str:
    return ", ".join(items[:6]) + (f" and {len(items) - 6} more" if len(items) > 6 else "")


def _with_target(frame: pd.DataFrame, target: str, path: Path, notes: list[str]) -> pd.DataFrame:
    if target not in frame:
        raise ValueError(f"There is no column called {target!r} in {Path(path).name}")
    known = frame[target].notna()
    if pd.api.types.is_float_dtype(frame[target]):
        known &= np.isfinite(frame[target])
    if not known.all():
        notes.append(f"{int((~known).sum()):,} rows of {Path(path).name} have no value in {target} and were left out.")
    return frame[known]


def _choose_columns(train: pd.DataFrame, target: str, ignore: list[str], notes: list[str]) -> tuple[list[str], list[str]]:
    numeric, categorical, counters, wordy = [], [], [], []
    for name in train.columns:
        column = train[name]
        if name == target or name in ignore or column.isna().all():
            continue
        if not pd.api.types.is_numeric_dtype(column):
            (categorical if column.nunique() <= MAX_CATEGORIES else wordy).append(name)
        elif _is_row_counter(column):
            counters.append(name)
        else:
            numeric.append(name)
    if counters:
        notes.append(f"Left out {_names(counters)}: every row has a different whole number, so it looks like a row ID. "
                     "The model could only memorise it.")
    if wordy:
        notes.append(f"Left out {_names(wordy)}: more than {MAX_CATEGORIES} different text values is too many to learn from here.")
    return numeric, categorical


def _is_row_counter(column: pd.Series) -> bool:
    return (pd.api.types.is_integer_dtype(column) and len(column) > 50 and column.is_unique
            and column.max() - column.min() < 3 * len(column))


def _split(labels: pd.Series | None, rows: int, val: float, test: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random split. With labels, every class is divided in the same proportions."""
    rng = np.random.default_rng(seed)
    groups = [np.arange(rows)] if labels is None else [np.flatnonzero(labels == c) for c in sorted(labels.unique())]
    train_rows, val_rows, test_rows = [], [], []
    for group in groups:
        group = rng.permutation(group)
        n_val, n_test = round(len(group) * val), round(len(group) * test)
        val_rows.append(group[:n_val])
        test_rows.append(group[n_val:n_val + n_test])
        train_rows.append(group[n_val + n_test:])
    return tuple(np.sort(np.concatenate(p)) for p in (train_rows, val_rows, test_rows))
