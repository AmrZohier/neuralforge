"""Reads a table file."""
from pathlib import Path

import pandas as pd


def read_table(path: Path) -> pd.DataFrame:
    kind = path.suffix.lower()
    return pd.read_parquet(path) if kind == ".parquet" else pd.read_csv(path, sep="\t" if kind == ".tsv" else ",")
