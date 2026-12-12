import numpy as np
import pandas as pd
import pytest

from neuralforge.workspace import Workspace


@pytest.fixture
def workspace(tmp_path):
    return Workspace(tmp_path / "workspace")


@pytest.fixture
def shapes_csv(tmp_path):
    """900 rows, three uneven classes that depend on two numbers and a colour, plus a row ID and some gaps."""
    rng = np.random.default_rng(1)
    n = 900
    frame = pd.DataFrame({"row_id": np.arange(n), "width": rng.normal(size=n), "height": rng.normal(size=n),
                          "colour": rng.choice(["red", "green", "blue"], size=n)})
    score = frame.width + frame.height + (frame.colour == "red") * 1.5
    frame["shape"] = np.select([score > 1.8, score > 0.0], ["square", "circle"], "line")
    frame.loc[::17, "height"] = np.nan
    path = tmp_path / "shapes.csv"
    frame.to_csv(path, index=False)
    return path
