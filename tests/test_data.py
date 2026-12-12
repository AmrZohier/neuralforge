import numpy as np
import pandas as pd
import pytest

from neuralforge.data import prepare_table


def test_split_is_complete_stratified_and_repeatable(shapes_csv):
    a, b = prepare_table(shapes_csv, "shape"), prepare_table(shapes_csv, "shape")
    parts = (a.train, a.val, a.test)
    assert sum(len(p.target) for p in parts) == 900
    shares = [np.bincount(p.target, minlength=3) / len(p.target) for p in parts]
    assert np.allclose(shares[0], shares[1], atol=0.02) and np.allclose(shares[0], shares[2], atol=0.02)
    assert (a.test.numbers == b.test.numbers).all()


def test_row_ids_are_left_out_and_explained(shapes_csv):
    table = prepare_table(shapes_csv, "shape")
    assert "row_id" not in table.preprocessing["numeric"]
    assert any("row_id" in note for note in table.notes)


def test_validation_and_test_rows_never_influence_preprocessing(tmp_path, shapes_csv):
    """The old code filled gaps and scaled using every row."""
    before = prepare_table(shapes_csv, "shape")
    stats = before.preprocessing
    train_widths = before.train.numbers[:, 0].numpy() * stats["scale"]["width"] + stats["mean"]["width"]
    frame = pd.read_csv(shapes_csv)
    held_out = ~frame.width.round(4).isin(np.round(train_widths.astype(float), 4))
    assert held_out.sum() > 200
    frame.loc[held_out, "width"] = 1e6
    changed = tmp_path / "changed.csv"
    frame.to_csv(changed, index=False)
    after = prepare_table(changed, "shape")
    assert after.preprocessing["mean"]["width"] == pytest.approx(stats["mean"]["width"])


def test_separate_test_file_uses_the_same_codes(tmp_path):
    """The old code numbered the classes and categories of each file separately."""
    train = pd.DataFrame({"pet": ["cat", "dog", "owl"] * 40, "size": np.linspace(0, 1, 120), "label": ["a", "b", "c"] * 40})
    test = pd.DataFrame({"pet": ["dog", "owl", "yak", None], "size": [0.1, 0.2, 0.3, 0.4], "label": ["b", "c", "c", "b"]})
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    table = prepare_table(tmp_path / "train.csv", "label", test_path=tmp_path / "test.csv")
    assert table.classes == ["a", "b", "c"]
    assert table.test.target.tolist() == [1, 2, 2, 1]
    assert table.test.categories[:, 0].tolist() == [2, 3, 0, 0]  # yak and the gap were never seen in training


def test_gaps_are_filled_and_flagged(shapes_csv):
    table = prepare_table(shapes_csv, "shape")
    assert table.preprocessing["missing_flags"] == ["height"]
    assert not table.train.numbers.isnan().any() and table.train.numbers.shape[1] == 3


def test_regression_is_detected_and_scaled(shapes_csv):
    table = prepare_table(shapes_csv, "width")
    assert table.classes is None
    assert abs(float(table.train.target.mean())) < 1e-5


@pytest.mark.parametrize("target, options, message", [
    ("", {}, "Choose which column"), ("nope", {}, "no column called"), ("shape", {"task": "regression"}, "contains text")])
def test_wrong_target_is_explained(shapes_csv, target, options, message):
    with pytest.raises(ValueError, match=message):
        prepare_table(shapes_csv, target, **options)
