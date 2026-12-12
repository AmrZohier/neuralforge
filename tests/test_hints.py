"""Each hint is checked against a made-up run that has exactly that problem, and against a healthy one."""
import json

import pytest

from neuralforge.hints import advise, explain_now
from neuralforge.history import History

SETTINGS = {"learning_rate": 0.001, "weight_decay": 0.01, "dropout": 0.1, "batch_size": 256, "epochs": 20, "seed": 0, "grad_clip": 1.0,
            "class_weights": False}
STAGE = {"type": "stage", "stage": "model", "epochs": 20, "monitor": "val_loss", "goal": "min", "parameters": 10, "device": "cpu",
         "reference": {"val_loss": 1.0, "val_accuracy": 0.5}}


def history(tmp_path, train=(), val=(), accuracy=None, balanced=None, steps=(), diverged=False, final=None):
    events = [STAGE]
    events += [{"type": "step", "stage": "model", "epoch": 1, "at": i / 10, "loss": x} for i, x in enumerate(steps)]
    for i, (t, v) in enumerate(zip(train, val)):
        scores = {"val_loss": v}
        if accuracy:
            scores |= {"val_accuracy": accuracy, "val_balanced_accuracy": balanced or accuracy}
        events.append({"type": "epoch", "stage": "model", "epoch": i + 1, "train": {"loss": t}, "val": scores,
                       "best": v == min(val[:i + 1]), "stopped_early": False})
    events += [{"type": "diverged", "stage": "model", "epoch": 1}] if diverged else []
    events += [{"type": "final", "metrics": final}] if final else []
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return History(tmp_path)


def titles(h, state="running", **settings):
    return [x.title for x in advise(h, SETTINGS | settings, state)]


FALLING = [0.6, 0.4, 0.3, 0.25, 0.22, 0.2, 0.19]


def test_healthy_run_is_left_alone(tmp_path):
    assert titles(history(tmp_path, FALLING, [x + 0.02 for x in FALLING], accuracy=0.9)) == ["Learning normally"]


@pytest.mark.parametrize("expected, run", [
    ("Training exploded", {"diverged": True}),
    ("The loss is climbing", {"steps": [1.0, 0.8, 0.7, 0.6, 0.6, 0.7, 0.9, 1.2, 1.6, 2, 3, 4, 5]}),
    ("It hasn't learned anything yet", {"train": [1.0] * 4, "val": [1.0, 0.999, 1.0, 1.0]}),
    ("It has started memorising", {"train": [0.5, 0.3, 0.2, 0.1, 0.05, 0.02], "val": [0.5, 0.4, 0.45, 0.5, 0.6, 0.7]}),
    ("The validation score is jumping around", {"train": FALLING, "val": [0.5, 0.3, 0.5, 0.29, 0.5, 0.28, 0.5]}),
    ("Accuracy looks better than it is", {"train": FALLING, "val": FALLING, "accuracy": 0.95, "balanced": 0.6}),
    ("This is suspiciously good", {"train": FALLING, "val": FALLING, "accuracy": 0.9995}),
    ("It has levelled off", {"train": [0.5, 0.3, 0.3, 0.3, 0.3, 0.3], "val": [0.5, 0.31, 0.312, 0.311, 0.312, 0.313]}),
])
def test_each_problem_is_recognised(tmp_path, expected, run):
    assert titles(history(tmp_path, **run))[0] == expected


def test_fix_changes_the_settings_it_talks_about(tmp_path):
    hint = advise(history(tmp_path, diverged=True), SETTINGS | {"grad_clip": 0.0}, "failed")[0]
    assert hint.changes == {"learning_rate": pytest.approx(0.0001), "grad_clip": 1.0}


def test_a_wildly_high_learning_rate_comes_down_to_something_sensible(tmp_path):
    assert advise(history(tmp_path, diverged=True), SETTINGS | {"learning_rate": 10.0}, "failed")[0].changes["learning_rate"] == 0.01


def test_finished_run_is_told_to_repeat_with_more_seeds(tmp_path):
    found = titles(history(tmp_path, FALLING, FALLING, accuracy=0.9, final={"test_accuracy": 0.8}), "finished")
    assert found == ["It does worse on the test set", "One run isn't evidence yet"]


def test_repeated_run_is_not_told_to_repeat(tmp_path):
    h = history(tmp_path, FALLING, FALLING, accuracy=0.9, final={"test_accuracy": 0.9})
    assert [x.title for x in advise(h, SETTINGS, "finished", repeats=3)] == ["Learning normally"]


def test_run_that_ends_while_improving_is_offered_more_epochs(tmp_path):
    falling = [1 / (i + 1) for i in range(20)]
    hints = advise(history(tmp_path, falling, falling, final={"test_loss": 0.1}), SETTINGS, "finished")
    assert hints[0].changes == {"epochs": 40}


def test_every_state_has_an_explanation(tmp_path):
    empty = History(tmp_path)
    for state in ("queued", "starting", "running", "stopped", "failed"):
        assert explain_now(empty, state)
    assert "broke down" in explain_now(history(tmp_path, diverged=True), "failed")
    running = history(tmp_path, FALLING, FALLING, accuracy=0.9)
    assert "90.0%" in explain_now(running, "running") and "50.0%" in explain_now(running, "running")


def test_a_run_from_before_a_setting_existed_still_gets_hints(tmp_path):
    jumpy = [1.0, 0.3, 1.0, 0.3, 1.0, 0.3, 1.0, 0.3]
    h = history(tmp_path, jumpy, jumpy)
    assert [x.title for x in advise(h, {}, "running")] == [x.title for x in advise(h, SETTINGS, "running")]
