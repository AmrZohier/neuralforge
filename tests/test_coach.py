"""What the coach notices and how it explains a result. Histories are written by hand so that the right answer is known."""
import json
import time

import pytest

from neuralforge import assistant, coach
from neuralforge.compare import methods
from neuralforge.files import write_json
from neuralforge.history import History
from neuralforge.recipe import load_recipes

PUZZLE = load_recipes()[0]["puzzle"]


@pytest.fixture
def trained(workspace):
    def create(name, curve, final=None, seed=0, **changes):
        """A run whose validation score follows `curve`, finished if it has a `final` score."""
        run, = workspace.create_seeds("puzzle", PUZZLE.Settings.from_dict(changes).to_dict(), [seed], name)
        events = [{"type": "stage", "stage": "solver", "epochs": max(len(curve), 4), "parameters": 10, "monitor": "val_solved", "goal": "max",
                   "reference": {"val_solved": 0.0}, "device": "cpu", "start_epoch": 1, "about": ""}]
        events += [{"type": "epoch", "stage": "solver", "epoch": i + 1, "train": {"loss": 1.0}, "val": {"val_solved": v, "val_loss": 1.0},
                    "best": v > max(curve[:i], default=-1), "seconds": 1.0} for i, v in enumerate(curve)]
        (run.folder / "metrics.jsonl").write_text("".join(json.dumps(e | {"time": time.time()}) + "\n" for e in events), encoding="utf-8")
        if final is not None:
            write_json(run.folder / "status.json", {"state": "finished", "updated": time.time(), "final": {"test_solved": final}})
            with (run.folder / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "final", "metrics": {"test_solved": final}, "time": time.time()}) + "\n")
        return run
    return create


def seen(workspace, run):
    """What the coach says about a run, by id without the numbers, given the runs that finished before it."""
    history = History(run.folder)
    history.refresh()
    earlier = methods([r for r in workspace.runs() if r.id != run.id and r.status["state"] == "finished"])
    return {m.id.partition(":")[0]: m for m in coach.moments(history, run.info["settings"], run.status["state"], PUZZLE, earlier)}


def test_a_sudden_jump_is_a_surprise_and_a_steady_climb_is_not(workspace, trained):
    jump = seen(workspace, trained("Jump", [0.01, 0.02, 0.03, 0.5, 0.51, 0.52]))
    assert jump["leap"].level == "surprise" and jump["leap"].when == "Epoch 4" and jump["leap"].worth_asking
    assert "leap" not in seen(workspace, trained("Steady", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))


def test_it_says_when_learning_starts_and_stops(workspace, trained):
    found = seen(workspace, trained("A", [0.0, 0.2, 0.5, 0.5, 0.5, 0.5]))
    assert found["learned"].when == "Epoch 2" and "flat" in found


def test_a_better_result_names_what_changed(workspace, trained):
    for seed, score in enumerate((0.40, 0.41, 0.42)):
        trained("Three rounds", [0.1, 0.4], score, seed)
    result = seen(workspace, trained("Five rounds", [0.1, 0.8], 0.80, levels=5))["result"]
    assert result.level == "surprise" and result.title == "Better than Three rounds by 39.0 points"
    assert "levels (3 before, 5 now)" in result.body and "luck alone is unlikely" in result.body


def test_a_result_is_explained_by_the_most_similar_model(workspace, trained):
    trained("Tokens", [0.1, 0.9], 0.90, model="tokens", epochs=30)
    trained("Three rounds", [0.1, 0.4], 0.40)
    result = seen(workspace, trained("Five rounds", [0.1, 0.6], 0.60, levels=5))["result"]
    assert result.title == "Better than Three rounds by 20.0 points" and "still Tokens, with 90.0%" in result.body


def test_a_rival_that_varies_wildly_settles_nothing(workspace, trained):
    for seed, score in enumerate((0.1, 0.5, 0.9)):
        trained("Wild", [0.1, 0.4], score, seed)
    result = seen(workspace, trained("Calm", [0.1, 0.2], 0.15, levels=5))["result"]
    assert result.title == "Too early to rank it against Wild" and not result.worth_asking


def test_repeating_compares_with_its_own_seeds(workspace, trained):
    trained("A", [0.1, 0.8], 0.80)
    assert seen(workspace, trained("A", [0.1, 0.8], 0.81, seed=1))["repeat"].level == "good"
    assert seen(workspace, trained("A", [0.1, 0.2], 0.20, seed=2))["repeat"].level == "surprise"
    assert seen(workspace, trained("A", [0.1, 0.5], 0.50, seed=3))["repeat"].title == "The seeds disagree a lot"


def test_models_tested_on_other_puzzles_are_not_compared(workspace, trained):
    trained("Easy", [0.1, 0.8], 0.80)
    found = seen(workspace, trained("Hard", [0.1, 0.2], 0.20, difficulty="hard"))
    assert "result" not in found and "can't be compared" in found["another_test"].title


def test_the_ai_may_not_invent_numbers(monkeypatch):
    moment = coach.Moment("x", "surprise", "Something clicked", "It went from 3% to 50%.", "Epoch 4")
    monkeypatch.setattr(assistant, "find_model", lambda: "small")
    monkeypatch.setattr(assistant, "chat", lambda *args, **kwargs: iter(["It probably found ", "the rule."]))
    assert coach.ask_why(moment, "The task: puzzles", gpu_busy=False) == "It probably found the rule."
    monkeypatch.setattr(assistant, "chat", lambda *args, **kwargs: iter(["It is 73% likely."]))
    assert coach.ask_why(moment, "The task: puzzles", gpu_busy=False) == ""
