import json

import pytest
import torch

from neuralforge.history import History, Recording
from neuralforge.pictures import curve
from neuralforge.recipe import Recipe, Settings, Stage, load_recipes
from neuralforge.recipes.table import TableRecipe
from neuralforge.trainer import Diverged, Run, Stopped, train


def make_run(folder, shapes_csv, **changes):
    values = {"dataset": "shapes", "target": "shape", "epochs": 6, "batch_size": 32, "hidden_size": 32, "device": "cpu",
              "patience": 0} | changes
    return Run(folder, TableRecipe.Settings.from_dict(values), {"shapes": str(shapes_csv)})


def stop_in_epoch(run, epoch):
    """Make the run stop part-way through an epoch, as the Stop button would."""
    log = run.log

    def wrapped(type, **fields):
        log(type, **fields)
        if type == "step" and fields["epoch"] == epoch:
            (run.folder / "stop").touch()
    run.log = wrapped


def epochs_of(folder):
    return [{k: v for k, v in e.items() if k not in ("time", "seconds")} for e in History(folder).stages[0].finished]


def test_table_beats_guessing(tmp_path, shapes_csv):
    run = make_run(tmp_path / "run", shapes_csv, epochs=15)
    final = train(TableRecipe(), run)
    assert final["test_accuracy"] > 0.85 > History(run.folder).stages[0].reference["val_accuracy"]


@pytest.mark.parametrize("stopped_in", [1, 4])
def test_resumed_run_is_identical_to_an_uninterrupted_one(tmp_path, shapes_csv, stopped_in):
    whole = make_run(tmp_path / "whole", shapes_csv)
    expected = train(TableRecipe(), whole)

    broken = make_run(tmp_path / "broken", shapes_csv)
    stop_in_epoch(broken, stopped_in)
    with pytest.raises(Stopped):
        train(TableRecipe(), broken)
    (broken.folder / "stop").unlink()
    again = make_run(tmp_path / "broken", shapes_csv)
    assert train(TableRecipe(), again) == expected
    assert epochs_of(broken.folder) == epochs_of(whole.folder)
    assert len(History(broken.folder).stages) == 1


def test_a_power_cut_that_damages_the_checkpoint_only_costs_that_stage(tmp_path, shapes_csv):
    expected = train(TableRecipe(), make_run(tmp_path / "whole", shapes_csv))
    broken = make_run(tmp_path / "broken", shapes_csv)
    stop_in_epoch(broken, 3)
    with pytest.raises(Stopped):
        train(TableRecipe(), broken)
    (broken.folder / "stop").unlink()
    for path in (broken.folder / "checkpoints").iterdir():
        path.write_bytes(bytes(path.stat().st_size))
    with (broken.folder / "metrics.jsonl").open("ab") as f:
        f.write(bytes(500))
    assert train(TableRecipe(), make_run(tmp_path / "broken", shapes_csv)) == expected
    assert any("damaged" in note for note in History(broken.folder).notes)
    assert epochs_of(broken.folder) == epochs_of(tmp_path / "whole")


def test_best_weights_are_kept_not_the_last(tmp_path):
    class Wanders(Recipe):
        def stages(self, run):
            self.model = torch.nn.Linear(1, 1)
            scores = iter([3.0, 1.0, 2.0])
            self.seen = []

            def evaluate():
                self.seen.append(self.model.weight.item())
                return {"val_loss": next(scores)}
            yield Stage("only", self.model, [torch.ones(1, 1)], lambda b: {"loss": self.model(b).sum()}, evaluate)

    recipe = Wanders()
    train(recipe, Run(tmp_path, Settings(epochs=3, device="cpu")))
    assert recipe.model.weight.item() == recipe.seen[1]


def test_later_stage_gets_the_trained_earlier_model_and_resume_skips_it(tmp_path):
    class TwoSteps(Recipe):
        def stages(self, run):
            self.trained = []
            for name in ("first", "second"):
                model = torch.nn.Linear(2, 1)

                def loss(batch, model=model, name=name):
                    self.trained.append(name)
                    return {"loss": ((model(batch) - 1) ** 2).mean()}

                def evaluate(model=model):
                    return {"val_loss": ((model(torch.ones(4, 2)) - 1) ** 2).mean()}
                yield Stage(name, model, [torch.ones(4, 2)], loss, evaluate)
                setattr(self, name, model)

        def finish(self, run):
            return {"test_sum": self.first.weight.sum() + self.second.weight.sum()}

    settings = Settings(epochs=3, device="cpu")
    first, second = TwoSteps(), TwoSteps()
    expected = train(first, Run(tmp_path / "a", settings))
    assert first.trained == ["first"] * 3 + ["second"] * 3

    (tmp_path / "a" / "checkpoints" / "second.last.pt").unlink()
    assert train(second, Run(tmp_path / "a", settings)) == expected
    assert second.trained == ["second"] * 3
    assert [s.name for s in History(tmp_path / "a").stages] == ["first", "second"]


def test_exploding_loss_is_reported(tmp_path, shapes_csv):
    run = make_run(tmp_path, shapes_csv, optimizer="sgd", learning_rate=10.0, grad_clip=0.0, weight_decay=10.0)
    with pytest.raises(Diverged):
        train(TableRecipe(), run)
    assert History(run.folder).stages[0].diverged


def test_resume_refuses_a_changed_dataset(tmp_path, shapes_csv):
    run = make_run(tmp_path / "run", shapes_csv)
    run.dataset("shapes")
    shapes_csv.write_text(shapes_csv.read_text() + "900,0,0,red,line\n")
    with pytest.raises(ValueError, match="has changed"):
        make_run(tmp_path / "run", shapes_csv).dataset("shapes")


def test_early_stopping(tmp_path, shapes_csv):
    run = make_run(tmp_path, shapes_csv, epochs=200, patience=2, learning_rate=0.01)
    train(TableRecipe(), run)
    stage = History(run.folder).stages[0]
    assert len(stage.finished) < 200 and stage.finished[-1]["stopped_early"] and stage.over


@pytest.mark.parametrize("values, message", [
    ({"epochs": 0}, "between 1 and"), ({"epochs": 2.5}, "whole number"), ({"learning_rate": "fast"}, "must be a number"),
    ({"learning_rate": float("nan")}, "between"), ({"epochs": float("nan")}, "whole number"),
    ({"optimizer": "magic"}, "one of"), ({"speed": 1}, "Unknown setting")])
def test_wrong_settings_are_explained(values, message):
    with pytest.raises(ValueError, match=message):
        Settings.from_dict(values)


def test_a_broken_recipe_file_is_reported_and_the_rest_still_load(tmp_path):
    (tmp_path / "bad.py").write_text("import nothing_like_this")
    (tmp_path / "good.py").write_text("from neuralforge import Recipe\nclass Mine(Recipe):\n    name = 'mine'\n")
    recipes, problems = load_recipes([tmp_path])
    assert list(recipes) == ["mine"] and "bad.py" in problems[0]


def test_log_replaced_by_a_resume_is_read_from_the_start(tmp_path):
    """Even when it has already grown past its old size."""
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"type": "note", "text": "old"}\n')
    history = History(tmp_path)
    (tmp_path / "new").write_text('{"type": "note", "text": "new"}\n' * 5)
    (tmp_path / "new").replace(path)
    assert history.refresh() and history.notes == ["new"]


def test_half_written_metrics_line_is_left_for_later(tmp_path):
    path = tmp_path / "metrics.jsonl"
    line = json.dumps({"type": "final", "metrics": {"test_loss": 1.0}})
    path.write_text(line[:10])
    history = History(tmp_path)
    assert history.final is None
    path.write_text(line + "\n")
    assert history.refresh() and history.final == {"test_loss": 1.0}


def test_watching_does_not_change_the_training(tmp_path):
    """Even when the pictures use random numbers and switch the model's mode."""
    class Watched(Recipe):
        looking = True

        def stages(self, run):
            model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Dropout(0.5), torch.nn.Linear(16, 1))
            data = [torch.randn(8, 4) for _ in range(5)]

            def watch():
                assert not model.training and not torch.is_grad_enabled()
                model.train()
                return [curve("Sine", torch.arange(2.0), torch.arange(2.0), model(torch.randn(2, 4)))]
            yield Stage("only", model, data, lambda b: {"loss": (model(b) - b.sum(1, keepdim=True)).square().mean()},
                        lambda: {"val_loss": model(torch.ones(1, 4)).item()}, watch=watch if self.looking else None)

    class Unwatched(Watched):
        looking = False

    runs = [Run(tmp_path / r.__name__, Settings(epochs=4, device="cpu")) for r in (Watched, Unwatched)]
    for recipe, run in zip((Watched, Unwatched), runs):
        train(recipe(), run)
    assert epochs_of(runs[0].folder) == epochs_of(runs[1].folder)
    assert {p["title"] for p in Recording(runs[0].folder).stages["only"][0]["pictures"]} == {"Sine", "How far each layer has moved"}


def test_a_mistake_in_the_pictures_does_not_stop_the_training(tmp_path):
    class Clumsy(Recipe):
        def stages(self, run):
            model = torch.nn.Linear(1, 1)
            yield Stage("only", model, [torch.ones(1, 1)], lambda b: {"loss": model(b).sum()}, lambda: {"val_loss": 1.0}, watch=lambda: 1 / 0)

    train(Clumsy(), Run(tmp_path, Settings(epochs=2, device="cpu")))
    assert "ZeroDivisionError" in History(tmp_path).notes[0]
