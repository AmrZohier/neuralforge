"""A model's code, saved as a project, has to give the same scores without the app."""
import json
import shutil
import subprocess
import sys

import pytest

from neuralforge import samples
from neuralforge.compare import methods
from neuralforge.files import write_json
from neuralforge.papers import create_paper
from neuralforge.project import export_code, folder_for, project_of, save
from neuralforge.recipe import PROJECT, load_recipes
from neuralforge.trainer import Run, train

RECIPES = load_recipes()[0]
PUZZLE = {"puzzle": "sudoku4", "train_puzzles": 128, "val_puzzles": 20, "test_puzzles": 20, "epochs": 2, "vocabulary_epochs": 2, "practice_epochs": 1}


def trained(workspace, recipe, **settings):
    chosen = RECIPES[recipe].Settings.from_dict(settings | {"device": "cpu"})
    run = workspace.create_run(recipe, chosen.to_dict(), settings.get("model", recipe))
    final = train(RECIPES[recipe](), Run(run.folder, chosen, run.info["datasets"]))
    write_json(run.folder / "status.json", {"state": "finished", "final": final})
    return final


def run_python(folder, *args):
    done = subprocess.run([sys.executable, *args], cwd=folder, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.fixture
def data(workspace, shapes_csv, tmp_path):
    workspace.add_dataset(shapes_csv)
    workspace.add_dataset(samples.make_shapes(tmp_path / "Pictures", each=15))
    workspace.add_dataset(samples.make_demand(tmp_path / "Demand.csv", days=20))


@pytest.mark.parametrize("recipe, settings", [
    ("table", {"dataset": "shapes", "target": "shape", "class_weights": True, "epochs": 3}),
    ("images", {"dataset": "Pictures", "model": "cnn", "image_size": 32, "mirror": True, "shift": 2, "epochs": 2}),
    ("series", {"dataset": "Demand", "model": "lstm", "target": "demand", "order_by": "time", "epochs": 2}),
    ("puzzle", PUZZLE), ("puzzle", PUZZLE | {"model": "tokens"})])
def test_the_saved_code_gives_the_same_scores(workspace, data, tmp_path, recipe, settings):
    final = trained(workspace, recipe, **settings)
    project = project_of(methods(workspace.runs()), "My project", RECIPES)
    folder = folder_for(tmp_path, project.title)
    assert save(project, folder) == ""
    assert not any("neuralforge" in text for text in project.files.values())

    name = next(iter(project.trained)).removeprefix("results/")
    run_python(folder, "train.py", f"configs/{name.removesuffix('-seed-0')}.json", "--device", "cpu")
    again = json.loads((folder / "runs" / name / "scores.json").read_text(encoding="utf-8"))["test"]
    assert again and again == {k: final[k] for k in again}
    assert "test_" in run_python(folder, "evaluate.py", f"results/{name}")
    if recipe != "puzzle":
        new = next((folder / "datasets").iterdir())
        run_python(folder, "predict.py", f"results/{name}", str(new))
        assert (folder / "predictions.csv").read_text(encoding="utf-8").startswith("example,prediction")
        assert (folder / "docs" / "architecture.md").exists()


def test_several_models_share_one_project_whose_own_tests_pass(workspace, data, tmp_path):
    for model in ("mlp", "residual_mlp"):
        trained(workspace, "table", dataset="shapes", target="shape", epochs=1, model=model)
    project = project_of(methods(workspace.runs()), "Two models", RECIPES)
    assert {"configs/mlp.json", "configs/residual-mlp.json", "models/mlp.py", "models/residual_mlp.py"} <= set(project.files)
    save(project, tmp_path / "two")
    assert "6 passed" in run_python(tmp_path / "two", "-m", "pytest", "-q")


def test_a_recipe_of_your_own_is_saved_with_the_loop_it_needs(workspace, tmp_path):
    (tmp_path / "recipes").mkdir()
    shutil.copy(PROJECT / "my_recipes" / "_template.py", tmp_path / "recipes" / "wave.py")
    recipes, _ = load_recipes([tmp_path / "recipes"])
    run = workspace.create_run("wave", recipes["wave"].Settings(epochs=2, device="cpu").to_dict(), "wave")
    project = project_of(methods([run]), "Wave", recipes)
    assert save(project, tmp_path / "saved") == ""
    assert "test_loss" in run_python(tmp_path / "saved", "train.py", "configs/wave.json")


def test_a_project_can_not_be_saved_inside_its_own_data(workspace, data, tmp_path):
    trained(workspace, "images", dataset="Pictures", model="mlp", image_size=16, epochs=1)
    project = project_of(methods(workspace.runs()), "Inside", RECIPES)
    with pytest.raises(ValueError, match="inside the data"):
        save(project, tmp_path / "Pictures" / "inside")


def test_a_paper_gets_one_project_for_each_kind_of_training(workspace, data):
    trained(workspace, "table", dataset="shapes", target="shape", epochs=1)
    trained(workspace, "puzzle", **PUZZLE)
    paper, chosen = create_paper(workspace, "My paper"), methods(workspace.runs())
    folder = export_code(paper, chosen, RECIPES)
    assert {p.name for p in folder.iterdir()} == {"table", "puzzle"}
    assert (folder / "puzzle" / "README.md").read_text(encoding="utf-8").startswith("# My paper")
    assert export_code(paper, chosen, RECIPES) != folder  # the first one may have been changed by hand
    with pytest.raises(ValueError, match="Choose the models"):
        export_code(paper, [], RECIPES)
