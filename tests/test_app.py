"""Uses the app the way a person would, with real clicks and a real training process, but without showing a window."""
import os
import shutil
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QObject, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QPushButton, QWidget

from neuralforge import architectures, samples
from neuralforge.app import papers_page
from neuralforge.app.window import MainWindow
from neuralforge.files import read_json
from neuralforge.history import History
from neuralforge.papers import papers
from neuralforge.recipe import PROJECT, load_recipes
from neuralforge.trainer import Run, train

PUZZLE = load_recipes()[0]["puzzle"].Settings.from_dict(
    {"puzzle": "sudoku4", "train_puzzles": 128, "val_puzzles": 20, "test_puzzles": 20, "epochs": 2, "vocabulary_epochs": 2, "device": "cpu"}).to_dict()


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def open_window(app, workspace, tmp_path):
    windows = []

    def create():
        window = MainWindow(workspace, QSettings(str(tmp_path / "window.ini"), QSettings.Format.IniFormat))
        window.show()
        windows.append(window)
        return window
    yield create
    for window in windows:
        window.close()
    for run in workspace.runs():
        workspace.stop(run)


def wait(app, condition, timeout=60):
    deadline = time.time() + timeout
    while not condition():
        assert time.time() < deadline, "timed out"
        app.processEvents()
        time.sleep(0.01)


def click(page, text):
    QApplication.processEvents()  # new buttons only appear after a layout pass
    QTest.mouseClick(next(b for b in page.findChildren(QPushButton) if b.text() == text and b.isVisible()), Qt.MouseButton.LeftButton)


def state(window):
    return window.run_page.run.status["state"]


def test_first_run_from_data_to_result(app, open_window, shapes_csv):
    window = open_window()
    assert window.pages.currentWidget() is window.data_page
    window.data_page.add(shapes_csv)
    wait(app, lambda: window.data_page._columns.rowCount() == 5)

    click(window.data_page, "Train on this")
    editors = window.new_page.form.editors
    assert editors["target"].currentText() == "shape"
    editors["device"].setCurrentText("cpu")
    editors["epochs"].setValue(3)
    editors["learning_rate"].setText("fast")
    click(window.new_page, "Start training")
    assert window.new_page._problem.text() == "Learning rate must be a number, not 'fast'"
    editors["learning_rate"].setText("0.003")
    click(window.new_page, "Start training")

    wait(app, lambda: state(window) == "finished")
    window.tick()
    assert "After 3 epochs" in window.run_page._now.text()
    results = window.run_page._results
    assert "Accuracy, test set" in [results.item(r, 0).text() for r in range(results.rowCount())]
    assert not window._now.isVisible()  # its page is open, so there is nothing left to point at
    click(window.run_page, "Trainings")
    assert window.pages.currentWidget() is window.runs_page and window.runs_page.list.item(0).text() == "shapes shape"


def test_training_survives_closing_the_app_and_can_be_stopped_and_resumed(app, open_window, workspace, shapes_csv):
    workspace.add_dataset(shapes_csv)
    run = workspace.create_run("table", {"dataset": "shapes", "target": "shape", "epochs": 100_000, "patience": 0, "device": "cpu"})
    first = open_window()
    wait(app, lambda: run.status["state"] == "running")
    first.close()
    first.deleteLater()

    window = open_window()
    window.show_run(run)
    wait(app, lambda: window.run_page._history.stages and window.run_page._history.stages[0].finished)
    click(window.run_page, "Stop")
    wait(app, lambda: state(window) == "stopped")
    reached = len(History(run.folder).stages[0].finished)
    window.tick()
    click(window.run_page, "Resume")
    wait(app, lambda: len(History(run.folder).stages[0].finished) > reached + 1)


def test_hint_button_fills_in_the_fix(app, open_window, workspace, shapes_csv):
    workspace.add_dataset(shapes_csv)
    run = workspace.create_run("table", {"dataset": "shapes", "target": "shape", "optimizer": "sgd", "learning_rate": 10.0, "grad_clip": 0.0,
                                   "weight_decay": 10.0, "device": "cpu"}, name="boom")
    window = open_window()
    window.show_run(run)
    wait(app, lambda: state(window) == "failed")
    window.tick()
    click(window.run_page, "Set up a run with this fix")
    assert window.new_page.values()["learning_rate"] == "0.01"
    assert window.new_page.values()["optimizer"] == "sgd"
    assert "Changed by the hint. It was 10.0." in [x.text() for x in window.new_page.findChildren(QLabel)]


def test_repeating_queues_one_run_per_seed(app, open_window, workspace, shapes_csv):
    workspace.add_dataset(shapes_csv)
    window = open_window()
    window._timer.stop()
    window.show_new_run()
    window.new_page.form.editors["epochs"].setValue(1)
    window.new_page._repeats.setValue(3)
    click(window.new_page, "Start training")
    assert [r.info["settings"]["seed"] for r in reversed(workspace.runs())] == [0, 1, 2]


def test_template_recipe_works(tmp_path):
    shutil.copy(PROJECT / "my_recipes" / "_template.py", tmp_path / "wave.py")
    recipes, problems = load_recipes([tmp_path])
    assert not problems
    recipe = recipes["wave"]
    run = Run(tmp_path / "run", recipe.Settings(epochs=30, batch_size=64, learning_rate=0.01, device="cpu"))
    final = train(recipe(), run)
    assert final["test_loss"] < 0.1 < History(run.folder).stages[0].reference["val_loss"]
    assert read_json(run.folder / "datasets.json") is None


def test_the_pictures_can_be_watched_and_replayed(app, open_window, workspace):
    run, = workspace.create_seeds("puzzle", PUZZLE, [0], "puzzle")
    window = open_window()
    window.show_run(run)
    wait(app, lambda: state(window) == "finished")
    window.tick()
    watch = window.run_page._watch
    assert [watch._stage.itemText(i) for i in range(watch._stage.count())] == ["Stage: vocabulary", "Stage: solver", "Final test"]
    watch._stage.setCurrentIndex(1)
    assert [v.kind for v in watch._views] == ["boards", "boards", "bars"]
    watch._slider.setValue(0)
    assert watch._when.text() == "Before learning"
    click(window.run_page, "Replay")
    wait(app, lambda: watch._slider.value() == watch._slider.maximum() and not watch._timer.isActive())


def test_settings_that_do_nothing_are_hidden(app, open_window, workspace):
    window = open_window()
    window.show_new_run(recipe="puzzle")
    form = window.new_page.form
    hidden = lambda: {name for name in ("codebook", "fair_match") if form.editors[name].parentWidget().isHidden()}
    assert hidden() == {"fair_match"}
    form.editors["model"].setCurrentText("tokens")
    assert hidden() == {"codebook"}


def test_from_comparison_to_paper(app, open_window, workspace, monkeypatch):
    for model in ("concepts", "tokens"):
        workspace.create_seeds("puzzle", PUZZLE | {"model": model}, [0], model)
    window = open_window()
    wait(app, lambda: all(r.status["state"] == "finished" for r in workspace.runs()))
    click(window, "Compare")
    assert len(window.compare_page._picked) == 2 and "only one seed" in window.compare_page._verdicts.text()

    monkeypatch.setattr(papers_page.QInputDialog, "getText", lambda *args: ("Mazes", True))
    click(window.compare_page, "Start a paper with these")
    page = window.papers_page
    assert window.pages.currentWidget() is page and len(page._chosen()) == 2
    window._timer.stop()
    page._save_seeds(2)
    click(page, "Train all 2")
    assert sum(r.status["state"] == "queued" for r in workspace.runs()) + sum(r.status["state"] in ("starting", "running") for r in workspace.runs()) == 2

    writing = page.writing
    page.tabs.setCurrentWidget(writing)
    writing.go_to("Results")
    writing.editor.setPlainText("My own words.")
    click(page, "Draft it from the results")
    assert writing.editor.toPlainText() == "My own words."  # offered, not imposed
    click(page, "Use this text")
    writing.editor.insertPlainText("Typed last. ")
    window.close()
    assert "Typed last." in papers(workspace)[0].text("Results")


def test_a_paper_is_planned_before_anything_is_trained(app, open_window, workspace, monkeypatch):
    window = open_window()
    window._timer.stop()
    monkeypatch.setattr(papers_page.QInputDialog, "getText", lambda *args: ("Sudoku", True))
    click(window, "Papers")
    page = window.papers_page
    click(page, "Start a paper")
    page._question.setText("Does NCM solve Sudoku with fewer rounds?")
    page._save_question()
    click(page, "Choose models")
    chooser = page.choosing
    chooser._recipe.setCurrentIndex(chooser._recipe.findData("puzzle"))
    chooser._another_recipe()
    chooser._task.editors["puzzle"].setCurrentText("sudoku4")
    for name in ("NCM", "Token by token"):
        next(b for b in chooser.findChildren(QCheckBox) if b.accessibleName() == name).setChecked(True)
    click(chooser, "Done")
    assert [m.name for m in page._chosen()] == ["NCM", "Token by token"]
    assert all(m.settings["puzzle"] == "sudoku4" for m in page._chosen()) and not workspace.runs()
    assert page.plan._trainings_title.text() == "0 of 6 trainings done"

    monkeypatch.setattr(workspace, "start_next", lambda: None)
    click(page, "Train all 6")
    assert [r.status["state"] for r in workspace.runs()] == ["queued"] * 6
    assert {r.info["settings"]["puzzle"] for r in workspace.runs()} == {"sudoku4"}
    assert page.plan._next_title.text() == "Your models are training"


def test_the_result_of_a_training_waits_on_every_page_until_it_is_seen(app, open_window, workspace):
    workspace.create_seeds("puzzle", PUZZLE, [0], "puzzle")
    window = open_window()
    wait(app, lambda: window._now._look.text() == "See why")
    assert window._now.isVisible() and "puzzle is finished" in window._now._name.text()
    click(window, "See why")
    assert window.pages.currentWidget() is window.run_page and not window._now.isVisible()


def test_a_model_is_added_from_the_new_training_page(app, open_window, workspace, tmp_path, monkeypatch):
    monkeypatch.setattr(architectures, "OWN", tmp_path / "my_models")
    workspace.add_dataset(samples.make_demand(tmp_path / "Demand.csv", days=10))
    window = open_window()
    window.show_new_run(recipe="series", settings={"dataset": "Demand", "target": "demand"})
    page, editor = window.new_page, window.editor
    page._model.setCurrentIndex(page._model.count() - 1)  # Add a model…
    page._model.activated.emit(page._model.currentIndex())
    assert window.pages.currentWidget() is editor
    editor._name.setText("Conv then LSTM")
    while editor._layers:
        editor.remove_layer(0)
    for layer in ("conv", "lstm"):
        editor.add_layer(layer)
    click(editor, "Save the model")
    wait(app, lambda: window.pages.currentWidget() is page)
    assert page.values()["model"] == "conv_then_lstm" and page.values()["target"] == "demand"

    window.show_models("conv_then_lstm")
    assert window.models_page._change.text() == "Change"
    run = workspace.create_run("series", {"model": "conv_then_lstm"})
    window.show_models("conv_then_lstm")
    assert window.models_page._change.text() == "Copy and change"  # its results must keep the code they came from
    shutil.rmtree(run.folder)


def test_code_is_only_run_when_asked_and_mistakes_stay_out(app, open_window, tmp_path, monkeypatch):
    monkeypatch.setattr(architectures, "OWN", tmp_path / "my_models")
    window = open_window()
    window._edit_model("table")
    editor, mark = window.editor, tmp_path / "ran"
    editor._name.setText("Pasted")
    editor._code.setPlainText(f"from pathlib import Path\nfrom torch import nn\nPath({str(mark)!r}).touch()\n\nclass Net(nn.Module):\n    def forward(self, x):\n        return x\n")
    assert editor._by_hand and not editor._pause.isActive() and not mark.exists()
    click(editor, "Save the model")
    wait(app, lambda: editor._trial)
    assert mark.exists() and editor._trial.problem and not (tmp_path / "my_models").exists()


def test_the_code_tab_shows_the_project(app, open_window, workspace, shapes_csv):
    workspace.add_dataset(shapes_csv)
    workspace.create_run("table", {"dataset": "shapes", "target": "shape", "model": "residual_mlp"}, "mine")
    window = open_window()
    window._timer.stop()
    window.show_run(workspace.runs()[0])
    page = window.run_page
    page._tabs.setCurrentWidget(page._code)
    assert "class ResidualMLP" in page._code._code.toPlainText()
    page._code._select("README.md")
    assert page._code._code.toPlainText().startswith("# mine")


def test_nothing_flickers_while_training(app, open_window, workspace, shapes_csv):
    """A tick updates what is there. It never opens a window, and doesn't build the page again."""
    workspace.add_dataset(shapes_csv)
    settings = load_recipes()[0]["table"].Settings(epochs=100_000, patience=0, device="cpu", dataset="shapes", target="shape")
    run = workspace.create_run("table", settings.to_dict())
    window = open_window()
    window.show_run(run)
    wait(app, lambda: window.run_page._history.stages and len(window.run_page._history.stages[0].finished) > 3)

    class Spy(QObject):
        opened, built = [], []

        def eventFilter(self, thing, event):
            if isinstance(thing, QWidget):
                if event.type() == QEvent.Type.Show and thing.isWindow():
                    self.opened.append(thing)
                if event.type() == QEvent.Type.Polish:
                    self.built.append(thing)
            return False
    spy = Spy()
    app.installEventFilter(spy)
    epochs = len(window.run_page._history.stages[0].finished)
    for _ in range(10):
        window.tick()
        wait(app, lambda: True)
        time.sleep(0.05)
    app.removeEventFilter(spy)
    assert len(window.run_page._history.stages[0].finished) > epochs
    assert not spy.opened and len(spy.built) < 30
