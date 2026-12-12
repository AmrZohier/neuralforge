"""Uses the app the way a person would, with real clicks and a real training process, but without showing a window."""
import os
import shutil
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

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
    editors = window.new_page._editors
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
    assert window.list.item(0).text() == "shapes shape"
    results = window.run_page._results
    assert "Accuracy, test set" in [results.item(r, 0).text() for r in range(results.rowCount())]


def test_training_survives_closing_the_app_and_can_be_stopped_and_resumed(app, open_window, workspace, shapes_csv):
    workspace.add_dataset(shapes_csv)
    run = workspace.create_run("table", {"dataset": "shapes", "target": "shape", "epochs": 100_000, "patience": 0, "device": "cpu"})
    first = open_window()
    wait(app, lambda: run.status["state"] == "running")
    first.close()
    first.deleteLater()

    window = open_window()
    wait(app, lambda: window.run_page._history.stages and window.run_page._history.stages[0].finished)
    click(window.run_page, "Stop")
    wait(app, lambda: state(window) == "stopped")
    reached = len(History(run.folder).stages[0].finished)
    window.tick()
    click(window.run_page, "Resume")
    wait(app, lambda: len(History(run.folder).stages[0].finished) > reached + 1)


def test_hint_button_fills_in_the_fix(app, open_window, workspace, shapes_csv):
    workspace.add_dataset(shapes_csv)
    workspace.create_run("table", {"dataset": "shapes", "target": "shape", "optimizer": "sgd", "learning_rate": 10.0, "grad_clip": 0.0,
                                   "weight_decay": 10.0, "device": "cpu"}, name="boom")
    window = open_window()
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
    window.new_page._editors["epochs"].setValue(1)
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
    workspace.create_seeds("puzzle", PUZZLE, [0], "puzzle")
    window = open_window()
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
    editors = window.new_page._editors
    assert editors["codebook"].isVisibleTo(window) and not editors["fair_match"].isVisibleTo(window)
    editors["model"].setCurrentText("tokens")
    assert not editors["codebook"].isVisibleTo(window) and editors["fair_match"].isVisibleTo(window)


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
    click(page, "Train 2 more")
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
