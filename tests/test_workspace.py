"""These start real training processes, the way the app does."""
import time

import psutil
import pytest

from neuralforge.files import read_json, write_json
from neuralforge.history import History
from neuralforge.workspace import ACTIVE


def wait_for(run, *states, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = run.status
        if status["state"] in states:
            return status
        assert status["state"] != "failed", status
        time.sleep(0.1)
    raise AssertionError(f"still {run.status} after {timeout} s\n{(run.folder / 'console.log').read_text()}")


@pytest.fixture
def new_run(workspace, shapes_csv):
    name = workspace.add_dataset(shapes_csv)

    def create(**changes):
        return workspace.create_run("table", {"dataset": name, "target": "shape", "epochs": 4, "hidden_size": 16, "device": "cpu",
                                              "patience": 0} | changes)
    return create


def test_run_trains_in_its_own_process(workspace, new_run):
    run = new_run()
    workspace.start(run)
    status = wait_for(run, "finished")
    assert status["final"]["test_accuracy"] > 0.4
    assert read_json(run.folder / "datasets.json")["shapes"]["sha256"]


def test_stop_then_resume(workspace, new_run):
    run = new_run(epochs=100_000, batch_size=4)
    workspace.start(run)
    wait_for(run, "running")
    while not (history := History(run.folder)).stages or not history.stages[0].finished:
        time.sleep(0.1)
    with pytest.raises(ValueError, match="already running"):
        workspace.start(run)
    workspace.stop(run)
    wait_for(run, "stopped")
    reached = len(History(run.folder).stages[0].finished)

    run.info["settings"]["epochs"] = reached + 2
    write_json(run.folder / "run.json", run.info)
    workspace.start(run)
    wait_for(run, "finished")
    assert [e["epoch"] for e in History(run.folder).stages[0].finished] == list(range(1, reached + 3))


def test_killed_process_is_reported_not_shown_as_running(workspace, new_run):
    run = new_run(epochs=100_000)
    workspace.start(run)
    pid = wait_for(run, "running")["pid"]
    psutil.Process(pid).kill()
    psutil.wait_procs([psutil.Process(pid)] if psutil.pid_exists(pid) else [], timeout=10)
    assert run.status["state"] == "failed" and "unexpectedly" in run.status["error"]


def test_queue_runs_one_at_a_time_oldest_first(workspace, new_run):
    first, second = new_run(), new_run()
    assert workspace.start_next().id == first.id
    assert workspace.start_next() is None
    wait_for(first, "finished")
    assert workspace.start_next().id == second.id
    wait_for(second, "finished")


def test_queued_run_can_be_taken_out_and_put_back(workspace, new_run):
    run = new_run()
    workspace.stop(run)
    assert run.status["state"] == "stopped" and workspace.start_next() is None
    workspace.requeue(run)
    assert run.status["state"] == "queued"


def test_mistake_in_settings_gives_a_readable_error(workspace, new_run):
    run = new_run(target="nope")
    workspace.start(run)
    while run.status["state"] in ACTIVE:
        time.sleep(0.1)
    assert run.status["error"] == "There is no column called 'nope' in shapes.csv"


def test_dataset_names_cannot_silently_change_file(workspace, shapes_csv, tmp_path):
    workspace.add_dataset(shapes_csv)
    other = tmp_path / "other" / "shapes.csv"
    other.parent.mkdir()
    other.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="already a dataset"):
        workspace.add_dataset(other)
    workspace.remove_dataset("shapes")
    assert shapes_csv.exists() and workspace.datasets == {}
