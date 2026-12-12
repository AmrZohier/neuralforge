"""Comparing models, and papers that know what is left to do. Runs are written by hand so their scores are known."""
import csv
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from neuralforge import assistant, draft
from neuralforge.compare import cautions, judge, learning_curve, methods, same_test
from neuralforge.files import write_json
from neuralforge.papers import PLACEHOLDER, SECTIONS, Paper, create_paper, next_step, options, papers, recap, start, steps, trainings, version_of
from neuralforge.recipe import load_recipes

RECIPES, _ = load_recipes()


def finished(workspace, name, scores, recipe="puzzle", first_seed=0, **changes):
    """One finished run per score."""
    settings = RECIPES[recipe].Settings.from_dict(changes).to_dict()
    runs = workspace.create_seeds(recipe, settings, range(first_seed, first_seed + len(scores)), name)
    metric = "test_solved" if recipe == "puzzle" else "test_accuracy"
    for run, score in zip(runs, scores):
        events = [{"type": "stage", "stage": "solver", "epochs": 18, "parameters": 1234, "monitor": "val_solved", "goal": "max", "reference": {},
                   "device": "cpu", "start_epoch": 1, "about": ""}]
        events += [{"type": "epoch", "stage": "solver", "epoch": e, "train": {"loss": 1 / e}, "val": {"val_solved": score * e / 2}, "best": True,
                    "seconds": 1.0} for e in (1, 2)]
        (run.folder / "metrics.jsonl").write_text("".join(json.dumps(e | {"time": time.time()}) + "\n" for e in events), encoding="utf-8")
        write_json(run.folder / "status.json", {"state": "finished", "updated": time.time(), "final": {metric: score}})
    return methods(workspace.runs())[0]


def by_id(paper, workspace):
    return {s.id: s for s in steps(paper, methods(workspace.runs()), RECIPES)}


# ---- comparing
def test_seeds_of_the_same_settings_are_one_method(workspace):
    finished(workspace, "A", [0.5, 0.6])
    finished(workspace, "B", [0.7], levels=2)
    found = methods(workspace.runs())
    assert {m.name: len(m.seeds) for m in found} == {"A": 2, "B": 1}


def test_repeating_a_seed_is_not_new_evidence(workspace):
    finished(workspace, "A", [0.5, 0.6])
    time.sleep(1.1)  # runs are dated to the second
    again = finished(workspace, "A", [0.7])
    assert sorted(again.score("test_solved").values) == [0.6, 0.7]


def test_a_clear_gap_is_told_from_luck(workspace):
    a = finished(workspace, "A", [0.90, 0.91, 0.92])
    b = finished(workspace, "B", [0.70, 0.71, 0.72], levels=2)
    c = finished(workspace, "C", [0.60, 0.95, 0.99], levels=4)
    d = finished(workspace, "D", [0.99], levels=5)
    assert judge(b, a, "test_solved").better is a
    assert not judge(a, c, "test_solved").clear
    assert "only one seed" in judge(a, d, "test_solved").words


def test_lower_wins_for_losses(workspace):
    a, b = finished(workspace, "A", [0.1, 0.11, 0.12]), finished(workspace, "B", [0.5, 0.51, 0.52], levels=2)
    for m in (a, b):
        for f in m.finals:
            f["test_loss"] = f["test_solved"]
    assert judge(a, b, "test_loss").better is a


def test_ranges_are_only_shown_when_they_mean_something(workspace):
    assert finished(workspace, "One", [0.5]).score("test_solved").text == "50.0%"
    assert finished(workspace, "Two", [0.3, 0.9], levels=2).score("test_solved").text == "60.0% (30.0% to 90.0%)"
    three = finished(workspace, "Three", [0.90, 0.95, 1.0], levels=4).score("test_solved")
    assert three.text == "95.0% ± 12.4" and three.high == 1.0


def test_different_tests_are_called_out(workspace):
    easy, hard = finished(workspace, "Easy", [0.9] * 3), finished(workspace, "Hard", [0.2] * 3, difficulty="hard")
    assert not same_test(easy, hard) and "not scored on the same" in cautions([easy, hard])[0]


def test_learning_curves_average_the_seeds(workspace):
    epochs, points = learning_curve(finished(workspace, "A", [0.4, 0.8]), "val_solved")
    assert epochs == [1, 2] and [round(p.mean, 6) for p in points] == [0.3, 0.6] and points[1].low == 0.4


# ---- planning
def test_models_are_planned_before_training_and_become_trained_ones(workspace):
    paper = create_paper(workspace, "Plan")
    paper.set_task("puzzle", {"puzzle": "sudoku4", "train_puzzles": 128}, [])
    offered = {o.method.name: o for o in options(paper, [], RECIPES)}
    assert {"NCM", "Token by token"} <= set(offered) and all(o.about for o in offered.values())
    for name in ("NCM", "Token by token"):
        paper.plan("puzzle", offered[name].method.settings, name)
    paper = Paper(paper.folder)
    found = trainings(paper, paper.chosen([]))
    assert [(t.method.name, t.done, t.wanted) for t in found] == [("NCM", 0, 3), ("Token by token", 0, 3)]
    assert found[0].seconds_left is None and by_id(paper, workspace)["models"].state == "done"

    finished(workspace, "Anything", [0.5, 0.6], **offered["NCM"].method.settings)
    ncm, tokens = trainings(paper, paper.chosen(methods(workspace.runs())))
    assert (ncm.method.name, ncm.done, ncm.missing.seeds) == ("NCM", 2, (2,))
    assert ncm.seconds_left == 2.0 and tokens.seconds_left == 6.0  # two epochs of a second each, three seeds
    start(workspace, ncm.missing)
    ncm, _ = trainings(paper, paper.chosen(methods(workspace.runs())))
    assert ncm.queued == 1 and not ncm.missing and ncm.to_go == 1


def test_changing_the_problem_keeps_the_models(workspace):
    paper = create_paper(workspace, "Plan")
    trained = finished(workspace, "Trained", [0.5], puzzle="sudoku4", levels=2)
    paper.choose(trained.key, True)
    paper.plan("puzzle", RECIPES["puzzle"].Settings.from_dict({"puzzle": "sudoku4", "levels": 5}).to_dict(), "Five rounds")
    paper.set("main", paper.chosen([trained])[1].key)
    paper.set_task("puzzle", {"puzzle": "maze"}, paper.chosen([trained]))
    assert [(m.name, m.settings["puzzle"], m.settings["levels"]) for m in paper.chosen([])] == [("Five rounds", "maze", 5), ("Trained", "maze", 2)]


# ---- what is left
def test_steps_follow_the_runs(workspace):
    paper = create_paper(workspace, "Mazes")
    ours = finished(workspace, "Ours", [0.9])
    paper.choose(ours.key, True)
    found = by_id(paper, workspace)
    assert found["question"].state == "todo" and found["models"].state == "todo"
    step = found[f"seeds:{ours.key}"]
    assert step.state == "todo" and step.plans[0].seeds == (1, 2) and step.plans[0].already == 1

    plan = step.plans[0]
    added = workspace.create_seeds(plan.recipe, plan.settings, plan.seeds, plan.name, already=plan.already)
    assert by_id(paper, workspace)[f"seeds:{ours.key}"].state == "doing"
    for run in added:
        write_json(run.folder / "status.json", {"state": "finished", "updated": time.time(), "final": {"test_solved": 0.91}})
    assert by_id(paper, workspace)[f"seeds:{ours.key}"].state == "done"


def test_a_failed_seed_is_replaced_not_repeated(workspace):
    ours = finished(workspace, "Ours", [0.9, 0.91, 0.92])
    write_json(ours.runs[0].folder / "status.json", {"state": "failed", "error": "x"})
    paper = create_paper(workspace, "P")
    paper.choose(ours.key, True)
    assert by_id(paper, workspace)[f"seeds:{ours.key}"].plans[0].seeds == (3,)


def test_parts_that_can_be_switched_off_become_steps_only_where_they_matter(workspace):
    paper = create_paper(workspace, "P")
    paper.choose(finished(workspace, "Ours", [0.9] * 3).key, True)
    found = by_id(paper, workspace)
    assert {"without:nested_dropout", "without:kmeans_start"} <= set(found)
    plan = found["without:nested_dropout"].plans[0]
    assert plan.settings["nested_dropout"] is False
    off = finished(workspace, "No nesting", [0.8] * 3, nested_dropout=False)
    paper.choose(off.key, True)
    found = by_id(paper, workspace)
    assert "without:nested_dropout" not in found and found[f"seeds:{off.key}"].state == "done"

    other = create_paper(workspace, "Q")
    other.choose(finished(workspace, "Tokens", [0.9] * 3, model="tokens").key, True)
    assert "without:nested_dropout" not in by_id(other, workspace)


def test_steps_can_be_skipped_and_own_steps_added(workspace):
    paper = create_paper(workspace, "P")
    paper.set("skipped", ["question"])
    paper.set("own", [{"text": "Email the lab", "done": False}])
    found = steps(paper, [], RECIPES)
    assert found[0].state == "skipped" and next_step(found).id == "models" and found[-1].title == "Email the lab"


def test_text_goes_stale_when_results_change_and_gaps_are_found(workspace):
    paper = create_paper(workspace, "P")
    ours = finished(workspace, "Ours", [0.9, 0.91, 0.92])
    paper.choose(ours.key, True)
    paper.write("Results", "It works [TODO: say why].", drafted_from=version_of([ours]))
    assert "1 gap" in by_id(paper, workspace)["write:Results"].why
    paper.write("Results", "It works.")
    assert by_id(paper, workspace)["write:Results"].state == "done"
    finished(workspace, "Ours", [0.2], first_seed=3)
    assert "results changed" in by_id(paper, workspace)["write:Results"].why


def test_where_was_i(workspace):
    paper = create_paper(workspace, "P")
    ours = finished(workspace, "Ours", [0.9])
    paper.choose(ours.key, True)
    paper.write("Method", "First, we")
    again = papers(workspace)[0]
    last = again.get("log")[-1]["when"]
    write_json(ours.runs[0].folder / "status.json", {"state": "finished", "updated": last + 60, "final": {"test_solved": 0.9}})
    again.set("deadline", time.strftime("%Y-%m-%d", time.localtime(last + 12 * 86400)))
    words = recap(again, again.chosen(methods(workspace.runs())), now=last + 2 * 86400)
    assert words == "You were last writing Method, 2 days ago. Since then, 1 training finished. The deadline is in 10 days."
    assert recap(create_paper(workspace, "New"), []) == ""


# ---- text and files
@pytest.fixture
def paper(workspace):
    paper = create_paper(workspace, "Concepts & mazes_2")
    paper.choose(finished(workspace, "Ours", [0.90, 0.91, 0.92]).key, True)
    paper.choose(finished(workspace, "Theirs", [0.70, 0.71, 0.72], model="tokens").key, True)
    return Paper(paper.folder)


def test_drafts_only_use_numbers_from_the_runs(workspace, paper):
    chosen = paper.chosen(methods(workspace.runs()))
    known = draft.facts(paper, chosen, RECIPES)
    for section in ("Experiments", "Results", "Limitations"):
        assert draft.unsupported(draft.first_draft(section, chosen, RECIPES), known + " 2 95") == []
    results = draft.first_draft("Results", chosen, RECIPES)
    assert "Ours reaches 91.0% ± 2.5" in results and "Ours beats Theirs by 20.0 points" in results
    assert "for up to 18 epochs" in draft.first_draft("Experiments", chosen, RECIPES)  # what was run, not the setting of 64


def test_invented_numbers_are_found():
    known = "Ours reaches 91.04% with 379,488 parameters"
    assert draft.unsupported("It reaches 91% (91.0%) with 379,488 parameters. [CITE: the 2019 paper]", known) == []
    assert draft.unsupported("It reaches 94.2% on 50,000 mazes, up from 91.1%.", known) == ["94.2", "50,000", "91.1"]


def test_claims_about_other_work_become_gaps():
    marked = draft.ask_for_sources("We solve 76.6% of mazes. While prior work has shown gains, none is matched. Others agree [CITE: who]. "
                                   "There is no benchmark for this.")
    assert marked == ("We solve 76.6% of mazes. While prior work has shown gains, none is matched [CITE: a source, or delete this claim]. "
                      "Others agree [CITE: who]. There is no benchmark for this [CITE: a source, or delete this claim].")
    assert len(PLACEHOLDER.findall(marked)) == 3


def test_export_writes_everything_it_refers_to(workspace, paper):
    chosen = paper.chosen(methods(workspace.runs()))
    for section in ("Experiments", "Results"):
        paper.write(section, draft.first_draft(section, chosen, RECIPES))
    folder = draft.export(paper, chosen, RECIPES)
    tex = (folder / "paper.tex").read_text(encoding="utf-8")
    assert r"\title{Concepts \& mazes\_2}" in tex and r"\textbf{[TODO: say where the data comes from]}" in tex
    for name in ("scores.pdf", "scores.png", "learning_curves.pdf", "results.tex", "settings.tex"):
        assert (folder / "figures" / name).stat().st_size > 100
    for used in ("figures/scores.pdf", "figures/results.tex", "figures/settings.tex"):
        assert used in tex
    labels = tex + "".join(p.read_text(encoding="utf-8") for p in (folder / "figures").glob("*.tex"))
    for wanted in re.findall(r"\\ref\{(.+?)\}", tex):
        assert rf"\label{{{wanted}}}" in labels
    with (folder / "figures" / "every_run.csv").open(encoding="utf-8-sig") as f:
        assert sorted(float(r["test_solved"]) for r in csv.DictReader(f)) == [0.70, 0.71, 0.72, 0.90, 0.91, 0.92]
    assert by_id(paper, workspace)["figures"].state == "done"


# ---- the AI, played by a small server so tests don't need one installed
@pytest.fixture
def ollama(monkeypatch):
    asked = []

    class Server(BaseHTTPRequestHandler):
        models = [{"name": "nomic-embed-text", "size": 3e8}, {"name": "qwen2.5-coder:7b", "size": 4.7e9}, {"name": "big", "size": 4e10},
                  {"name": "llama3.2:3b", "size": 2e9}, {"name": "qwen3:4b-instruct", "size": 2.5e9}]

        def do_GET(self):
            self._answer({"models": self.models})

        def do_POST(self):
            asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._answer({"message": {"content": "We "}}, {"message": {"content": "win."}, "done": True})

        def _answer(self, *pieces):
            self.send_response(200)
            self.end_headers()
            for piece in pieces:
                self.wfile.write(json.dumps(piece).encode() + b"\n")

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(assistant, "SERVER", f"http://127.0.0.1:{server.server_port}")
    yield Server, asked
    server.shutdown()


def test_the_assistant_picks_a_small_writing_model_and_leaves_a_busy_gpu_alone(ollama):
    server, asked = ollama
    assert assistant.find_model() == "qwen3:4b-instruct"
    assert "".join(assistant.write("qwen3:4b-instruct", "Results", SECTIONS["Results"], "facts", gpu_busy=True)) == "We win."
    assert asked[0]["options"]["num_gpu"] == 0
    server.models = [{"name": "nomic-embed-text", "size": 3e8}]
    with pytest.raises(assistant.Unavailable, match="ollama pull"):
        assistant.find_model()


def test_without_ollama_the_message_says_what_to_do(monkeypatch):
    monkeypatch.setattr(assistant, "SERVER", "http://127.0.0.1:9")
    with pytest.raises(assistant.Unavailable, match="ollama.com"):
        assistant.find_model()
