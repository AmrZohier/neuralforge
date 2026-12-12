"""Papers in progress: what each one asks, which models it compares, and what is left to do.

Models are planned first and trained later. A plan and its runs share a key, so a planned model turns into a trained one
by itself.

The to-do list is never stored. It is worked out from the runs, figures and text each time, so it is always true: train
a seed and its step ticks itself, change a result and the sentences written about the old one come back as work.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path

from .compare import ENOUGH_SEEDS, Method, judge, lower_is_better, main_metric, method_key, planned, same_test, usual_seconds
from .files import read_json, write_json
from .recipe import Recipe, applies, complete, label_of, phrase, shown
from .workspace import ACTIVE, RunRecord, Workspace

A_BREAK = 600  # seconds away before "where was I" is worth answering
PLENTY_OF_SEEDS = 10  # still no clear winner after this many seeds is itself the answer
PLACEHOLDER = re.compile(r"\[(?:CITE|TODO)[^\]]*\]")
SECTIONS = {
    "Abstract": "The whole paper in five sentences: the problem, the gap, what you did, what you found, why it matters. Easiest to write last.",
    "Introduction": "What problem is this, who has it, what do existing methods miss, and what does this paper add?",
    "Related work": "Which earlier papers does this build on or compete with, and how is it different? Cite only papers you have read.",
    "Method": "How does it work? Enough detail that someone could build it again without asking you.",
    "Experiments": "The data, the models compared, how they were trained, and how they were scored.",
    "Results": "What happened, with the numbers and how sure they are.",
    "Limitations": "Where might this not hold? Reviewers will ask, so say it first.",
    "Conclusion": "What should the reader remember, and what comes next?",
}
FROM_RESULTS = ("Experiments", "Results", "Limitations")  # sections whose first draft needs no AI, only the runs
WRITING_ORDER = ("Method", "Experiments", "Results", "Limitations", "Introduction", "Related work", "Conclusion", "Abstract")


@dataclass(frozen=True)
class Plan:
    """Runs that would finish a step."""

    recipe: str
    settings: dict
    seeds: tuple[int, ...]
    name: str
    already: int = 0
    resume: tuple[str, ...] = ()  # stopped runs to carry on with, by id

    @property
    def size(self) -> int:
        return len(self.seeds) + len(self.resume)


@dataclass(frozen=True)
class Step:
    id: str
    group: str
    title: str
    why: str
    state: str  # todo, doing (runs are on their way), done, skipped
    button: str = ""
    plans: tuple[Plan, ...] = ()
    goto: str = ""  # where in the paper to do it: question, models, figures, or a section's name


@dataclass(frozen=True)
class Training:
    """How far one of the paper's models is."""

    method: Method
    wanted: int  # seeds
    done: int
    running: RunRecord | None
    queued: int
    missing: Plan | None  # what still has to be started
    seconds_left: float | None  # None until something like it has been trained
    share: float  # of the running one that is done

    @property
    def to_go(self) -> int:
        return self.wanted - self.done


@dataclass(frozen=True)
class Option:
    """A model the paper could include."""

    method: Method
    about: str


class Paper:
    def __init__(self, folder: Path):
        self.folder = folder
        self._data: dict = {"name": folder.name, "question": "", "notes": "", "deadline": "", "recipe": "", "task": {}, "seeds": ENOUGH_SEEDS,
                            "plans": {}, "methods": [], "main": "", "own": [], "skipped": [],
                            "log": [], "figures_of": "", "drafted_from": {}} | read_json(folder / "paper.json", {})

    @property
    def name(self) -> str:
        return self._data["name"]

    def get(self, what: str):
        return self._data[what]

    def set(self, what: str, value, log: str = "") -> None:
        self._data[what] = value
        self._save(log)

    def note(self, log: str) -> None:
        self._save(log)

    def _save(self, log: str) -> None:
        """`log` says what the user was doing, for `recap`. Doing the same thing again only moves its time."""
        if log:
            entries = self._data["log"]
            if entries and entries[-1]["what"] == log:
                entries.pop()
            self._data["log"] = [*entries[-99:], {"when": time.time(), "what": log}]
        write_json(self.folder / "paper.json", self._data)

    def text(self, section: str) -> str:
        path = self._section_file(section)
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def write(self, section: str, text: str, drafted_from: str = "") -> None:
        """Save a section. `drafted_from` is the version of the results it describes, when it was drafted from them."""
        if text == self.text(section) and not drafted_from:
            return
        path = self._section_file(section)
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if drafted_from:
            self._data["drafted_from"][section] = drafted_from
        self._save(f"writing {section}")

    def _section_file(self, section: str) -> Path:
        return self.folder / "sections" / f"{section.lower().replace(' ', '_')}.md"

    # ---- what it compares
    def chosen(self, every: list[Method]) -> list[Method]:
        """The paper's models, trained or only planned, the one it is about first."""
        trained, plans, found = {m.key: m for m in every}, self._data["plans"], []
        for key in self._data["methods"]:
            if key in trained:
                found.append(replace(trained[key], title=plans[key]["name"] if key in plans else ""))
            elif key in plans:
                found.append(planned(plans[key]["recipe"], plans[key]["settings"], plans[key]["name"]))
        return sorted(found, key=lambda m: m.key != self._data["main"])

    def plan(self, recipe: str, settings: dict, name: str) -> str:
        """Include a model, whether or not it has been trained. Returns its key."""
        key = method_key(recipe, settings)
        self._data["plans"][key] = {"recipe": recipe, "settings": settings, "name": name}
        if key not in self._data["methods"]:
            self.choose(key, True)
        else:
            self._save("")
        return key

    def choose(self, key: str, on: bool) -> None:
        keys = [k for k in self._data["methods"] if k != key] + ([key] if on else [])
        self._data["methods"] = keys
        if self._data["main"] not in keys:
            self._data["main"] = keys[0] if keys else ""
        self._save("choosing the models to compare")

    def set_task(self, recipe: str, task: dict, chosen: list[Method]) -> None:
        """What every model is trained and tested on. The `chosen` models move to the new task; a different recipe starts the
        list again. Nothing that was trained is lost: it stays in Compare."""
        main = self._data["main"]
        self._data |= {"recipe": recipe, "task": task, "methods": [], "main": "", "plans": {}}
        for m in chosen:
            if m.recipe == recipe:
                key = self.plan(recipe, m.settings | task, m.name)
                if m.key == main:
                    self._data["main"] = key
        self._save("choosing what to test on")


def task_of(paper: Paper, chosen: list[Method], recipes: dict[str, type[Recipe]]) -> tuple[str, dict]:
    """The recipe and the data settings every model in the paper shares."""
    if paper.get("recipe") in recipes:
        return paper.get("recipe"), paper.get("task")
    if chosen and chosen[0].recipe in recipes:
        fields = recipes[chosen[0].recipe].Settings.__dataclass_fields__
        return chosen[0].recipe, {k: v for k, v in chosen[0].settings.items() if k in fields and fields[k].metadata["group"] == "Data"}
    return "", {}


def options(paper: Paper, every: list[Method], recipes: dict[str, type[Recipe]]) -> list[Option]:
    """Every model the paper could compare on its task: the recipe's ready-made ones, the user's own, and what is already
    trained. Needs no runs at all."""
    chosen = paper.chosen(every)
    name, task = task_of(paper, chosen, recipes)
    if not name:
        return []
    trained, found = {m.key: m for m in every}, {}
    for model in recipes[name].models:
        m = planned(name, complete(recipes[name], task | model.settings), model.name)
        found[m.key] = Option(replace(trained[m.key], title=model.name) if m.key in trained else m, model.about)
    for m in chosen:
        about = found[m.key].about if m.key in found else _in_short(m, name, task, recipes)
        found[m.key] = Option(m, about)
    reference = next(iter(found.values())).method
    for m in every:
        if m.key not in found and m.finished and same_test(reference, m):
            found[m.key] = Option(m, _in_short(m, name, task, recipes))
    return list(found.values())


def _in_short(m: Method, recipe: str, task: dict, recipes: dict[str, type[Recipe]]) -> str:
    """What sets a model apart from the recipe's usual settings."""
    if m.recipe != recipe:
        return recipes[m.recipe].title if m.recipe in recipes else m.recipe
    fields, model = recipes[recipe].Settings.__dataclass_fields__, m.settings.get("model")
    usual, which = complete(recipes[recipe], task | ({"model": model} if model else {})), f"{shown(fields['model'], model)}. " if model else ""
    changed = [f"{phrase(fields[k])} {shown(fields[k], v)}" for k, v in m.settings.items()
               if k in fields and fields[k].metadata["group"] != "Data" and v != usual.get(k) and applies(fields[k], m.settings)]
    return which + (f"Usual settings, but {', '.join(changed)}." if changed else "The usual settings.")


def models_in_use(workspace: Workspace) -> set[str]:
    """The files of models that a training or a paper refers to. Changing one would leave results without their code."""
    used = [r.info["settings"] for r in workspace.runs()] + [p["settings"] for paper in papers(workspace) for p in paper.get("plans").values()]
    return {s["model"] for s in used if "model" in s}


def papers(workspace: Workspace) -> list[Paper]:
    """The one worked on last comes first."""
    found = [Paper(p.parent) for p in (workspace.root / "papers").glob("*/paper.json")]
    return sorted(found, key=lambda p: p.get("log")[-1]["when"], reverse=True)


def create_paper(workspace: Workspace, name: str) -> Paper:
    base = re.sub(r"[^\w-]+", "-", name).strip("-").lower()[:60] or "paper"
    folder, n = workspace.root / "papers" / base, 2
    while folder.exists():
        folder, n = folder.with_name(f"{base}-{n}"), n + 1
    folder.mkdir(parents=True)
    paper = Paper(folder)
    paper.set("name", name, "starting the paper")
    return paper


def version_of(chosen: list[Method]) -> str:
    """Changes whenever the results a paper reports change."""
    results = [[m.key, sorted(r.id for r in m.finished)] for m in chosen]
    return hashlib.sha256(json.dumps(results).encode()).hexdigest()[:12]


# ---- training
def trainings(paper: Paper, chosen: list[Method]) -> list[Training]:
    """How many trainings each model still needs, and how long that should take."""
    times = {m.key: usual_seconds(m) for m in chosen}
    found = []
    for m in chosen:
        active = [r for r in m.runs if r.status["state"] in ACTIVE]
        queued = sum(r.status["state"] == "queued" for r in m.runs)
        wanted = max(paper.get("seeds"), len(m.seeds) + len(active) + queued)
        missing = wanted - len(m.seeds) - len(active) - queued
        like_it = [times[o.key] for o in chosen if times[o.key] and same_test(m, o)]
        each = times[m.key] or (sum(like_it) / len(like_it) if like_it else None)
        left = None if each is None else each * (missing + queued) + sum(max(0.0, each - _spent(m, r)) for r in active)
        found.append(Training(m, wanted, len(m.seeds), active[0] if active else None, queued, _more_seeds(m, missing) if missing else None, left,
                              _share(m, active[0], each) if active else 0.0))
    return found


def _spent(m: Method, run: RunRecord) -> float:
    history = m.history(run)
    history.refresh()
    return sum(e["seconds"] for s in history.stages for e in s.finished)


def _share(m: Method, run: RunRecord, usual: float | None) -> float:
    """How much of a running training is done. Without an earlier one to go by, only its current stage is known."""
    if usual:
        return min(_spent(m, run) / usual, 0.99)
    stages = m.history(run).stages
    return min(stages[-1].progress / stages[-1].epochs, 0.99) if stages else 0.0


def start(workspace: Workspace, plan: Plan) -> None:
    """Queue the runs of a plan."""
    for run in workspace.runs():
        if run.id in plan.resume:
            workspace.requeue(run)
    workspace.create_seeds(plan.recipe, plan.settings, plan.seeds, plan.name, already=plan.already)


# ---- what is left
def steps(paper: Paper, every: list[Method], recipes: dict[str, type[Recipe]]) -> list[Step]:
    chosen = paper.chosen(every)
    own = [Step(f"own:{i}", "Your own", item["text"], "", "done" if item["done"] else "todo") for i, item in enumerate(paper.get("own"))]
    found = [*_planning(paper, chosen), *_training(paper, chosen, recipes), *_figures(paper, chosen), *_writing(paper, chosen), *own]
    skipped = paper.get("skipped")
    return [Step(s.id, s.group, s.title, s.why, "skipped") if s.id in skipped and s.state == "todo" else s for s in found]


def next_step(found: list[Step]) -> Step | None:
    return next((s for s in found if s.state == "todo"), None)


def _planning(paper: Paper, chosen: list[Method]) -> list[Step]:
    found = [Step("question", "Plan", "Write down the question", "One sentence the results will answer. It decides which experiments matter.",
                  "done" if paper.get("question").strip() else "todo", "Write it", goto="question"),
             Step("models", "Plan", "Choose at least two models to compare", "A score means little on its own. Readers want to know what it is better than.",
                  "done" if len(chosen) > 1 else "todo", "Choose models", goto="models")]
    if len(chosen) > 1:
        fair = all(same_test(chosen[0], m) for m in chosen[1:])
        found.append(Step("same_test", "Plan", "Score every model on the same test", "They all use the same test examples." if fair else
                          "Some models are scored on different examples, so their scores can't be compared.", "done" if fair else "todo",
                          "Choose models", goto="models"))
    return found


def _training(paper: Paper, chosen: list[Method], recipes: dict[str, type[Recipe]]) -> list[Step]:
    found = []
    for t in trainings(paper, chosen):
        m, waiting = t.method, t.queued + bool(t.running)
        if not t.to_go:
            state, why = "done", f"{t.done} of {t.wanted} trained."
        elif waiting:
            state, why = "doing", f"{t.done} of {t.wanted} trained, {waiting} on the way."
        else:
            state, why = "todo", f"{t.done} of {t.wanted} trained. One training can be lucky, so papers report the average of several."
        found.append(Step(f"seeds:{m.key}", "Train", f"Train {m.name} {t.wanted} time{'s' if t.wanted > 1 else ''}", why, state,
                          f"Train {t.to_go}", (t.missing,) if t.missing else ()))
    done = [m for m in chosen if m.finished]
    if len(done) > 1:
        found.append(_difference(done))
    return found + _ablations(paper, chosen, recipes)


def _difference(done: list[Method]) -> Step:
    """Whether the paper's model really differs from the strongest other one."""
    def step(state: str, why: str, button: str = "Choose models", plans: tuple[Plan, ...] = (), goto: str = "models") -> Step:
        return Step("difference", "Train", "Settle which model is better", why, state, button, plans, goto)

    metric = main_metric(done)
    if not metric:
        return step("todo", "These models don't report a score in common.")
    ours, *others = done
    rival = sorted(others, key=lambda m: m.score(metric).mean, reverse=not lower_is_better(metric))[0]
    verdict, a, b = judge(ours, rival, metric), ours.score(metric), rival.score(metric)
    fewest = min(len(a.values), len(b.values))
    if verdict.clear:
        return step("done", verdict.words)
    if fewest >= ENOUGH_SEEDS and a.mean == b.mean:
        return step("todo", f"{verdict.words} A harder task may tell them apart, or the paper can be about speed or cost instead.")
    if fewest >= PLENTY_OF_SEEDS:
        return step("done", f"After {fewest} seeds there is still no clear winner. Report it as a tie.")
    if _on_the_way(ours) or _on_the_way(rival):
        return step("doing", f"{verdict.words} More seeds are on the way.")
    wanted = max(ENOUGH_SEEDS, fewest + 2)
    plans = tuple(_more_seeds(m, wanted - len(m.seeds)) for m in (ours, rival) if len(m.seeds) < wanted)
    why = f"{verdict.words} Choose a number of seeds and report them all: stopping as soon as it looks good turns luck into a result."
    return step("todo", why, f"Train {sum(p.size for p in plans)} more", plans, "")


def _ablations(paper: Paper, chosen: list[Method], recipes: dict[str, type[Recipe]]) -> list[Step]:
    """One step for each part of the main model that can be switched off. They wait until the main model has been trained,
    because they only matter if it works."""
    if not chosen or not chosen[0].finished or chosen[0].recipe not in recipes:
        return []
    ours, found, seeds = chosen[0], [], paper.get("seeds")
    for f in recipes[ours.recipe].Settings.__dataclass_fields__.values():
        off = f.metadata["without"]
        if off is None or ours.settings.get(f.name, off) == off or not applies(f, ours.settings):
            continue
        part, settings = label_of(f), ours.settings | {f.name: off}
        twin = next((m for m in chosen if m.recipe == ours.recipe and m.settings == settings), None)
        if twin:  # it has its own training step
            continue
        found.append(Step(f"without:{f.name}", "Train", f"Test {ours.name} with “{part}” off",
                          f"Shows whether this part earns its place. {f.metadata['help']}", "todo", f"Train {seeds}",
                          (Plan(ours.recipe, settings, tuple(range(seeds)), f"{ours.name}, {part} off"),)))
    return found


def _on_the_way(m: Method) -> list:
    return [r for r in m.runs if r.status["state"] in (*ACTIVE, "queued")]


def _more_seeds(m: Method, n: int) -> Plan:
    """Runs that were stopped are carried on first. New ones get seeds that were never used, not even by a failed run."""
    used = {r.info["settings"]["seed"] for r in m.runs}
    resume = tuple(r.id for r in m.runs if r.status["state"] == "stopped")[:n]
    n -= len(resume)
    fresh = [s for s in range(len(used) + n) if s not in used][:n]
    return Plan(m.recipe, m.settings, tuple(fresh), m.name, len(used), resume)


def _figures(paper: Paper, chosen: list[Method]) -> list[Step]:
    if not any(m.finished for m in chosen):
        return []
    made = paper.get("figures_of")
    fresh = made == version_of(chosen)
    why = "They match the latest results." if fresh else "The results changed since they were made." if made else \
        "Scores, learning curves and tables, ready to put in the paper."
    return [Step("figures", "Results", "Make the figures and tables", why, "done" if fresh else "todo", "Update them" if made else "Make them", goto="figures")]


def _writing(paper: Paper, chosen: list[Method]) -> list[Step]:
    found, version = [], version_of(chosen)
    for section in WRITING_ORDER:
        text = paper.text(section).strip()
        gaps = PLACEHOLDER.findall(text)
        source = paper.get("drafted_from").get(section)
        if not text:
            state, why = "todo", SECTIONS[section]
        elif source and source != version:
            state, why = "todo", "The results changed since this was drafted. Check its numbers, or draft it again."
        elif gaps:
            state, why = "todo", f"{len(gaps)} gap{'s' if len(gaps) > 1 else ''} to fill, such as {gaps[0]}"
        else:
            state, why = "done", f"{len(text.split())} words."
        found.append(Step(f"write:{section}", "Write", section, why, state, "Open" if text else "Write", goto=section))
    return found


# ---- where was I
def recap(paper: Paper, chosen: list[Method], now: float | None = None) -> str:
    """What the user was doing last, and what happened since. Says nothing about the last few minutes."""
    now = now or time.time()
    last = paper.get("log")[-1]
    words = f"You were last {last['what']}, {_ago(now - last['when'])}." if now - last["when"] > A_BREAK else ""
    finished = sum(r.status.get("updated", 0) > last["when"] for m in chosen for r in m.finished)
    if finished:
        words += f" {"Since then" if words else "Just now"}, {finished} training{'s' if finished > 1 else ''} finished."
    if paper.get("deadline"):
        days = (datetime.date.fromisoformat(paper.get("deadline")) - datetime.date.fromtimestamp(now)).days
        words += {1: " The deadline is tomorrow.", 0: " The deadline is today.", -1: " The deadline was yesterday."}.get(
            days, f" The deadline is in {days} days." if days > 0 else f" The deadline was {-days} days ago.")
    return words.strip()


def _ago(seconds: float) -> str:
    size, unit = next((s, u) for s, u in ((86400, "day"), (3600, "hour"), (60, "minute")) if seconds >= s)
    n = int(seconds // size)
    return f"{n} {unit}{'s' if n > 1 else ''} ago"
