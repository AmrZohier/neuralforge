"""Papers in progress: what each one asks, which models it compares, and what is left to do.

The to-do list is never stored. It is worked out from the runs, figures and text each time, so it is always true: train
a seed and its step ticks itself, change a result and the sentences written about the old one come back as work.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .compare import ENOUGH_SEEDS, Method, judge, lower_is_better, main_metric, same_test
from .files import read_json, write_json
from .recipe import Recipe, applies, label_of
from .workspace import ACTIVE, Workspace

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


class Paper:
    def __init__(self, folder: Path):
        self.folder = folder
        self._data: dict = {"name": folder.name, "question": "", "notes": "", "deadline": "", "methods": [], "main": "", "own": [], "skipped": [],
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
        """The paper's models, the one it is about first."""
        keys = self._data["methods"]
        found = [m for m in every if m.key in keys]
        return sorted(found, key=lambda m: (m.key != self._data["main"], keys.index(m.key)))

    def choose(self, key: str, on: bool) -> None:
        keys = [k for k in self._data["methods"] if k != key] + ([key] if on else [])
        self._data["methods"] = keys
        if self._data["main"] not in keys:
            self._data["main"] = keys[0] if keys else ""
        self._save("choosing the models to compare")

    def include(self, key: str) -> None:
        """Add a model without changing the order of the others."""
        if key not in self._data["methods"]:
            self.choose(key, True)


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


# ---- what is left
def steps(paper: Paper, every: list[Method], recipes: dict[str, type[Recipe]]) -> list[Step]:
    chosen = paper.chosen(every)
    own = [Step(f"own:{i}", "Your own", item["text"], "", "done" if item["done"] else "todo") for i, item in enumerate(paper.get("own"))]
    found = [*_experiments(paper, chosen, recipes), *_figures(paper, chosen), *_writing(paper, chosen), *own]
    skipped = paper.get("skipped")
    return [Step(s.id, s.group, s.title, s.why, "skipped") if s.id in skipped and s.state == "todo" else s for s in found]


def next_step(found: list[Step]) -> Step | None:
    return next((s for s in found if s.state == "todo"), None)


def _experiments(paper: Paper, chosen: list[Method], recipes: dict[str, type[Recipe]]) -> list[Step]:
    group = "Experiments"
    found = [Step("question", group, "Write down the question", "One sentence the results will answer. It decides which experiments matter.",
                  "done" if paper.get("question").strip() else "todo", "Write it", goto="question"),
             Step("models", group, "Choose at least two models to compare", "A score means little on its own. Readers want to know what it is better than.",
                  "done" if len(chosen) > 1 else "todo", "Choose models", goto="models")]
    for m in chosen:
        seeds, waiting = len(m.seeds), len(_on_the_way(m))
        missing = ENOUGH_SEEDS - seeds
        if missing <= 0:
            state, why = "done", f"{seeds} seeds are finished."
        elif waiting:
            state, why = "doing", f"{seeds} of {ENOUGH_SEEDS} finished, {waiting} on the way."
        else:
            state, why = "todo", f"{seeds} of {ENOUGH_SEEDS} finished. One seed can be lucky, so papers report the average of several."
        found.append(Step(f"seeds:{m.key}", group, f"Train {m.name} with {ENOUGH_SEEDS} seeds", why, state, f"Train {missing} more", (_more_seeds(m, missing),)))

    done = [m for m in chosen if m.finished]
    if len(done) > 1:
        fair = all(same_test(done[0], m) for m in done[1:])
        found.append(Step("same_test", group, "Score every model on the same test", "They all use the same test examples." if fair else
                          "Some models were scored on different examples, so their scores can't be compared.", "done" if fair else "todo",
                          "Choose models", goto="models"))
        found.append(_difference(done))
    return found + _ablations(chosen, recipes)


def _difference(done: list[Method]) -> Step:
    """Whether the paper's model really differs from the strongest other one."""
    def step(state: str, why: str, button: str = "Choose models", plans: tuple[Plan, ...] = (), goto: str = "models") -> Step:
        return Step("difference", "Experiments", "Settle which model is better", why, state, button, plans, goto)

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
    return step("todo", why, f"Train {sum(len(p.seeds) for p in plans)} more", plans, "")


def _ablations(chosen: list[Method], recipes: dict[str, type[Recipe]]) -> list[Step]:
    """One step for each part of the main model that can be switched off."""
    if not chosen or chosen[0].recipe not in recipes:
        return []
    ours, found = chosen[0], []
    for f in recipes[ours.recipe].Settings.__dataclass_fields__.values():
        off = f.metadata["without"]
        if off is None or ours.settings.get(f.name, off) == off or not applies(f, ours.settings):
            continue
        part, settings = label_of(f), ours.settings | {f.name: off}
        twin = next((m for m in chosen if m.recipe == ours.recipe and m.settings == settings), None)
        state = "todo" if not twin else "done" if twin.finished else "doing"
        found.append(Step(f"without:{f.name}", "Experiments", f"Test {ours.name} with “{part}” off",
                          f"Shows whether this part earns its place. {f.metadata['help']}", state, f"Train {ENOUGH_SEEDS} runs",
                          (Plan(ours.recipe, settings, tuple(range(ENOUGH_SEEDS)), f"{ours.name}, {part} off"),)))
    return found


def _on_the_way(m: Method) -> list:
    return [r for r in m.runs if r.status["state"] in (*ACTIVE, "queued")]


def _more_seeds(m: Method, n: int) -> Plan:
    used = {r.info["settings"]["seed"] for r in m.runs}
    n = max(n, 0)
    fresh = [s for s in range(len(used) + n) if s not in used][:n]
    return Plan(m.recipe, m.settings, tuple(fresh), m.name, len(used))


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
        found.append(Step(f"write:{section}", "Writing", section, why, state, "Open" if text else "Write", goto=section))
    return found


# ---- where was I
def recap(paper: Paper, chosen: list[Method], now: float | None = None) -> str:
    """What the user was doing last, and what happened since. Says nothing about the last few minutes."""
    now = now or time.time()
    last = paper.get("log")[-1]
    words = f"You were last {last['what']}, {_ago(now - last['when'])}." if now - last["when"] > A_BREAK else ""
    finished = sum(r.status.get("updated", 0) > last["when"] for m in chosen for r in m.finished)
    if finished:
        words += f" {"Since then" if words else "Just now"}, {finished} run{'s' if finished > 1 else ''} finished."
    if paper.get("deadline"):
        days = (datetime.date.fromisoformat(paper.get("deadline")) - datetime.date.fromtimestamp(now)).days
        words += {1: " The deadline is tomorrow.", 0: " The deadline is today.", -1: " The deadline was yesterday."}.get(
            days, f" The deadline is in {days} days." if days > 0 else f" The deadline was {-days} days ago.")
    return words.strip()


def _ago(seconds: float) -> str:
    size, unit = next((s, u) for s, u in ((86400, "day"), (3600, "hour"), (60, "minute")) if seconds >= s)
    n = int(seconds // size)
    return f"{n} {unit}{'s' if n > 1 else ''} ago"
