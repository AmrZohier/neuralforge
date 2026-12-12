"""Which model is better, and is the difference more than luck?

Runs with the same settings apart from the seed are one method. Its score is the average over its seeds, with the range
the true average probably lies in (a 95% Student t interval). Everything here only reads finished runs.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from statistics import mean, stdev, variance

from .files import read_json
from .hints import format_metric, is_percentage, metric_name
from .history import History
from .workspace import RunRecord

ENOUGH_SEEDS = 3
NOT_PART_OF_THE_METHOD = ("seed", "device")
# Student t for a 95% interval, by degrees of freedom from 1 to 30. Beyond that the normal value is close enough.
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093,
       2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
LOWER_IS_BETTER = ("loss", "rmse", "milliseconds", "rounds", "teraflops")
# Settings that decide what the test is. Methods that differ here answered different questions.
THE_TEST = ("dataset", "target", "task", "test_fraction", "val_fraction", "test_dataset", "split_seed", "ahead", "order_by", "puzzle", "difficulty", "test_puzzles")


@dataclass(frozen=True)
class Score:
    """A method's average on one metric. low and high are its 95% interval, or with only two seeds, the two scores:
    an interval from two numbers is too wide to mean anything."""

    metric: str
    values: tuple[float, ...]
    mean: float
    low: float
    high: float
    margin: float | None  # half the interval; None below three seeds

    @classmethod
    def of(cls, metric: str, values: Iterable[float]) -> "Score":
        values = tuple(values)
        middle = mean(values)
        if len(values) < ENOUGH_SEEDS:
            return cls(metric, values, middle, min(values), max(values), None)
        margin = _t95(len(values) - 1) * stdev(values) / math.sqrt(len(values))
        low, high = middle - margin, middle + margin
        if is_percentage(metric):
            low, high = max(low, 0.0), min(high, 1.0)
        return cls(metric, values, middle, low, high, margin)

    @property
    def text(self) -> str:
        shown = format_metric(self.metric, self.mean)
        if self.margin is not None:
            return f"{shown} ± {100 * self.margin:.1f}" if is_percentage(self.metric) else f"{shown} ± {self.margin:.2g}"
        if self.low == self.high:
            return shown
        return f"{shown} ({format_metric(self.metric, self.low)} to {format_metric(self.metric, self.high)})"


@dataclass
class Method:
    """One set of settings, with every seed it was run with."""

    key: str
    recipe: str
    settings: dict
    runs: list[RunRecord] = field(default_factory=list)
    title: str = ""  # given when it was planned; otherwise the runs' names say it
    _histories: dict[str, History] = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        """Its title, or what the seeds' names have in common."""
        return self.title or self.runs[0].name.rsplit(", seed ", 1)[0]

    @cached_property
    def finished(self) -> list[RunRecord]:
        """One run per seed, the newest: running the same seed again adds no new evidence."""
        newest = {}
        for run in sorted(self.runs, key=lambda r: r.info["created"]):
            if run.status["state"] == "finished":
                newest[run.info["settings"]["seed"]] = run
        return list(newest.values())

    @property
    def seeds(self) -> set[int]:
        return {r.info["settings"]["seed"] for r in self.finished}

    @cached_property
    def finals(self) -> list[dict[str, float]]:
        return [r.status.get("final", {}) for r in self.finished]

    @property
    def metrics(self) -> list[str]:
        return list(self.finals[0]) if self.finals else []

    def score(self, metric: str) -> Score | None:
        values = [f[metric] for f in self.finals if metric in f]
        return Score.of(metric, values) if values else None

    def history(self, run: RunRecord) -> History:
        if run.id not in self._histories:
            self._histories[run.id] = History(run.folder)
        return self._histories[run.id]

    @property
    def parameters(self) -> int | None:
        stages = self.history(self.finished[0]).stages if self.finished else []
        return stages[-1].parameters if stages else None

    @cached_property
    def data(self) -> tuple[str, ...]:
        """Fingerprints of the data files the runs read."""
        return tuple(sorted({d["sha256"] for r in self.finished for d in read_json(r.folder / "datasets.json", {}).values()}))


def method_key(recipe: str, settings: dict) -> str:
    """The same for every run that only differs in what isn't part of the method."""
    return hashlib.sha256(json.dumps([recipe, _method_settings(settings)], sort_keys=True).encode()).hexdigest()[:12]


def _method_settings(settings: dict) -> dict:
    return {k: v for k, v in settings.items() if k not in NOT_PART_OF_THE_METHOD}


def planned(recipe: str, settings: dict, title: str) -> Method:
    """A method that has not been trained yet. Its key is the one its runs will have."""
    return Method(method_key(recipe, settings), recipe, _method_settings(settings), title=title)


def methods(runs: Iterable[RunRecord]) -> list[Method]:
    """Group runs into methods, the most recent first."""
    found: dict[str, Method] = {}
    for run in runs:
        recipe, settings = run.info["recipe"], run.info["settings"]
        key = method_key(recipe, settings)
        found.setdefault(key, Method(key, recipe, _method_settings(settings))).runs.append(run)
    return list(found.values())


def same_test(a: Method, b: Method) -> bool:
    """Whether the two are scored on the same examples."""
    if a.recipe != b.recipe or (a.finished and b.finished and a.data != b.data):
        return False
    return all(a.settings.get(k) == b.settings.get(k) for k in THE_TEST)


def main_metric(chosen: list[Method]) -> str | None:
    shared = shared_metrics(chosen)
    return next((m for m in ("test_accuracy", "test_solved", "test_r2") if m in shared), shared[0] if shared else None)


def shared_metrics(chosen: list[Method]) -> list[str]:
    return [m for m in chosen[0].metrics if all(m in c.metrics for c in chosen)] if chosen else []


def usual_seconds(m: Method) -> float | None:
    """How long one training of this method takes, going by its finished runs."""
    times = [sum(e["seconds"] for s in m.history(r).stages for e in s.finished) for r in m.finished]
    return mean(times) if times else None


def lower_is_better(metric: str) -> bool:
    return any(word in metric for word in LOWER_IS_BETTER)


def differences(chosen: list[Method]) -> list[tuple[str, list]]:
    """The settings that are not the same in every method, with each method's value."""
    names = dict.fromkeys(k for m in chosen for k in m.settings)
    rows = [("recipe", [m.recipe for m in chosen])] + [(k, [m.settings.get(k) for m in chosen]) for k in names]
    return [(k, values) for k, values in rows if any(v != values[0] for v in values)]


@dataclass(frozen=True)
class Verdict:
    """better and worse are None when luck could explain the difference."""

    words: str
    better: Method | None = None
    worse: Method | None = None

    @property
    def clear(self) -> bool:
        return self.better is not None


def judge(a: Method, b: Method, metric: str) -> Verdict:
    """Compare two methods with Welch's interval for the difference of two averages."""
    x, y = a.score(metric), b.score(metric)
    name = metric_name(metric).lower()
    if not x or not y:
        return Verdict(f"{a.name} and {b.name} have no finished runs to compare on {name}.")
    ahead, behind, p, q = (a, b, x, y) if (x.mean < y.mean) == lower_is_better(metric) else (b, a, y, x)
    gap = abs(p.mean - q.mean)
    shown = f"{100 * gap:.1f} points" if is_percentage(metric) else f"{gap:.3g}"
    if min(len(x.values), len(y.values)) < 2:
        few = a if len(x.values) < 2 else b
        return Verdict(f"{ahead.name} is ahead by {shown} on {name}, but {few.name} has only one seed, so this could be luck.")
    if gap == 0:
        return Verdict(f"{a.name} and {b.name} score exactly the same on {name}.")
    u, v = variance(p.values) / len(p.values), variance(q.values) / len(q.values)
    if u + v == 0:
        margin = 0.0
    else:
        freedom = (u + v) ** 2 / (u ** 2 / (len(p.values) - 1) + v ** 2 / (len(q.values) - 1))
        margin = _t95(int(freedom)) * math.sqrt(u + v)
    if gap <= margin:
        return Verdict(f"{ahead.name} is ahead by {shown} on {name}, but the seeds vary too much to say it is better. More seeds would settle it.")
    return Verdict(f"{ahead.name} beats {behind.name} by {shown} on {name}. That is more than the luck of the seeds explains.", ahead, behind)


def verdicts(chosen: list[Method], metric: str) -> list[Verdict]:
    """The best method against each of the others."""
    scored = [m for m in chosen if m.score(metric)]
    if len(scored) < 2:
        return []
    best, *rest = sorted(scored, key=lambda m: m.score(metric).mean, reverse=not lower_is_better(metric))
    return [judge(best, other, metric) for other in rest]


def cautions(chosen: list[Method]) -> list[str]:
    """Reasons not to trust the comparison."""
    found = []
    done = [m for m in chosen if m.finished]
    if any(not same_test(done[0], m) for m in done[1:]):
        found.append("These methods were not scored on the same test examples, so their scores can't be compared directly.")
    few = [m.name for m in done if len(m.seeds) < ENOUGH_SEEDS]
    if few:
        found.append(f"Fewer than {ENOUGH_SEEDS} seeds: {', '.join(few)}. That is too few to tell skill from luck.")
    return found


def learning_curve(method: Method, metric: str) -> tuple[list[int], list[Score]]:
    """The score after each epoch of the last stage, for as long as every seed was still training."""
    curves = []
    for run in method.finished:
        stages = [s for s in method.history(run).stages if s.series("val", metric)]
        if stages:
            curves.append(stages[-1].series("val", metric))
    points = [Score.of(metric, values) for values in zip(*curves)]
    return list(range(1, len(points) + 1)), points


def _t95(freedom: int) -> float:
    return T95[max(freedom, 1) - 1] if freedom <= len(T95) else 1.96
