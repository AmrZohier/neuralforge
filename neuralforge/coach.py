"""The coach: watches a training, says when something happens, and explains how a result compares with earlier trials.

`moments` finds what happened by reading numbers, so it never invents anything and gives the same answer during a run and
a month later. `ask_why` then lets the small local AI explain a moment in its own words, from the same facts. If the AI
isn't there, or uses a number that isn't in the facts, the built-in explanation stands.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from statistics import mean, median

from . import assistant
from .compare import THE_TEST, Method, lower_is_better, main_metric, method_key, planned, same_test
from .hints import METRIC_HELP, format_metric, is_percentage, metric_name
from .history import History, StageHistory
from .recipe import Recipe, applies, complete, label_of

A_LEAP = 0.10  # ten points in one epoch, for scores that are percentages
A_PLUNGE = 0.35  # a third of the loss gone in one epoch, for the rest
WARM_UP = 5  # epochs in which a loss always falls fast
TOO_MANY_CHANGES = 3
UNSTEADY = 0.10  # ten points between seeds, for scores that are percentages
RULES = """You are a patient teacher sitting next to someone who is learning to train neural networks. Something happened in their training.
They have already read what happened. Tell them the most likely reason, in terms of what this model does and how this task works.
Write two or three short sentences of plain words. The last one says what it teaches or what to look at next.
Use only the facts you are given. Never mention a number that is not in the facts. Never claim a cause for certain: say "probably".
Mention luck only if the facts say luck could explain it. Do not repeat what happened, greet, praise or write a list. Output only the explanation."""


@dataclass(frozen=True)
class Moment:
    """Something worth telling the user."""

    id: str
    level: str  # good, surprise, warning or tip
    title: str
    body: str  # what it means, in plain words, without AI
    when: str  # such as "Epoch 9"
    worth_asking: bool = False  # whether the AI may have something to add


def moments(history: History, settings: dict, state: str, recipe: type[Recipe], earlier: list[Method] = ()) -> list[Moment]:
    """What has happened in a run, newest first. `earlier` holds every method, with only the runs that finished before this one."""
    found: list[Moment] = []
    key, this = method_key(recipe.name, settings), planned(recipe.name, complete(recipe, settings), "")
    me = next((m for m in earlier if m.key == key), None)
    others = [m for m in earlier if m.key != key and _same_test(this, m, recipe)]
    several = len(history.stages) > 1
    for i, stage in enumerate(history.stages):
        where = f"{stage.name.capitalize()}, epoch" if several else "Epoch"
        if i:
            found.append(Moment(f"stage:{stage.name}", "good", f"Now training the {stage.name}", stage.about or "The part before it is finished and "
                                "won't change any more.", f"{stage.name.capitalize()}, start"))
        found += sorted([*_first_lesson(stage, where), *_leaps(stage, where), *_levelled_off(stage, where), *_against_the_best(stage, where, others)],
                        key=lambda m: int(re.search(r"\d+$", m.when)[0]))
    if state == "finished" and history.final:
        found += _result(history.final, settings, recipe, me, others)
        if not me and not others:
            found += _another_test(this, earlier, recipe)
    return found[::-1]


def _same_test(this: Method, other: Method, recipe: type[Recipe]) -> bool:
    return other.recipe == this.recipe and same_test(this, planned(other.recipe, complete(recipe, other.settings), ""))


def _another_test(this: Method, earlier: list[Method], recipe: type[Recipe]) -> Iterator[Moment]:
    """Explains the missing comparison when there is an earlier model on the same problem, but not on the same test."""
    for other in earlier:
        if other.recipe != this.recipe:
            continue
        before = complete(recipe, other.settings)
        differs = [k for k in THE_TEST if this.settings.get(k) != before.get(k)]
        if differs and not {"dataset", "target", "puzzle"} & set(differs):
            fields = recipe.Settings.__dataclass_fields__
            words = ", ".join(f"{label_of(fields[k]).lower()} {_shown(before[k])} there and {_shown(this.settings[k])} here" for k in differs)
            yield Moment("another_test", "tip", f"This can't be compared with {other.name}",
                         f"They were tested on different examples ({words}), so a small gap says nothing about which model is better. To compare them, "
                         "train one again with the other's test settings.", "Result")
            return


def _score(stage: StageHistory) -> str:
    """The number people care about: puzzles solved or accuracy rather than the loss, when there is one."""
    reported = stage.finished[0]["val"] if stage.finished else {}
    return next((k for k in ("val_accuracy", "val_solved", "val_r2") if k in reported), stage.monitor)


def _first_lesson(stage: StageHistory, where: str) -> Iterator[Moment]:
    """The first epoch that clearly beats a trivial guess."""
    key = _score(stage)
    guess = stage.reference.get(key)
    if guess is None:
        return
    for i, value in enumerate(stage.series("val", key)):
        gain = guess - value if lower_is_better(key) else value - guess
        if gain > 0.05 * max(abs(guess), 0.01):
            yield Moment(f"learned:{stage.name}", "good", "It has started to learn",
                         f"{metric_name(key)} is {format_metric(key, value)}. Guessing without looking would score {format_metric(key, guess)}, so it has "
                         "found a real pattern in the data.", f"{where} {i + 1}")
            return


def _leaps(stage: StageHistory, where: str) -> Iterator[Moment]:
    """The biggest sudden improvement, if one epoch did far more than the ones around it."""
    key = _score(stage)
    scores = stage.series("val", key)
    if len(scores) < 4:
        return
    gains = [(a - b) if lower_is_better(key) else (b - a) for a, b in zip(scores, scores[1:])]
    later = list(enumerate(gains))[1 if is_percentage(key) else WARM_UP:]
    if len(later) < 3:
        return
    i, gain = max(later, key=lambda x: x[1])
    usual = median(abs(g) for j, g in later if j != i)
    enough = gain > A_LEAP if is_percentage(key) else gain > A_PLUNGE * abs(scores[i])
    if enough and gain > 4 * usual:
        yield Moment(f"leap:{stage.name}:{i + 2}", "surprise", "Something clicked",
                     f"{metric_name(key)} went from {format_metric(key, scores[i])} to {format_metric(key, scores[i + 1])} in a single epoch. The epochs "
                     "around it moved far less. Jumps like this often mean the model found a general rule and needed the slow epochs before it to get there.",
                     f"{where} {i + 2}", worth_asking=True)


def _levelled_off(stage: StageHistory, where: str) -> Iterator[Moment]:
    best = stage.best
    if best and len(stage.finished) >= 6 and len(stage.finished) - best["epoch"] >= 3:
        key = stage.monitor
        yield Moment(f"flat:{stage.name}:{best['epoch']}", "tip", "It has stopped improving",
                     f"The best {metric_name(key).lower()} was {format_metric(key, best['val'][key])} in epoch {best['epoch']}. That version is saved, so "
                     "nothing that happens now can make the result worse.", f"{where} {best['epoch'] + 3}")


def _against_the_best(stage: StageHistory, where: str, others: list[Method]) -> Iterator[Moment]:
    """Halfway through, whether it is ahead of where the best earlier model was."""
    half, rival = max(2, stage.epochs // 2), _best(others)
    key = _score(stage)
    mine = stage.series("val", key)
    if not rival or len(mine) < half:
        return
    theirs = [s.series("val", key) for r in rival.finished for s in rival.history(r).stages if s.name == stage.name]
    theirs = [t[half - 1] for t in theirs if len(t) >= half]
    if not theirs:
        return
    now, then = mine[half - 1], mean(theirs)
    if abs(now - then) < (0.02 if is_percentage(key) else 0.1 * abs(then)):
        return
    ahead = (now < then) == lower_is_better(key)
    yield Moment(f"halfway:{stage.name}", "good" if ahead else "tip", f"{'Ahead of' if ahead else 'Behind'} {rival.name} at this point",
                 f"After {half} epochs, {metric_name(key).lower()} is {format_metric(key, now)}. {rival.name}, the best so far, was at "
                 f"{format_metric(key, then)} after the same number. " + ("Early leads often hold, but not always." if ahead else "Some models start slowly and "
                                                                          "catch up, so it is worth letting it finish."), f"{where} {half}")


def _best(others: list[Method]) -> Method | None:
    metric = main_metric(others) if others else None
    return max(others, key=lambda m: m.score(metric).mean * (-1 if lower_is_better(metric) else 1)) if metric else None


# ---- the result, against earlier trials
def _result(final: dict, settings: dict, recipe: type[Recipe], me: Method | None, others: list[Method]) -> Iterator[Moment]:
    if me and me.finished:
        yield from _against_its_seeds(final, me)
        return  # the models were already compared when its first seed finished
    best = _best(others)
    metric = main_metric([best]) if best else None
    if not metric or metric not in final:
        return
    # The most similar model says the most about what a change did. The best one is mentioned if it is another.
    rival = min((m for m in others if main_metric([m]) == metric), key=lambda m: (len(_changed(settings, m.settings, recipe, any)), m is not best))
    score, before, name = final[metric], rival.score(metric), metric_name(metric).lower()
    gap = abs(score - before.mean)
    shown = f"{100 * gap:.1f} points" if is_percentage(metric) else f"{gap:.3g}"
    better = (score < before.mean) == lower_is_better(metric)
    within = before.low <= score <= before.high if len(before.values) > 1 else gap < (0.01 if is_percentage(metric) else 0.02 * abs(before.mean))
    spread = before.high - before.low
    sure = "That is far more than its own seeds vary, so luck alone is unlikely." if len(before.values) > 1 and gap > 2 * spread else \
        "It is one training, so repeat it before you believe it."
    what = what_changed(settings, rival.settings, recipe)
    if rival is not best:
        top = best.score(metric)
        what += " It is the best so far." if (score < top.mean) == lower_is_better(metric) else f" The best so far is still {best.name}, with {top.text}."
    if within:
        close = gap < (0.02 if is_percentage(metric) else 0.05 * abs(before.mean))
        title = f"About the same as {rival.name}" if close else f"Too early to rank it against {rival.name}"
        luck = "A gap this small could be luck." if close else f"{rival.name} varies so much from seed to seed that one training can't settle it."
        yield Moment("result", "tip", title, f"It scored {format_metric(metric, score)} on {name}, and {rival.name} scored {before.text}. {luck} {what}",
                     "Result")
    else:
        yield Moment("result", "surprise" if better else "tip", f"{'Better' if better else 'Worse'} than {rival.name} by {shown}",
                     f"It scored {format_metric(metric, score)} on {name}, and {rival.name} scored {before.text}. {sure} {what}",
                     "Result", worth_asking=True)


def _against_its_seeds(final: dict, me: Method) -> Iterator[Moment]:
    metric = main_metric([me])
    if not metric or metric not in final:
        return
    score, before = final[metric], me.score(metric)
    low, high = min(before.values), max(before.values)
    room = max(high - low, 0.02 if is_percentage(metric) else 0.05 * abs(before.mean))
    whole = max(high, score) - min(low, score)
    unsteady = whole > (UNSTEADY if is_percentage(metric) else 0.25 * abs(before.mean))
    spread = " to ".join(dict.fromkeys((format_metric(metric, low), format_metric(metric, high))))
    if low - room <= score <= high + room and unsteady:
        yield Moment("repeat", "warning", "The seeds disagree a lot",
                     f"This training scored {format_metric(metric, score)}. The same settings with other random seeds scored {spread}. With this much luck "
                     "involved, judge this model by its average, and train more seeds before you compare it.", "Result")
    elif low - room <= score <= high + room:
        yield Moment("repeat", "good", "It holds up when repeated",
                     f"This training scored {format_metric(metric, score)}. The same settings with other random seeds scored {spread}, so the result "
                     "doesn't depend on a lucky start.", "Result")
    else:
        yield Moment("repeat", "surprise", "Same settings, very different result",
                     f"This training scored {format_metric(metric, score)}, but the same settings scored {spread} before. "
                     "Only the random start and the order of the examples changed, so this method is sensitive to luck. "
                     "Report several seeds, and never only the best one.", "Result", worth_asking=True)


def _changed(settings: dict, before: dict, recipe: type[Recipe], matters_in=all) -> list[str]:
    """The settings that differ and do something in both models, or with `matters_in=any` in at least one."""
    now, then, fields = complete(recipe, settings), complete(recipe, before), recipe.Settings.__dataclass_fields__
    return [k for k in now if k not in ("seed", "device", *THE_TEST) and now[k] != then[k] and matters_in(applies(fields[k], x) for x in (now, then))]


def what_changed(settings: dict, before: dict, recipe: type[Recipe]) -> str:
    """The settings that differ from another model, and what a change does if it is the only one."""
    now, then, fields = complete(recipe, settings), complete(recipe, before), recipe.Settings.__dataclass_fields__
    changed = _changed(settings, before, recipe)
    if not changed:
        return "No setting differs between them."
    words = ", ".join(f"{label_of(fields[k]).lower()} ({_shown(then[k])} before, {_shown(now[k])} now)" for k in changed)
    if len(changed) > TOO_MANY_CHANGES:
        return f"{len(changed)} settings differ: {words}. With this many changes at once, nobody can say which one did it. Change one at a time to find out."
    return f"What changed: {words}." + (f" {fields[changed[0]].metadata['help']}" if len(changed) == 1 else "")


def _shown(value) -> str:
    return "on" if value is True else "off" if value is False else ", ".join(value) or "none" if isinstance(value, list) else str(value)


# ---- the AI
def situation(history: History, settings: dict, recipe: type[Recipe]) -> str:
    """What the AI needs to know about a run."""
    fields, now = recipe.Settings.__dataclass_fields__, complete(recipe, settings)
    lines = [f"The task: {recipe.about}", "Settings: " + ", ".join(f"{label_of(fields[k]).lower()} {_shown(v)}" for k, v in now.items()
                                                                    if v not in ("", []) and applies(fields[k], now)),
             "What the model settings mean:", *(f"- {label_of(fields[k])}: {fields[k].metadata['help']}" for k in now
                                                if fields[k].metadata["group"] == "Model" and applies(fields[k], now))]
    if history.stages:
        stage, key = history.stages[-1], _score(history.stages[-1])
        if stage.about:
            lines.append(f"What it is training: {stage.about}")
        lines.append(f"The score is validation {metric_name(key).lower()}. {METRIC_HELP.get(key.removeprefix('val_'), '')}")
        recent = stage.finished[-10:]
        lines += [f"Epoch {e['epoch']}: training loss {e['train'].get('loss', 0):.3g}, {metric_name(key).lower()} {format_metric(key, e['val'][key])}"
                  for e in recent if key in e["val"]]
    return "\n".join(lines)


def ask_why(moment: Moment, facts: str, *, gpu_busy: bool) -> str:
    """The AI's explanation of a moment, or "" when it broke the rules and the built-in words are better."""
    return _checked(f"{facts}\n\nWhat just happened: {moment.title}. {moment.body}", "Explain why this probably happened.", gpu_busy)


def answer(question: str, facts: str, *, gpu_busy: bool) -> str:
    """Answer the user's own question about a run."""
    return _checked(facts, f"The learner asks: {question}\nAnswer in at most four short sentences. If the facts don't contain the answer, say so.", gpu_busy) \
        or "I couldn't answer that using only this run's numbers. Try asking about one thing at a time."


def _checked(facts: str, task: str, gpu_busy: bool) -> str:
    from .draft import unsupported  # in here because drafting imports much more than the coach needs
    text = "".join(assistant.chat(assistant.find_model(), RULES, f"Facts:\n{facts}\n\n{task}", words=110, gpu_busy=gpu_busy)).strip()
    return "" if unsupported(text, f"{facts} {task}") else text
