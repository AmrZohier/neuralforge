"""The mentor: says in plain words what training is doing, and what to try when it goes wrong.

advise() and explain_now() only read a run's history, so they give the same answer live or a
month later, and each rule can be tested with made-up numbers.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from statistics import median

from .history import History, StageHistory
from .recipe import Recipe

ORDER = {"problem": 0, "warning": 1, "tip": 2, "good": 3}


@dataclass
class Hint:
    level: str  # problem, warning, tip or good
    title: str
    seen: str  # the numbers this is based on
    why: str  # what it means
    todo: str = ""  # what to do about it
    changes: dict = field(default_factory=dict)  # settings for a new run that tries the fix


METRIC_HELP = {
    "loss": "Loss measures how wrong the model is. It punishes confident mistakes hardest. Lower is better, and the trend "
            "matters more than the number. Training loss is on examples the model learns from; validation loss is on "
            "examples it never learns from, so validation is the one to trust.",
    "accuracy": "Accuracy is the share of examples it gets right. Easy to read, but misleading when one class is much more "
                "common than the others: always guessing that class already scores well, so compare it with the trivial guess.",
    "balanced_accuracy": "Balanced accuracy is the accuracy on each class, averaged, so rare classes count as much as common ones.",
    "rmse": "RMSE is the typical size of an error, in the same units as the thing being predicted. Lower is better.",
    "r2": "R² is the share of the variation the model explains. 1 is perfect; 0 is no better than always guessing the average.",
    "rmse_of_last_value": "The error of simply repeating the latest known value. A forecast is only worth something if its RMSE is lower than this.",
    "learning_rate": "The learning rate is how big each correction is. Training usually starts with big steps and ends with "
                     "small ones, like walking quickly towards a house and then slowing down to find the door.",
    "gradient_norm": "The gradient norm is how hard the data is pushing the model to change. Steady or falling is healthy. "
                     "Sudden spikes mean unstable steps; nearly zero means nothing is being learned.",
    "solved": "The share of puzzles solved completely. One wrong cell means a puzzle doesn't count, so this can stay at zero for a while and "
              "then climb quickly.",
    "satisfied": "The share of each answer that follows the rules. It moves earlier than the solved score, so it shows progress sooner.",
    "rebuilt": "The share of solutions that can be rebuilt exactly from their concepts. The solver can't do better than this, so it should get "
               "close to 100%.",
    "concepts_used": "The share of the vocabulary that is used at all. Very low means most concepts are wasted.",
    "vocabulary_limit": "The share of test puzzles the vocabulary can describe perfectly: the best the solver could possibly score.",
    "rounds_per_puzzle": "How many times the model runs to answer one puzzle. Fewer is faster.",
    "milliseconds_per_puzzle": "Time to answer one puzzle when many are answered together. It depends on what else the computer is doing.",
    "training_teraflops": "How much computing the training took, estimated from the size of the model. Use it to compare methods fairly.",
    "solved_before_practice": "The share of test puzzles solved before the practice stage.",
}
PERCENTAGES = ("accuracy", "recall", "solved", "satisfied", "rebuilt", "used", "limit", "right")


NAMES = {"rmse": "RMSE", "r2": "R²", "rmse_of_last_value": "RMSE of repeating the last value", "f1": "F1", "solved": "Puzzles solved", "satisfied": "Rules followed", "rebuilt": "Solutions rebuilt",
         "rounds_per_puzzle": "Rounds per puzzle", "milliseconds_per_puzzle": "Time per puzzle (ms)", "training_teraflops": "Training cost (TFLOP)"}


def metric_name(key: str) -> str:
    """val_balanced_accuracy -> Balanced accuracy"""
    key = key.removeprefix("val_").removeprefix("test_").removeprefix("train_")
    return NAMES.get(key, key.replace("_", " ").capitalize())


def is_percentage(key: str) -> bool:
    return any(word in key for word in PERCENTAGES)


def format_metric(key: str, value: float) -> str:
    if is_percentage(key):
        return f"{value:.1%}"
    return f"{value:.4g}"


def explain_now(history: History, state: str) -> str:
    """One short paragraph: where the run is and what the latest numbers mean."""
    if not history.stages:
        return {"queued": "Waiting for its turn. Runs train one at a time so they don't compete for the GPU.",
                "failed": "It stopped before training began.",
                "stopped": "It was stopped before training began."}.get(state, "Loading PyTorch and preparing the data.")
    stage = history.stages[-1]
    if stage.diverged:
        return ("Training broke down: the model's numbers grew until they were too big to store. "
                + (f"The best version, from epoch {stage.best['epoch']}, was saved before that." if stage.best else "Nothing useful was learned."))
    if not stage.finished and state != "running":
        return "It stopped before finishing its first epoch, so there is no validation score yet."
    if not stage.finished:
        return ("The first pass over the training data is under way. The loss should drop quickly now: the model starts from "
                "random weights, so almost any correction helps. The first validation score comes when this epoch ends.")
    latest, best = stage.finished[-1], stage.best or stage.finished[-1]
    many = f"{len(stage.finished)} epoch{'s' if len(stage.finished) > 1 else ''}"
    parts = [f"After {many}, "]
    if "val_accuracy" in best["val"]:
        guess = stage.reference.get("val_accuracy")
        parts[0] += f"the model is right {best['val']['val_accuracy']:.1%} of the time on examples it has never learned from."
        if guess:
            parts.append(f"Always guessing the most common class would score {guess:.1%}.")
    elif "val_solved" in best["val"]:
        parts[0] += f"it completely solves {best['val']['val_solved']:.1%} of puzzles it has never seen."
    else:
        parts[0] += (f"its best {metric_name(stage.monitor).lower()} on examples it has never learned from is "
                     f"{format_metric(stage.monitor, best['val'][stage.monitor])}.")
        if stage.monitor in stage.reference:
            parts.append(f"A trivial guess would score {format_metric(stage.monitor, stage.reference[stage.monitor])}.")
    if not stage.over and state == "running":
        since = latest["epoch"] - best["epoch"]
        parts.append("It improved in the latest epoch." if since == 0 else
                     f"It has not improved for {since} epoch{'s' if since > 1 else ''}; the version from epoch {best['epoch']} is kept.")
    elif latest["stopped_early"]:
        parts.append(f"Training stopped early because it had stopped improving. The version from epoch {best['epoch']} is the one kept.")
    elif state == "finished":
        parts.append(f"The version from epoch {best['epoch']} is the one kept.")
    if stage.about and state == "running":
        parts.insert(0, stage.about)
    return " ".join(parts)


def advise(history: History, settings: dict, state: str, repeats: int = 1, recipe: type[Recipe] = Recipe) -> list[Hint]:
    """Everything worth saying about a run, most urgent first. `repeats` is how many seeds these settings are run with."""
    if not history.stages:
        return []
    settings = recipe.Settings().to_dict() | settings  # a run made before a setting existed used its default
    stage = history.stages[-1]
    found: list[Hint] = []
    for rule in RULES:
        found += rule(stage, settings, history, state)
    found += recipe.hints(history, settings, state)
    if not found and len(stage.finished) >= 2:
        found.append(_healthy(stage))
    if state == "finished" and history.final and repeats == 1:
        found.append(_one_seed(settings))
    return sorted(found, key=lambda h: ORDER[h.level])


def _dropout(settings: dict) -> str | None:
    """What the model's dropout setting is called. Every model's settings start with the model's own name."""
    return next((k for k in settings if k in ("dropout", f"{settings.get('model')}_dropout")), None)


def _much_lower(settings: dict) -> float:
    """Ten times lower, and never above 0.01: from a rate of 10, one step down would only explode again."""
    return min(settings["learning_rate"] / 10, 0.01)


def _losses(stage: StageHistory) -> tuple[list[float], list[float]]:
    return stage.series("train", "loss"), stage.series("val", "val_loss")


def _diverged(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    if stage.diverged:
        lower = _much_lower(settings)
        yield Hint("problem", "Training exploded",
                   f"The loss stopped being a number, with a learning rate of {settings['learning_rate']:g}.",
                   "Each correction overshot the target by more than the last, until the numbers became too big to store. "
                   "The learning rate is nearly always the cause.",
                   f"Try again with a learning rate of {lower:g}.",
                   {"learning_rate": lower} | ({} if settings["grad_clip"] else {"grad_clip": 1.0}))


def _unstable(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    losses = [s["loss"] for s in stage.steps]
    if stage.diverged or len(losses) < 12 or stage.monitor != "val_loss":  # trial and error has no loss that should fall
        return
    recent, lowest = sum(losses[-4:]) / 4, min(losses[:-4])
    if recent > 2 * lowest and recent > losses[0]:
        lower = _much_lower(settings)
        yield Hint("problem", "The loss is climbing",
                   f"Training loss is {recent:.3g}. It started at {losses[0]:.3g} and had been down to {lowest:.3g}.",
                   "The model is getting worse at the very examples it is learning from. That means the steps are too big: it keeps "
                   "jumping over the good solution.",
                   f"Stop this run and try a learning rate of {lower:g}.", {"learning_rate": lower})


def _not_learning(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    guess, scores = stage.reference.get(stage.monitor), stage.series("val", stage.monitor)
    if guess is None or stage.diverged or len(scores) < 3:
        return
    best = min(scores) if stage.goal == "min" else max(scores)
    gain = (guess - best) if stage.goal == "min" else (best - guess)
    if gain < 0.02 * abs(guess):
        higher = settings["learning_rate"] * 10
        yield Hint("problem", "It hasn't learned anything yet",
                   f"Best validation {metric_name(stage.monitor).lower()} is {format_metric(stage.monitor, best)}. A trivial guess "
                   f"scores {format_metric(stage.monitor, guess)}.",
                   "The model is no better than guessing. Either the steps are too small to get anywhere, or the inputs don't "
                   "contain the answer.",
                   f"Try a learning rate of {higher:g}. If that changes nothing, check that the right target and columns are chosen.",
                   {"learning_rate": higher})


def _overfitting(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    train, val = _losses(stage)
    if len(val) < 4 or len(train) != len(val):
        return
    best = val.index(min(val))
    since = len(val) - 1 - best
    if since >= 3 and val[-1] > val[best] * 1.03 and train[-1] < train[best] * 0.98:
        changes: dict = {"weight_decay": max(settings["weight_decay"] * 5, 0.05)}
        todo = f"Try more weight decay ({changes['weight_decay']:g})"
        dropout = _dropout(settings)
        if dropout and settings[dropout] < 0.5:
            changes[dropout] = min(round(settings[dropout] + 0.2, 2), 0.5)
            todo += f" and more dropout ({changes[dropout]:g})"
        yield Hint("warning", "It has started memorising",
                   f"Since epoch {best + 1}, training loss fell from {train[best]:.3g} to {train[-1]:.3g} while validation loss rose "
                   f"from {val[best]:.3g} to {val[-1]:.3g}.",
                   "This is overfitting: it keeps getting better at examples it has seen and worse at new ones, like a student who "
                   f"memorises past exams. Nothing is lost, because the version from epoch {best + 1} is kept.",
                   todo + ". More training data helps most of all.", changes)


def _wants_more_time(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    scores = stage.series("val", stage.monitor)
    if state != "finished" or len(scores) < max(stage.epochs, 4) or not stage.finished[-1]["best"]:
        return
    before, now = scores[-4], scores[-1]
    if abs(now - before) > 0.02 * abs(before):
        yield Hint("tip", "It was still improving when it finished",
                   f"Validation {metric_name(stage.monitor).lower()} went from {format_metric(stage.monitor, before)} to "
                   f"{format_metric(stage.monitor, now)} in the last three epochs.",
                   "The best score came in the very last epoch, so there was probably more to gain.",
                   f"Run it for {settings['epochs'] * 2} epochs. Early stopping ends it sooner if that is too many.",
                   {"epochs": settings["epochs"] * 2})


def _jumpy(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    val = stage.series("val", "val_loss")[-8:]
    if len(val) < 6:
        return
    moves = [b - a for a, b in zip(val, val[1:])]
    turns = sum((a > 0) != (b > 0) for a, b in zip(moves, moves[1:]))
    swing = median(abs(m) for m in moves)  # not the mean: the first big drop is healthy
    if turns >= len(moves) - 2 and swing > 0.1 * min(val):
        lower = settings["learning_rate"] / 3
        yield Hint("tip", "The validation score is jumping around",
                   f"Validation loss moves by about {swing / min(val):.0%} from one epoch to the next, up and down.",
                   "Either the steps are a little too big, so it bounces around the good solution, or the validation set is small "
                   "enough that luck decides the score.",
                   f"Try a smaller learning rate ({lower:.2g}) and a batch size of {settings['batch_size'] * 2}.",
                   {"learning_rate": lower, "batch_size": settings["batch_size"] * 2})


def _flattering_accuracy(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    best = stage.best
    if not best or not {"val_accuracy", "val_balanced_accuracy"} <= best["val"].keys():
        return
    plain, balanced = best["val"]["val_accuracy"], best["val"]["val_balanced_accuracy"]
    if plain - balanced > 0.08:
        yield Hint("warning", "Accuracy looks better than it is",
                   f"Accuracy is {plain:.1%}, but counting every class equally it is {balanced:.1%}.",
                   "Some classes are rare, and the model is doing badly on them. Accuracy hides that because rare classes barely "
                   "affect it.",
                   "Report balanced accuracy too, and turn on class weighting so rare classes count for more." if "class_weights" in settings
                   else "Report balanced accuracy too.",
                   {"class_weights": True} if settings.get("class_weights") is False else {})


def _too_good(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    if stage.finished and stage.finished[0]["val"].get("val_accuracy", 0) > 0.998:
        yield Hint("warning", "This is suspiciously good",
                   f"Validation accuracy was {stage.finished[0]['val']['val_accuracy']:.2%} after a single epoch.",
                   "Real problems are rarely this easy. Often one input column gives the answer away, such as an ID, or something "
                   "only known after the fact. That is called data leakage, and the model would fail on real data.",
                   "Look through the input columns and leave out any that wouldn't be known when making a real prediction.")


def _train_above_val(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    if settings.get("class_weights"):  # the two losses are then measured differently
        return
    train, val = _losses(stage)
    if 2 <= len(val) <= 6 and len(train) == len(val) and all(t > v for t, v in zip(train[-2:], val[-2:])):
        reason = ("Dropout switches parts of the model off during training but not during validation, and t" if settings.get(_dropout(settings))
                  else "T")
        yield Hint("good", "Validation loss is below training loss, and that's normal",
                   f"Training loss is {train[-1]:.3g}, validation loss {val[-1]:.3g}.",
                   f"{reason}raining loss is averaged over the whole epoch, including the start, when the model was worse.")


def _surprised_by_test(stage: StageHistory, settings: dict, history: History, state: str) -> Iterator[Hint]:
    final, best = history.final or {}, stage.best
    if not best or "test_accuracy" not in final or "val_accuracy" not in best["val"]:
        return
    val, test = best["val"]["val_accuracy"], final["test_accuracy"]
    if val - test > 0.03:
        yield Hint("warning", "It does worse on the test set",
                   f"Validation accuracy was {val:.1%}, but the test set gives {test:.1%}.",
                   "The test set is the honest score, because nothing was chosen by looking at it. A gap means the test data is "
                   "different in some way, or validation was too small to trust.",
                   "Report the test number, and check that both sets come from the same source.")


def _one_seed(settings: dict) -> Hint:
    return Hint("tip", "One run isn't evidence yet",
                f"This result comes from a single random seed ({settings['seed']}).",
                "Starting weights and shuffling are random, so the same settings can score a little higher or lower next time. "
                "Two models are only different if the gap is bigger than that luck.",
                "Before comparing models or writing it up, copy it to a new run and repeat it with three or more seeds.")


def _healthy(stage: StageHistory) -> Hint:
    scores = stage.series("val", stage.monitor)
    name = metric_name(stage.monitor).lower()
    since = len(scores) - stage.best["epoch"]
    if since >= 3:
        return Hint("good", "It has levelled off",
                    f"Validation {name} has not improved for {since} epochs. The best was "
                    f"{format_metric(stage.monitor, stage.best['val'][stage.monitor])}.",
                    "It has probably learned about as much as it can with these settings and this data. That is a normal way to end.",
                    "To go further, change the model or the inputs rather than training longer.")
    return Hint("good", "Learning normally",
                f"Validation {name} went from {format_metric(stage.monitor, scores[0])} to {format_metric(stage.monitor, scores[-1])}.",
                "Training and validation are moving together, which means what it learns also works on examples it hasn't seen. "
                "Nothing needs changing.")


RULES = (_diverged, _unstable, _not_learning, _overfitting, _flattering_accuracy, _too_good, _surprised_by_test,
         _wants_more_time, _jumpy, _train_above_val)
