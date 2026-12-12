"""The interface a training project implements.

A Recipe says what is special about a project: its settings, data, model and loss.
Everything else (loop, GPU, checkpoints, resume, early stopping, charts, hints) is the
trainer's job and is the same for every recipe.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from .hints import Hint
    from .history import History
    from .trainer import Run


def setting(default, help: str, *, label: str = "", group: str = "Model", choices: tuple = (),
            low: float | None = None, high: float | None = None, kind: str = "", without: Any = None,
            only_if: tuple[str, Any] | None = None, only_then: bool = False, main: bool = False, names: dict[str, str] | None = None) -> Any:
    """One field of a recipe's Settings. The app builds its form, checks and explanations from this.

    `kind` picks a special editor: "dataset" (a registered table), "images" (a registered folder of images), "column" or
    "columns" (from the chosen dataset), "model" (a file in models or my_models). `without` is the value that switches this part of the method off; papers
    then suggest testing the method without it. `only_if` is a (setting, value) pair: unless that setting
    has that value, this one does nothing and the form hides it; with `only_then` it isn't even stored, so adding a model
    to the app doesn't change the settings of any other. `names` says what to call each choice. `main` settings are always in view; the form
    folds the others away.
    """
    meta = {"help": help, "label": label, "group": group, "choices": choices, "low": low, "high": high, "kind": kind,
            "without": without, "only_if": only_if, "only_then": only_then, "main": main, "names": names or {}}
    if isinstance(default, list):
        return field(default_factory=lambda: list(default), metadata=meta)
    return field(default=default, metadata=meta)


@dataclass
class Settings:
    """Settings every recipe has. Subclass it to add your own."""

    epochs: int = setting(
        20, "How many times the model sees the whole training set. Too few and it has not finished learning; "
        "extra epochs are safe because the best version is kept and training stops early when it stops improving.",
        group="Training", low=1, high=100_000, main=True)
    batch_size: int = setting(
        256, "How many examples the model looks at before each small correction. Bigger batches run faster and give "
        "steadier steps; smaller ones are noisier, which sometimes generalises better.",
        group="Training", low=1, high=1_000_000)
    learning_rate: float = setting(
        1e-3, "How big each correction is. This is the setting that matters most. Too high and the loss jumps or "
        "explodes; too low and learning crawls. 0.001 is a good first try with Adam.",
        group="Training", low=1e-8, high=10.0)
    optimizer: str = setting(
        "adamw", "The rule that turns gradients into corrections. AdamW adapts the step for each weight and is a safe "
        "default. SGD is simpler and needs more careful tuning of the learning rate.",
        group="Training", choices=("adamw", "adam", "sgd"))
    schedule: str = setting(
        "cosine", "How the learning rate changes during training. Cosine starts at full size and glides down to zero, "
        "so the model takes big steps first and fine adjustments last.",
        group="Training", choices=("cosine", "constant"))
    weight_decay: float = setting(
        0.01, "Gently pulls the weights towards zero so the model prefers simpler solutions. More of it fights overfitting.",
        group="Training", low=0.0, high=10.0)
    patience: int = setting(
        5, "Stop early when the validation score has not improved for this many epochs. 0 turns early stopping off.",
        label="Early stopping patience", group="Training", low=0, high=10_000)
    grad_clip: float = setting(
        1.0, "Caps the size of any single correction, which protects against sudden explosions. 0 turns it off.",
        label="Gradient clipping", group="Training", low=0.0, high=1e6)
    seed: int = setting(
        0, "Fixes the random choices (starting weights, shuffling) so a run can be repeated exactly. "
        "For a paper, run at least three seeds and report the spread.",
        group="Training", low=0, high=2**31 - 1)
    device: str = setting(
        "auto", "Where to train. Auto uses the GPU when there is one.", group="Training", choices=("auto", "cuda", "cpu"))

    @classmethod
    def from_dict(cls, values: dict) -> "Settings":
        """Build settings from plain values. Raises ValueError with a readable message when one is wrong."""
        fields = {f.name: f for f in dataclasses.fields(cls)}
        unknown = sorted(set(values) - set(fields))
        if unknown:
            raise ValueError(f"Unknown setting: {', '.join(unknown)}")
        out = cls()
        for name, value in values.items():
            setattr(out, name, _checked(fields[name], getattr(out, name), value))
        return out

    def to_dict(self) -> dict:
        values = dataclasses.asdict(self)
        return {f.name: values[f.name] for f in dataclasses.fields(self) if not f.metadata["only_then"] or applies(f, values)}


def applies(f: dataclasses.Field, settings: dict) -> bool:
    """Whether a setting does anything, given the others."""
    condition = f.metadata["only_if"]
    return condition is None or settings.get(condition[0]) == condition[1]


def shown(f: dataclasses.Field | None, value) -> str:
    """A setting's value in words."""
    if value is None:
        return "not used"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, list):
        return ", ".join(value) or "none"
    return str(f.metadata["names"].get(value, value) if f else value) or "none"


def label_of(f: dataclasses.Field) -> str:
    return f.metadata.get("label") or f.name.replace("_", " ").capitalize()


def phrase(f: dataclasses.Field) -> str:
    """The label for the middle of a sentence. Names such as LSTM keep their capitals."""
    label = label_of(f)
    return label if label[:2].isupper() else label[0].lower() + label[1:]


def _checked(f: dataclasses.Field, default, value):
    meta, label = f.metadata, label_of(f)
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{label} must be on or off")
        return value
    if isinstance(default, (int, float)):
        kind = type(default)
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a number, not {value!r}") from None
        if kind is int and number % 1 != 0:
            raise ValueError(f"{label} must be a whole number")
        low, high = meta.get("low"), meta.get("high")
        if not ((low is None or number >= low) and (high is None or number <= high)):
            raise ValueError(f"{label} must be between {low:g} and {high:g}")
        return kind(number)
    if isinstance(default, list):
        return [str(v) for v in value]
    if meta.get("choices") and value not in meta["choices"] and meta["kind"] != "model":  # a run may outlive the model's file
        raise ValueError(f"{label} must be one of: {', '.join(meta['choices'])}")
    return str(value)


def complete(recipe: "type[Recipe]", values: dict) -> dict:
    """The same settings with the recipe's defaults filled in."""
    known = recipe.Settings.__dataclass_fields__
    return recipe.Settings.from_dict({k: v for k, v in values.items() if k in known}).to_dict()


@dataclass(frozen=True)
class Model:
    """A ready-made choice of settings that people can pick by name, before anything is trained."""

    name: str
    about: str
    settings: dict = field(default_factory=dict)


@dataclass
class Stage:
    """One model trained with one loss. Most recipes have one; NCM-style recipes have several.

    train:     a sized iterable of batches. One pass over it is one epoch.
    loss:      called with a batch, returns {"loss": tensor, ...other numbers to chart}.
    evaluate:  called after each epoch without gradients, returns {"val_loss": ..., ...}.
    reference: what a trivial guess would score on the same metrics, so hints can tell whether
               the model has learned anything.
    watch:     returns pictures (see pictures.py) of what the model is doing right now. Called every
               second or so without gradients; it cannot affect the training.
    about:     one sentence on what this stage is for. Worth writing when there are several.
    """

    name: str
    model: "torch.nn.Module"
    train: Iterable
    loss: Callable[[Any], dict]
    evaluate: Callable[[], dict[str, float]]
    monitor: str = "val_loss"
    goal: str = "min"
    epochs: int | None = None
    learning_rate: float | None = None
    reference: dict[str, float] = field(default_factory=dict)
    watch: Callable[[], list[dict]] | None = None
    about: str = ""


class Recipe:
    """Subclass this in a file under my_recipes/ and it appears in the app."""

    name = ""
    title = ""
    about = ""
    Settings = Settings
    models: tuple[Model, ...] = (Model("Standard", "This recipe with its usual settings."),)

    def stages(self, run: "Run") -> Iterator[Stage]:
        """Yield the stages in order. Each is fully trained, and its best weights are loaded,
        before the next one is asked for, so a later stage can use an earlier model."""
        raise NotImplementedError

    def finish(self, run: "Run") -> dict[str, float]:
        """Score the trained model on data it has never influenced. Returns the final numbers."""
        return {}

    @staticmethod
    def hints(history: "History", settings: dict, state: str) -> "list[Hint]":
        """Advice that only makes sense for this recipe. Shown with the general hints."""
        return []


PROJECT = Path(__file__).resolve().parent.parent
RECIPE_DIRS = (Path(__file__).parent / "recipes", PROJECT / "my_recipes")


def load_recipes(dirs: Iterable[Path] = RECIPE_DIRS) -> tuple[dict[str, type[Recipe]], list[str]]:
    """Import every recipe file. Returns the recipes by name, and a message for each file that failed."""
    found: dict[str, type[Recipe]] = {}
    problems: list[str] = []
    for folder in dirs:
        for path in sorted(Path(folder).glob("[!_]*.py")):
            module_name = f"neuralforge_recipe_{path.stem}"
            if path.parent == RECIPE_DIRS[0]:
                module_name = f"neuralforge.recipes.{path.stem}"
            try:
                spec = importlib.util.spec_from_file_location(module_name, path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
            except Exception as e:  # a broken user file must not stop the app from opening
                problems.append(f"{path.name}: {type(e).__name__}: {e}")
                continue
            for item in vars(module).values():
                if isinstance(item, type) and issubclass(item, Recipe) and item.__module__ == module_name and item.name:
                    found[item.name] = item
    return found, problems
