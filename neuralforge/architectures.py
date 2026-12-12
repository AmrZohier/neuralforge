"""Finds models, and builds them.

A model is a Python file with one `torch.nn.Module` in it. Those that come with the app are in neuralforge/models, and the
user's own in my_models. Two lines in the file are for the app: NAME, and READS, the kinds of data it works on.

Whatever the constructor takes with a default value becomes a setting in the app, explained by the "name: what it does" lines
under the class. Two arguments are filled in from the data: `inputs`, the shape of one example, and `outputs`, how many
numbers it must answer with. Code from elsewhere often calls these in_channels, input_size or num_classes, which works too.

Files are read here without running them. Only the process that trains or tries a model runs its code.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from .recipe import PROJECT, Model, setting

if TYPE_CHECKING:
    from torch import nn

BUILT_IN = Path(__file__).parent / "models"
OWN = PROJECT / "my_models"
KINDS = {"table": "Tables", "images": "Images", "series": "Time series"}
SHAPES = {"table": "(features,)", "images": "(channels, height, width)", "series": "(steps, features)"}
PLAIN = "mlp"  # its settings have no prefix, because runs from before there were other models store them that way

ALL_INPUTS = {"table": "inputs[0]", "images": "inputs[0] * inputs[1] * inputs[2]", "series": "inputs[1]"}
OTHER_NAMES = {  # what people call the shape of the data, and how to work it out
    "channels": {"images": "inputs[0]", "series": "inputs[1]", "table": "inputs[0]"},
    "size": ALL_INPUTS,
    "side": {"images": "inputs[1]"},
    "steps": {"series": "inputs[0]"},
}
CALLED = {
    "inputs": "inputs", "input_shape": "inputs", "in_shape": "inputs",
    **dict.fromkeys(("in_channels", "input_channels", "channels_in", "num_channels", "n_channels", "in_ch"), "channels"),
    **dict.fromkeys(("in_features", "input_size", "input_dim", "in_dim", "num_features", "n_features", "input_features", "num_inputs",
                     "n_inputs", "d_in", "feature_dim", "num_input_features"), "size"),
    **dict.fromkeys(("image_size", "img_size"), "side"),
    **dict.fromkeys(("seq_len", "sequence_length", "seq_length", "window", "window_size", "steps", "max_len"), "steps"),
    **dict.fromkeys(("outputs", "num_classes", "n_classes", "classes", "output_size", "output_dim", "out_features",
                     "out_dim", "num_outputs", "n_outputs", "d_out", "nb_classes"), "outputs"),
}


@dataclass(frozen=True)
class Parameter:
    """Something about a model the user can set."""

    name: str
    default: bool | int | float | str
    help: str


@dataclass(frozen=True)
class Architecture:
    id: str  # the file's name
    title: str
    about: str
    reads: tuple[str, ...]
    parameters: tuple[Parameter, ...]
    needs: tuple[str, ...]  # constructor arguments that come from the data
    class_name: str
    path: Path

    @property
    def own(self) -> bool:
        return self.path.parent != BUILT_IN

    @property
    def code(self) -> str:
        return self.path.read_text(encoding="utf-8")

    @property
    def layers_file(self) -> Path:
        """Where the layer builder keeps the layers it made this file from."""
        return self.path.with_suffix(".json")

    def setting_name(self, parameter: str) -> str:
        return parameter if self.id == PLAIN else f"{self.id}_{parameter}"

    def values(self, settings: dict) -> dict:
        """The model's own settings, by the names its constructor uses."""
        return {p.name: settings.get(self.setting_name(p.name), p.default) for p in self.parameters}

    def from_data(self, kind: str) -> dict[str, str]:
        """How to work out, from `inputs` and `outputs`, each argument that comes from the data."""
        found = {}
        for name in self.needs:
            meaning = CALLED[name]
            how = meaning if meaning in ("inputs", "outputs") else OTHER_NAMES[meaning].get(kind)
            if how is None:
                raise ValueError(f"{self.title} asks for {name}, which {KINDS[kind].lower()} don't have")
            found[name] = how
        return found


# ---- reading files
def read(path: Path) -> Architecture:
    """Describe a model file without running it. Raises ValueError with what to change when it can't be used."""
    code = path.read_text(encoding="utf-8")
    return describe(code, path)


def describe(code: str, path: Path) -> Architecture:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise ValueError(f"Line {e.lineno} isn't valid Python: {e.msg}") from None
    main = _main_class(tree)
    marks = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
             if isinstance(t, ast.Name) and t.id in ("NAME", "READS")}
    reads = tuple(k for k in marks.get("READS", KINDS) if k in KINDS)
    about, helps = _explanations(ast.get_docstring(main) or ast.get_docstring(tree) or "")
    parameters, needs = [], []
    for name, default in _arguments(main):
        if name in CALLED:
            needs.append(name)
        elif default is ...:
            raise ValueError(f"{main.name} needs a value for {name}, and the app doesn't know one. Give it a default, such as {name}=64.")
        elif isinstance(default, (bool, int, float, str)):
            parameters.append(Parameter(name, default, helps.get(name, "")))
    return Architecture(path.stem, marks.get("NAME", main.name), about, reads, tuple(parameters), tuple(needs), main.name, path)


def _main_class(tree: ast.Module) -> ast.ClassDef:
    """The model itself: the nn.Module that no other one in the file is made from."""
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    modules: list[str] = []
    for c in classes:
        bases = [ast.unparse(b) for b in c.bases]
        if any(b.split(".")[-1] == "Module" or b in modules for b in bases):
            modules.append(c.name)
    if not modules:
        raise ValueError("There is no model in this code. It needs a class that starts like: class MyModel(nn.Module):")
    used = {n.id for c in classes for n in ast.walk(c) if isinstance(n, ast.Name) and n.id != c.name}
    free = [name for name in modules if name not in used] or modules
    return next(c for c in classes if c.name == free[-1])


def _arguments(main: ast.ClassDef) -> list[tuple[str, object]]:
    """What the constructor takes, with each default. `...` means there is none, and None that it is too complicated to show."""
    init = next((n for n in main.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if not init:
        return []
    plain = [*init.args.posonlyargs, *init.args.args][1:]
    defaults = [...] * (len(plain) - len(init.args.defaults)) + list(init.args.defaults)[-len(plain):] if plain else []
    both = [*zip(plain, defaults), *zip(init.args.kwonlyargs, (... if d is None else d for d in init.args.kw_defaults))]

    def value(node):
        if node is ...:
            return ...
        try:
            return ast.literal_eval(node)
        except ValueError:
            return None
    return [(a.arg, value(d)) for a, d in both]


def _explanations(text: str) -> tuple[str, dict[str, str]]:
    """The description, and the lines that explain one setting each."""
    helps, words, last = {}, [], ""
    for line in text.splitlines():
        if found := re.match(r"\s*(\w+)(?: \([^)]*\))?: +(\S.*)", line):
            last = found[1]
            helps[last] = found[2]
        elif last and line.startswith(" "):  # the explanation goes on
            helps[last] += f" {line.strip()}"
        else:
            last = ""
            words.append(line)
    return " ".join(" ".join(words).split()), helps


# ---- every model there is
def find(folders: tuple[Path, ...] | None = None) -> tuple[dict[str, Architecture], list[str]]:
    """Every model by id, and a message for each file that can't be used."""
    found, problems = {}, []
    for folder in folders or (BUILT_IN, OWN):
        for path in sorted(folder.glob("[!_]*.py")):
            try:
                found[path.stem] = _read_once(path, path.stat().st_mtime_ns)
            except ValueError as e:
                problems.append(f"my_models/{path.name}: {e}")
    return found, problems


@cache
def _read_once(path: Path, changed: int) -> Architecture:
    return read(path)


def for_kind(kind: str) -> dict[str, Architecture]:
    return {a.id: a for a in find()[0].values() if kind in a.reads}


def ready_made(kind: str, first: str) -> tuple[Model, ...]:
    """One starting point for each model that reads this kind of data."""
    every = for_kind(kind)
    return tuple(Model(a.title, a.about, {"model": a.id}) for a in sorted(every.values(), key=lambda a: (a.id != first, a.own)))


def settings_fields(kind: str, first: str) -> list[tuple]:
    """Fields for a recipe's Settings: which model, and everything that can be set about each one."""
    every = for_kind(kind)
    fields = [("model", str, setting(first, "The kind of neural network to train.", kind="model", choices=tuple(every), names={a.id: a.title for a in every.values()}, main=True))]
    for a in every.values():
        for p in a.parameters:
            number = isinstance(p.default, (int, float)) and not isinstance(p.default, bool)
            share = number and "drop" in p.name
            low, high = (0.0, 0.95) if share else (0, 1_000_000) if isinstance(p.default, int) else (-1e9, 1e9)
            fields.append((a.setting_name(p.name), type(p.default), setting(
                p.default, p.help or f"Passed to {a.class_name} as {p.name}.", label=f"{a.title} {p.name.replace('_', ' ')}", low=low if number else None,
                high=high if number else None, without=0.0 if share else None, only_if=("model", a.id), only_then=True)))
    return fields


# ---- adding one
def new_id(title: str) -> str:
    """A file name for a model that no other model has."""
    base = re.sub(r"\W+", "_", title.lower(), flags=re.ASCII).strip("_") or "model"
    base = f"model_{base}" if base[0].isdigit() else base
    taken, name, n = find()[0], base, 2
    while name in taken or (OWN / f"{name}.py").exists():
        name, n = f"{base}_{n}", n + 1
    return name


def with_marks(code: str, title: str, reads: tuple[str, ...]) -> str:
    """The code with its NAME and READS lines set, whatever it had before."""
    head, body = _split_marks(code)
    quoted = title.replace("\\", "").replace('"', "'")
    kinds = ", ".join(f'"{r}"' for r in reads) + ("," if len(reads) == 1 else "")
    return f'{head}\n\nNAME = "{quoted}"\nREADS = ({kinds})\n\n\n{body}\n'


def without_marks(code: str) -> str:
    """The code as it would be outside this app."""
    return "\n\n\n".join(_split_marks(code)) + "\n"


def _split_marks(code: str) -> tuple[str, str]:
    """What comes before the first class or function, and the rest, both without the two lines for the app."""
    tree, lines = ast.parse(code), code.splitlines()
    marks = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("NAME", "READS") for t in n.targets)]
    drop = {i for n in marks for i in range(n.lineno, n.end_lineno + 1)}
    first = next(n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)))
    start = min([first.lineno, *(d.lineno for d in first.decorator_list)])
    kept = [(i, line) for i, line in enumerate(lines, 1) if i not in drop]
    return "\n".join(line for i, line in kept if i < start).strip(), "\n".join(line for i, line in kept if i >= start).strip()


def save(code: str, title: str, reads: tuple[str, ...], replacing: Architecture | None = None) -> Architecture:
    """Keep a model in my_models. Raises ValueError when the code can't be used, and then changes nothing."""
    path = replacing.path if replacing else OWN / f"{new_id(title)}.py"
    describe(code, path)
    code = with_marks(code, title, reads)
    found = describe(code, path)
    for kind in reads:
        found.from_data(kind)
    OWN.mkdir(exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return found


# ---- running one
def construct(model: Architecture, kind: str, inputs: tuple[int, ...], outputs: int, settings: dict) -> "nn.Module":
    """Build the model for data of this shape. This runs the code in its file."""
    name = f"neuralforge_model_{model.path.stem}"
    spec = importlib.util.spec_from_file_location(name, model.path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    from_data = {k: eval(how, {}, {"inputs": inputs, "outputs": outputs}) for k, how in model.from_data(kind).items()}
    return getattr(module, model.class_name)(**from_data, **model.values(settings))
