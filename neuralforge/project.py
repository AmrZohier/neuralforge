"""Turns trained models into a project of their own: readable code that runs without this app.

The code is the code that trained them. The model, the data preparation and the puzzles are the same files the app uses, and
project_files holds the rest: a plain training loop, scoring, predictions and tests. Trained again with the same seed, a model
gets the same scores as in the app.
"""
from __future__ import annotations

import ast
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from . import architectures
from .compare import Method
from .files import read_json
from .hints import metric_name
from .history import History
from .network import with_new_names
from .papers import Paper
from .recipe import PROJECT, Recipe, complete
from .workspace import RunRecord, console_python

ENGINE = Path(__file__).parent
TEMPLATES = ENGINE / "project_files"
LARGEST_DATASET = 300_000_000  # bytes; a bigger one is not copied
PATIENCE = 180  # seconds for a saved project to describe its models
KINDS = ("table", "images", "series")
INPUTS = {"table": "TableInputs", "images": "ImageInputs", "series": "SeriesInputs"}
NEW_DATA = {"table": "a table with the same columns", "images": "an image or a folder of images", "series": "a table with the newest rows"}
PACKAGES = {"table": ("torch", "numpy", "pandas", "pyarrow"), "images": ("torch", "numpy", "pillow"), "series": ("torch", "numpy", "pandas", "pyarrow"),
            "puzzle": ("torch", "numpy")}
WHAT = {"models": "The neural networks. Start here.", "data": "Reads the data, splits it, and prepares it for the model.", "data.py": "Makes the puzzles and their solutions.",
        "solver.py": "Puts a solver together from the parts in ncm/.", "ncm": "Next-Concept Modeling: the vocabulary of concepts, and the model that answers in them.",
        "puzzles": "The rules of each puzzle, a generator and an exact solver.", "train.py": "Trains one model from a config.", "training.py": "The training loop.",
        "batches.py": "Hands out the training examples in a new order each epoch.", "evaluate.py": "Scores a trained model on the test set.",
        "predict.py": "Uses a trained model on new data.", "describe.py": "Lists a model's layers.", "recipe.py": "The data, the model and the loss.",
        "neuralforge": "The training loop that runs recipe.py.", "configs": "The settings of each model.", "datasets": "The data.",
        "results": "The trained weights and scores of every run.", "docs": "The layers of each model.", "tests": "Quick checks of the code.",
        "requirements.txt": "The packages it needs."}


@dataclass
class Project:
    """Everything that goes in the folder. Nothing is written until `save`."""

    title: str
    recipe: str
    files: dict[str, str] = field(default_factory=dict)  # path in the project -> text
    datasets: dict[str, Path] = field(default_factory=dict)  # path in the project -> where it is now
    left_out: dict[str, Path] = field(default_factory=dict)  # datasets that are too big to copy
    trained: dict[str, tuple[RunRecord, dict]] = field(default_factory=dict)  # folder in the project -> the run and its config


def project_of(chosen: list[Method], title: str, recipes: dict[str, type[Recipe]]) -> Project:
    """One project for models trained with the same recipe. Takes every finished seed along."""
    recipe = recipes[chosen[0].recipe]
    project = Project(title, recipe.name)
    used, configs = {}, {}
    for method in chosen:
        name = _free_name(_slug(method.name), configs)
        model = _model_of(method) if recipe.name in KINDS else None
        used[name], configs[name] = model, _config(method, recipe, model, project)
        for run in method.finished:
            project.trained[f"results/{name}-seed-{run.info['settings']['seed']}"] = (run, configs[name])

    files = project.files
    files["README.md"] = ""  # first in the list, written last
    _add_code(project, recipe, list(used.values()), configs)
    for name, config in configs.items():
        files[f"configs/{name}.json"] = _json(config)
    for folder, (run, config) in project.trained.items():
        files[f"{folder}/scores.json"] = _json({"test": run.status["final"], "epochs": _epochs(run)})
    files["README.md"] = _readme(project, recipe, dict(zip(configs, chosen)), used, configs)
    return project


def export_code(paper: Paper, chosen: list[Method], recipes: dict[str, type[Recipe]]) -> Path:
    """Save the code of everything a paper compares, in its folder. An earlier copy is left alone, since it may have been changed."""
    folder, kinds = folder_for(paper.folder, "code"), dict.fromkeys(m.recipe for m in chosen if m.recipe in recipes)
    if not kinds:
        raise ValueError("Choose the models for this paper first")
    for kind in kinds:
        place = folder / kind if len(kinds) > 1 else folder
        if problem := save(project_of([m for m in chosen if m.recipe == kind], paper.name, recipes), place):
            raise ValueError(f"The code is in {place}, but it didn't run: {problem}")
    return folder


def save(project: Project, folder: Path) -> str:
    """Write the project, then run it once to list its layers. Returns what went wrong then, or nothing."""
    for source in project.datasets.values():
        if source in folder.parents:
            raise ValueError(f"That is inside the data, {source}. Choose another place.")
    for name, text in project.files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    for name, source in project.datasets.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, folder / name, dirs_exist_ok=True)
        else:
            shutil.copy2(source, folder / name)
    for name, (run, config) in project.trained.items():
        _save_weights(project, run, config, folder / name)
    return _describe(project, folder) if project.recipe in KINDS else ""


def folder_for(parent: Path, title: str) -> Path:
    """A new folder that doesn't exist yet."""
    name, folder, n = _slug(title), parent / _slug(title), 2
    while folder.exists():
        folder, n = parent / f"{name}-{n}", n + 1
    return folder


# ---- settings
def _config(method: Method, recipe: type[Recipe], model: architectures.Architecture | None, project: Project) -> dict[str, dict]:
    """The settings in three groups, with the model's own ones under the names its code uses."""
    fields = recipe.Settings.__dataclass_fields__
    settings = complete(recipe, method.settings) | {"seed": min(method.seeds, default=0), "device": "auto"}
    config: dict[str, dict] = {"model": {}, "data": {}, "training": {}}
    for name, value in settings.items():
        if fields[name].metadata["kind"] in ("dataset", "images") and value:
            value = _dataset(project, method, value)
        config.setdefault(fields[name].metadata["group"].lower(), {})[name] = value
    if model:
        config["model"] = {"name": model.id} | model.values(method.settings)
    elif recipe.name == "puzzle":
        config["model"] = {"name": config["model"].pop("model")} | config["model"]
    return {group: values for group, values in config.items() if values}


def _dataset(project: Project, method: Method, name: str) -> str:
    """Where a dataset will be in the project."""
    source = next((Path(r.info["datasets"][name]) for r in method.runs if name in r.info["datasets"]), None)
    if source is None:
        return name
    target = f"datasets/{source.name}"
    there = source.exists()
    size = sum(f.stat().st_size for f in source.rglob("*") if f.is_file()) if source.is_dir() else source.stat().st_size if there else 0
    (project.datasets if there and size <= LARGEST_DATASET else project.left_out)[target] = source
    return target


def _model_of(method: Method) -> architectures.Architecture:
    """The file that was trained, or will be."""
    wanted = method.settings["model"]
    kept = next((p for r in method.runs if (p := r.folder / "model" / f"{wanted}.py").exists()), None)
    if kept:
        return architectures.read(kept)
    known = architectures.find()[0]
    if wanted not in known:
        raise ValueError(f"The model {wanted!r} is no longer there")
    return known[wanted]


# ---- code
def _add_code(project: Project, recipe: type[Recipe], models: list, configs: dict) -> None:
    files, kind = project.files, recipe.name
    if kind not in PACKAGES:
        _add_custom(project, recipe)
        return
    if kind == "puzzle":
        for package in ("ncm", "puzzles"):
            files |= {f"{package}/{p.name}": _text(p) for p in sorted((ENGINE / package).glob("*.py"))}
        for name in ("solver.py", "data.py", "train.py", "evaluate.py"):
            files[name] = _text(TEMPLATES / "puzzle" / name)
        tests = {"tests/test_puzzles.py": _text(TEMPLATES / "puzzle" / "test_puzzles.py")}
    else:
        examples, config = TEMPLATES / "examples", next(iter(configs.values()))
        every = {m.id: m for m in models}
        files |= {f"models/{m.id}.py": architectures.without_marks(m.code) for m in every.values()}
        files["models/inputs.py"] = _only(_text(ENGINE / "network.py"), (INPUTS[kind], "Network"))
        files["models/__init__.py"] = _models_init(list(every.values()), kind)
        files["data/__init__.py"] = _text(examples / kind / "data.py")
        files |= {"table": {"data/tables.py": _text(ENGINE / "data.py")}, "images": {"data/images.py": _text(ENGINE / "image_data.py")},
                  "series": {"data/series.py": _text(ENGINE / "series_data.py"), "data/tables.py": _text(examples / "series" / "tables.py")}}[kind]
        size = config["data"].get("image_size")
        shape = {"table": ((12,), "features"), "images": ((3, size, size), "channels, height, width"), "series": ((config["data"].get("window"), 6), "steps, features")}[kind]
        blanks = {"NEW_DATA": NEW_DATA[kind], "SHAPE": str(shape[0]), "SHAPE_NAMES": shape[1], "SCORE_BATCH": str(8192 if kind == "table" else 256)}
        for name in ("train.py", "evaluate.py", "predict.py", "describe.py"):
            files[name] = _filled(_text(examples / name), blanks)
        tests = {"tests/test_model.py": _filled(_text(examples / "test_model.py"), blanks)}
    files["training.py"], files["batches.py"] = _text(TEMPLATES / "training.py"), _text(ENGINE / "batches.py")
    files |= tests | {"pytest.ini": "[pytest]\npythonpath = .\ntestpaths = tests\n", "requirements.txt": _requirements((*PACKAGES[kind], "pytest"))}


def _models_init(models: list[architectures.Architecture], kind: str) -> str:
    """models/__init__.py, which knows every model by name."""
    choices = []
    for m in models:
        from_data = ", ".join(f"{name}={how}" for name, how in m.from_data(kind).items())
        choices.append(f'    if name == "{m.id}":\n        return {m.class_name}({from_data}, **settings)\n')
    imports = "".join(f"from .{m.id} import {m.class_name}\n" for m in sorted(models, key=lambda m: m.id))
    return f'''"""Every model in this project, by name."""
from torch import nn

from .inputs import Network
{imports}

def make_model(settings: dict, inputs: tuple[int, ...], outputs: int) -> nn.Module:
    """`inputs` is the shape of one example: {architectures.SHAPES[kind]}. The model answers with `outputs` numbers."""
    settings = dict(settings)
    name = settings.pop("name")
{"".join(choices)}    raise ValueError(f"There is no model called {{name!r}}")


def build(settings: dict, inputs: nn.Module, outputs: int) -> Network:
    """The whole network: `inputs` prepares the data, and the model reads what comes out of it."""
    return Network(inputs, make_model(settings, inputs.shape, outputs))
'''


def _add_custom(project: Project, recipe: type[Recipe]) -> None:
    """A recipe from my_recipes can do anything, so it keeps the training loop it was written for."""
    files, source = project.files, Path(sys.modules[recipe.__module__].__file__)
    files["recipe.py"] = _text(source)
    files["train.py"] = _filled(_text(TEMPLATES / "custom" / "train.py"), {"RECIPE": recipe.__name__})
    waiting, done = [source, ENGINE / "trainer.py", ENGINE / "__init__.py"], set()
    while waiting:
        path = waiting.pop()
        if path in done:
            continue
        done.add(path)
        if path != source:
            files[f"neuralforge/{path.relative_to(ENGINE).as_posix()}"] = _text(path)
        waiting += _own_imports(path)
    files["requirements.txt"] = _requirements(("torch", "numpy", "pandas", "pillow"))


def _own_imports(path: Path) -> list[Path]:
    """The files of this app that a file needs."""
    found = []
    for node in ast.walk(ast.parse(_text(path))):
        if not isinstance(node, ast.ImportFrom) or not (node.level or (node.module or "").startswith("neuralforge")):
            continue
        base = path.parents[node.level - 1] if node.level else PROJECT
        base = base.joinpath(*(node.module or "").split("."))
        for place in (base.with_suffix(".py"), base / "__init__.py", *(base / f"{a.name}.py" for a in node.names)):
            if place.exists() and ENGINE in place.parents:
                found.append(place)
    return found


def _only(code: str, classes: tuple[str, ...]) -> str:
    """A file with just these classes in it, and the imports they need."""
    tree, lines = ast.parse(code), code.splitlines()

    def source(node: ast.stmt) -> str:
        return "\n".join(lines[node.lineno - 1:node.end_lineno])
    kept = "\n\n\n".join(source(n) for n in tree.body if isinstance(n, ast.ClassDef) and n.name in classes)
    imports = [source(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and (n.names[0].name == "annotations" or any(
        re.search(rf"\b{a.asname or a.name}\b\.", kept) for a in n.names))]
    return f'"""{ast.get_docstring(tree)}"""\n{imports[0]}\n\n{"\n".join(imports[1:])}\n\n\n{kept}\n'


def _filled(text: str, blanks: dict[str, str]) -> str:
    return re.sub(r"\{\{(\w+)\}\}", lambda found: blanks[found[1]], text)


def _requirements(packages: tuple[str, ...]) -> str:
    return "".join(f"{name}>={'.'.join(importlib.metadata.version(name).split('+')[0].split('.')[:2])}\n" for name in packages)


# ---- results
def _epochs(run: RunRecord) -> dict[str, list[dict]]:
    return {stage.name: [{"epoch": e["epoch"], "train_loss": e["train"]["loss"], **e["val"]} for e in stage.finished] for stage in History(run.folder).stages}


def _save_weights(project: Project, run: RunRecord, config: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    best = {p.name.removesuffix(".best.pt"): p for p in (run.folder / "checkpoints").glob("*.best.pt")}
    config = config | {"training": config["training"] | {"seed": run.info["settings"]["seed"]}}
    if project.recipe in KINDS:
        saved = {"config": config, "preprocessing": read_json(run.folder / "preprocessing.json"), "model": with_new_names(_weights(best["model"]))}
    elif project.recipe == "puzzle":
        parts = {"concepts": "vocabulary", "model": "practice" if "practice" in best else "solver"}
        saved = {"config": config, "model": {f"{part}.{k}": v for part, stage in parts.items() if stage in best for k, v in _weights(best[stage]).items()}}
    else:
        saved = {"config": config, "stages": {name: _weights(path) for name, path in best.items()}}
    torch.save(saved, folder / "weights.pt")


def _weights(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu")["model"]


def _describe(project: Project, folder: Path) -> str:
    """Write docs/architecture.md with the project's own code, which also shows that the code runs."""
    parts = {}
    for name in project.trained:
        parts.setdefault(name.rsplit("-seed-", 1)[0].removeprefix("results/"), name)
    sections = ["# The layers of each model\n"]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    for model, name in parts.items():
        try:
            done = subprocess.run([console_python(), "describe.py", name], cwd=folder, capture_output=True, text=True, encoding="utf-8", timeout=PATIENCE,
                                  env=os.environ | {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}, creationflags=flags, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return f"{model} took more than {PATIENCE} seconds to load"
        if done.returncode:
            return done.stderr.strip().splitlines()[-1]
        sections.append(f"## {model}\n\n{done.stdout}")
    if parts:
        (folder / "docs").mkdir(exist_ok=True)
        (folder / "docs" / "architecture.md").write_text("\n".join(sections), encoding="utf-8")
    return ""


# ---- the readme
def _readme(project: Project, recipe: type[Recipe], methods: dict[str, Method], used: dict, configs: dict) -> str:
    first = next(iter(configs))
    parts = [f"# {project.title}", recipe.about]
    if data := _about_data(project, recipe, next(iter(methods.values()))):
        parts.append(f"## Data\n\n{data}")
    models = ["## Models"]
    for name, method in methods.items():
        a = used[name]
        size = f" {method.parameters:,} parameters." if method.parameters else ""
        about = f"{a.about} The code is in [models/{a.id}.py](models/{a.id}.py)." if a else ""
        models.append(f"**{name}**: {' '.join(f'{about}{size}'.split()) or 'Not trained yet.'} Settings: [configs/{name}.json](configs/{name}.json).")
    parts.append("\n\n".join(models))
    if project.trained:
        parts.append(_results(methods))
    run = ["pip install -r requirements.txt", f"python train.py configs/{first}.json --seed 0"]
    kind = recipe.name
    if project.trained and kind in PACKAGES:
        trained = next(iter(project.trained))
        run.append(f"python evaluate.py {trained}")
        if kind in KINDS:
            run += [f"python predict.py {trained} <{NEW_DATA[kind]}>", f"python describe.py {trained}"]
    if "pytest.ini" in project.files:
        run.append("python -m pytest")
    parts.append("## Run it\n\nPython 3.12 or newer. For an NVIDIA GPU, install PyTorch from pytorch.org first.\n\n```\n" + "\n".join(run) + "\n```\n\n"
                 "Training writes to `runs/`, and never touches `results/`. The same seed gives the same scores on the same kind of GPU with the same version of "
                 f"PyTorch. The results here were made with PyTorch {torch.__version__}.")
    parts.append("## What is where\n\n" + _map(project))
    if kind == "puzzle":
        parts.append("## Where the method comes from\n\nThe concepts model follows the description in \"Next-Concept Modeling\" (Hazy Research, arXiv 2610.14162). "
                     "The code in `ncm/` was written for this project from that description; no upstream code is used.")
    return "\n\n".join(parts) + "\n"


def _about_data(project: Project, recipe: type[Recipe], method: Method) -> str:
    if recipe.name == "puzzle":
        s = method.settings
        return f"Puzzles are made by the code: {s['train_puzzles']:,} for training, {s['val_puzzles']:,} for validation and {s['test_puzzles']:,} for the test. No puzzle is in two sets."
    words = [f"`{name}`" for name in project.datasets]
    words += [f"`{name}` is not included, because it is too big or was moved. Put a copy there before training." for name in project.left_out]
    run = next(iter(method.finished), None)
    rows = (read_json(run.folder / "preprocessing.json", {}) if run else {}).get("rows" if recipe.name != "images" else "images")
    if rows:
        words.append("Split into " + ", ".join(f"{n:,} {'validation' if name == 'val' else name}" for name, n in rows.items()) + f" {'images' if recipe.name == 'images' else 'examples'}.")
    return "\n\n".join([", ".join(words[:len(project.datasets)]), *words[len(project.datasets):], *(History(run.folder).notes if run else [])]).strip()


def _results(methods: dict[str, Method]) -> str:
    done = {name: m for name, m in methods.items() if m.finished}
    metrics = [k for k in dict.fromkeys(k for m in done.values() for k in m.metrics) if not k.startswith(("recall_", "milliseconds"))][:6]
    table = [["Model", "Seeds", *(metric_name(k) for k in metrics)], ["---"] * (len(metrics) + 2)]
    for name, m in done.items():
        scores = [m.score(k) for k in metrics]
        table.append([name, str(len(m.seeds)), *(s.text if s else "" for s in scores)])
    return "## Results\n\nOn the test set, which is only used once, at the end. With three or more seeds: the average and its 95% confidence interval.\n\n" + \
        "\n".join(f"| {' | '.join(row)} |" for row in table)


def _map(project: Project) -> str:
    there = {name.split("/")[0] for name in (*project.files, *project.datasets, *(["docs/"] if project.trained and project.recipe in KINDS else []))}
    return "| | |\n|---|---|\n" + "\n".join(f"| `{name}{'' if '.' in name else '/'}` | {words} |" for name, words in WHAT.items() if name in there)


# ---- small things
def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _json(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "model"


def _free_name(name: str, taken: dict) -> str:
    return next(n for n in (name, *(f"{name}-{i}" for i in range(2, 1000))) if n not in taken)
