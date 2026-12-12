"""Figures for a paper, drawn from what runs recorded.

Styled by SciencePlots (https://github.com/garrettj403/SciencePlots, MIT). Each figure is saved as a PDF, which stays sharp
at any size, and as a PNG for slides and documents.
"""
from __future__ import annotations

import base64
import io
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import scienceplots  # noqa: F401  (importing it registers its styles)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure as Sheet
from matplotlib.patches import Circle, Rectangle
from PIL import Image

from .compare import ENOUGH_SEEDS, Method, learning_curve
from .hints import is_percentage, metric_name
from .history import History, Recording, StageHistory
from .palette import SERIES_ON_LIGHT as SERIES
from .palette import colour_of
from .workspace import RunRecord

COLUMN, PAGE = 3.5, 7.2  # inches: one column, and the full width of a two-column page
GALLERY = 8  # small images next to each other
GREY, LIGHT, RED = "#666666", "#d9d9d9", "#dc3c3d"
RANGE = {True: "its 95% confidence interval", False: "its 95% confidence interval (the range of the scores where there are fewer than three seeds)"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", SERIES[0]])


@dataclass
class Figure:
    name: str  # the file name
    caption: str
    size: tuple[float, float]
    draw: Callable[[Sheet], None]


def save(figures: list[Figure], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with matplotlib.style.context(["science", "no-latex", {"pdf.fonttype": 42}]):
        for figure in figures:
            sheet = Sheet(figsize=figure.size, layout="constrained")
            figure.draw(sheet)
            for kind in ("pdf", "png"):
                sheet.savefig(folder / f"{figure.name}.{kind}", dpi=300)


# ---- comparing methods
def comparison(chosen: list[Method], metric: str) -> list[Figure]:
    done = [m for m in chosen if m.score(metric)]
    if not done:
        return []
    percent = is_percentage(metric)
    name = metric_name(metric) + (" (%)" if percent else "")
    seeds = sorted({len(m.seeds) for m in done})
    over = f"{seeds[0]} seed{'s' if seeds[0] != 1 else ''}" if len(seeds) == 1 else f"{seeds[0]} to {seeds[-1]} seeds"
    spread = RANGE[min(seeds) >= ENOUGH_SEEDS]

    def scores(sheet: Sheet) -> None:
        axes = sheet.subplots()
        for i, method in enumerate(done):
            score = method.score(metric)
            times = 100 if percent else 1
            axes.errorbar(i, times * score.mean, yerr=[[times * (score.mean - score.low)], [times * (score.high - score.mean)]],
                          fmt="_", color=SERIES[i % 8], markersize=14, capsize=4, lw=1.2)
            offsets = np.linspace(-0.12, 0.12, len(score.values)) if len(score.values) > 1 else [0.0]
            axes.scatter(i + np.array(offsets), times * np.array(score.values), s=9, color=SERIES[i % 8], alpha=0.6, lw=0)
        axes.set_xticks(range(len(done)), [_wrapped(m.name) for m in done])
        axes.tick_params(axis="x", which="minor", bottom=False, top=False)
        axes.set_xlim(-0.6, len(done) - 0.4)
        axes.set_ylabel(name)

    found = [Figure("scores", f"{metric_name(metric)} on the test set. Dots are single seeds ({over}); bars show the mean and {spread}.",
                    (max(COLUMN, min(PAGE, 0.9 * len(done))), 2.4), scores)]

    during = metric.replace("test_", "val_")
    curves = [(m, *learning_curve(m, during)) for m in done]
    curves = [c for c in curves if len(c[1]) > 1]
    if curves:
        def learning(sheet: Sheet) -> None:
            axes = sheet.subplots()
            times = 100 if percent else 1
            for i, (method, epochs, points) in enumerate(curves):
                middle = times * np.array([p.mean for p in points])
                axes.plot(epochs, middle, color=SERIES[done.index(method) % 8], label=method.name)
                if len(method.finished) > 1:
                    low, high = (times * np.array([getattr(p, end) for p in points]) for end in ("low", "high"))
                    axes.fill_between(epochs, low, high, color=SERIES[done.index(method) % 8], alpha=0.18, lw=0)
            if percent:
                axes.set_ylim(max(0, axes.get_ylim()[0]), min(101, axes.get_ylim()[1]))
            axes.set_xlabel("Epoch")
            axes.set_ylabel(f"Validation {name[0].lower() + name[1:]}")
            axes.legend()
        found.append(Figure("learning_curves", f"Validation {metric_name(metric).lower()} during training: mean over seeds, with {spread} shaded.",
                            (COLUMN, 2.5), learning))
    return found


# ---- one run
def of_run(run: RunRecord) -> list[Figure]:
    """Every figure a run can offer: its curves, its pictures, and how the pictures changed while it learned."""
    found = [_curves(stage) for stage in History(run.folder).stages if len(stage.finished) > 1]
    recording = Recording(run.folder)
    for stage, frames in recording.stages.items():
        for i, picture in enumerate(frames[-1]["pictures"]):
            found.append(Figure(_slug(picture["title"] if stage == "test" else f"{stage} {picture['title']}"), f"{picture['title']}. {picture['about']}",
                                _size(picture), lambda sheet, p=picture: draw_picture(sheet, p)))
            if i == 0 and len(frames) > 2:
                found.append(_evolution(stage, frames))
    return found


def _curves(stage: StageHistory) -> Figure:
    metrics = [m for m in stage.finished[0]["val"]][:3]

    def draw(sheet: Sheet) -> None:
        for axes, metric in zip(np.atleast_1d(sheet.subplots(1, len(metrics))), metrics):
            epochs, name = [e["epoch"] for e in stage.finished], metric.removeprefix("val_")
            times = 100 if is_percentage(metric) else 1
            if stage.series("train", name):
                axes.plot(epochs, times * np.array(stage.series("train", name)), color=SERIES[1], label="training")
            axes.plot(epochs, times * np.array(stage.series("val", metric)), color=SERIES[0], label="validation")
            axes.set_xlabel("Epoch")
            axes.set_ylabel(metric_name(metric) + (" (%)" if times == 100 else ""))
            if stage.series("train", name):
                axes.legend()
    return Figure(f"{stage.name}_curves", f"Training curves of the {stage.name} stage. The version from epoch {stage.best['epoch']} was kept.",
                  (min(PAGE, 2.4 * len(metrics)) if len(metrics) > 1 else COLUMN, 2.2), draw)


def _evolution(stage: str, frames: list[dict]) -> Figure:
    """The same picture at the start, early, and at the end. Early is where the interesting change happens."""
    last = frames[-1]["at"]
    early = min(frames[1:-1], key=lambda f: abs(f["at"] - 0.1 * last))
    moments = [frames[0], early, frames[-1]]
    picture = frames[0]["pictures"][0]
    stacked = picture["kind"] in ("boards", "gallery")
    wide, high = _size(picture)

    def draw(sheet: Sheet) -> None:
        parts = sheet.subfigures(3, 1) if stacked else sheet.subfigures(1, 3)
        for part, frame in zip(parts, moments):
            part.suptitle("Before training" if frame["at"] == 0 else f"Epoch {frame['at']:.3g}", fontsize=8)
            draw_picture(part, frame["pictures"][0])
    return Figure(f"{stage}_{_slug(picture['title'])}_over_time", f"{picture['title']} before training, early in training and at the end. {picture['about']}",
                  (wide, 3 * (high + 0.25)) if stacked else (PAGE, PAGE / 3 * high / wide + 0.3), draw)


# ---- pictures.py, on paper
def _size(p: dict) -> tuple[float, float]:
    match p["kind"]:
        case "bars":
            return COLUMN, 0.5 + 0.2 * len(p["names"])
        case "gallery":
            return PAGE, 1.15 * -(-len(p["images"]) // GALLERY)
        case "boards":
            return min(PAGE, 1.6 * len(p["boards"])), min(PAGE / len(p["boards"]), 1.6) + 0.25
        case "matrix":
            return (COLUMN, min(PAGE, 0.8 + 0.38 * len(p["rows"]))) if p["columns"] else (PAGE, 0.5 + 0.22 * len(p["rows"]))
    return COLUMN, 2.8


def draw_picture(sheet: Sheet, p: dict) -> None:
    DRAW[p["kind"]](sheet, p)


def _draw_map(sheet: Sheet, p: dict) -> None:
    axes, names = sheet.subplots(), p["names"]
    x, y, groups = np.array(p["x"]), np.array(p["y"]), np.array(p["groups"])
    for i, name in enumerate(names):
        mine = groups == i
        axes.scatter(x[mine], y[mine], s=5, lw=0, color=colour_of(i, len(names), SERIES, GREY), label=name if i < 8 else None)
    axes.set_xticks([])
    axes.set_yticks([])
    axes.legend(fontsize=5, handletextpad=0.1, loc="best")


def _draw_bars(sheet: Sheet, p: dict) -> None:
    axes = sheet.subplots()
    axes.barh(p["names"][::-1], p["values"][::-1], color=SERIES[0], height=0.65)
    axes.tick_params(axis="y", which="both", left=False, right=False)
    axes.set_xlim(0)


def _draw_matrix(sheet: Sheet, p: dict) -> None:
    axes, values = sheet.subplots(), np.array(p["values"])
    axes.imshow(values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    axes.set_yticks(range(len(p["rows"])), p["rows"])
    axes.tick_params(which="both", length=0)
    if not p["columns"]:
        axes.set_xticks([])
        return
    axes.set_xticks(range(len(p["columns"])), p["columns"], rotation=0 if max(map(len, p["columns"])) * len(p["columns"]) < 40 else 45)
    axes.set_xlabel("Predicted")
    axes.set_ylabel("Actual")
    if len(p["columns"]) <= 12:
        for (i, j), v in np.ndenumerate(values):
            axes.text(j, i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=6, color="white" if v > 0.6 else "black")


def _draw_curve(sheet: Sheet, p: dict) -> None:
    axes = sheet.subplots()
    axes.scatter(p["x"], p["real"], s=3, lw=0, color=GREY, label="examples")
    axes.plot(p["x"], p["predicted"], color=SERIES[0], label="model")
    axes.legend()


def _draw_diagonal(sheet: Sheet, p: dict) -> None:
    axes = sheet.subplots()
    ends = [min(p["actual"]), max(p["actual"])]
    axes.plot(ends, ends, "--", color=GREY, lw=0.8)
    axes.scatter(p["actual"], p["predicted"], s=4, lw=0, alpha=0.6, color=SERIES[0])
    axes.set_xlabel("Actual")
    axes.set_ylabel("Predicted")


def _draw_boards(sheet: Sheet, p: dict) -> None:
    for axes, board in zip(np.atleast_1d(sheet.subplots(1, len(p["boards"]))), p["boards"]):
        n = board["n"]
        axes.set(xlim=(0, n), ylim=(n, 0), xticks=[], yticks=[], aspect="equal")
        axes.set_title(board["label"], fontsize=7)
        axes.tick_params(which="both", length=0)
        (_draw_sudoku if board["kind"] == "sudoku" else _draw_tiles)(axes, board, n)


def _draw_sudoku(axes, board: dict, n: int) -> None:
    for i, value in enumerate(board["vals"]):
        if i in board["bad"]:
            axes.add_patch(Rectangle((i % n, i // n), 1, 1, color=RED, alpha=0.3, lw=0))
        if value:
            axes.text(i % n + 0.5, i // n + 0.54, value, ha="center", va="center", fontsize=42 / n, color="black" if board["given"][i] else SERIES[0],
                      weight="bold" if board["given"][i] else "normal")
    down, across = board["box"]
    for k in range(1, n):
        axes.axvline(k, color="black" if k % across == 0 else LIGHT, lw=0.8 if k % across == 0 else 0.4)
        axes.axhline(k, color="black" if k % down == 0 else LIGHT, lw=0.8 if k % down == 0 else 0.4)


def _draw_tiles(axes, board: dict, n: int) -> None:
    for i, tile in enumerate(board["grid"]):
        if tile == 1:
            axes.add_patch(Rectangle((i % n, i // n), 1, 1, color="#9a9a9a", lw=0))
        elif tile == 3 and board["kind"] == "sokoban":
            axes.add_patch(Circle((i % n + 0.5, i // n + 0.5), 0.3, fill=False, color=SERIES[5]))
    if board["kind"] == "maze":
        for i in board["path"]:
            axes.add_patch(Rectangle((i % n + 0.15, i // n + 0.15), 0.7, 0.7, color=RED if i in board["bad"] else SERIES[0], lw=0))
        for i, tile in enumerate(board["grid"]):
            if tile in (2, 3):
                axes.text(i % n + 0.5, i // n + 0.54, "S" if tile == 2 else "G", ha="center", va="center", fontsize=42 / n, weight="bold",
                          color="white" if i in board["path"] else "black")
        return
    for i in board["boxes"]:
        axes.add_patch(Rectangle((i % n + 0.17, i // n + 0.17), 0.66, 0.66, color=SERIES[5] if board["grid"][i] == 3 else SERIES[1], lw=0))
    axes.add_patch(Circle((board["player"] % n + 0.5, board["player"] // n + 0.5), 0.26, color=SERIES[0], lw=0))


def _draw_gallery(sheet: Sheet, p: dict) -> None:
    grid = np.atleast_2d(sheet.subplots(-(-len(p["images"]) // GALLERY), GALLERY))
    for axes in grid.flat:
        axes.axis("off")
    for axes, image in zip(grid.flat, p["images"]):
        axes.imshow(np.asarray(Image.open(io.BytesIO(base64.b64decode(image["png"])))), cmap="gray", vmin=0, vmax=255)
        axes.set_title(image["answer"] if image["right"] else f"{image['answer']}\n(is {image['real']})", fontsize=6, color="black" if image["right"] else RED)


DRAW = {"gallery": _draw_gallery, "map": _draw_map, "bars": _draw_bars, "matrix": _draw_matrix, "curve": _draw_curve, "diagonal": _draw_diagonal, "boards": _draw_boards}


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def _wrapped(name: str) -> str:
    """Long names in short lines, so they fit under their bar."""
    lines = [""]
    for word in name.split():
        if lines[-1] and len(lines[-1]) + len(word) > 13:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return "\n".join(lines)
