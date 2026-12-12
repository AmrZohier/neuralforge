"""Pictures of what a model is doing, as plain data.

A recipe returns some of these from a stage's `watch`. The app draws them live and replays them, and figures.py draws
the same data for a paper, so a new recipe gets all three by describing its pictures once.

Every picture has a kind, a title, `about` (how to read it) and `says` (what it shows right now, in one sentence).
"""
from __future__ import annotations

import base64
import io

import torch
from PIL import Image

MAX_POINTS = 500
THUMBNAIL = 48


def bars(title: str, names: list[str], values, *, about: str = "", says: str = "") -> dict:
    return {"kind": "bars", "title": title, "about": about, "says": says, "names": list(names), "values": _plain(values)}


def matrix(title: str, values, rows: list[str], columns: list[str] | None = None, *, about: str = "", says: str = "") -> dict:
    """A grid of shares from 0 to 1. Without column names it is drawn as a strip of shades."""
    return {"kind": "matrix", "title": title, "about": about, "says": says, "rows": list(rows), "columns": columns, "values": _plain(values)}


def boards(title: str, items: list[tuple[str, dict]], *, about: str = "", says: str = "") -> dict:
    """Puzzle boards side by side. Each item is a caption and what Env.render() returned."""
    return {"kind": "boards", "title": title, "about": about, "says": says, "boards": [{"label": label, **board} for label, board in items]}


def gallery(title: str, pixels: torch.Tensor, answers: list[str], real: list[str], right: list[bool], *, about: str = "", says: str = "") -> dict:
    """Small copies of images, each with what the model says about it. `pixels` is (images, channels, height, width), from 0 to 255."""
    return {"kind": "gallery", "title": title, "about": about, "says": says,
            "images": [{"png": _thumbnail(x), "answer": a, "real": r, "right": ok} for x, a, r, ok in zip(pixels, answers, real, right)]}


def curve(title: str, x, real, predicted, *, about: str = "", says: str = "") -> dict:
    """Examples as dots, and what the model answers as a line. For problems with one input."""
    order = x.flatten().argsort()[:: max(1, len(x) // MAX_POINTS)]
    return {"kind": "curve", "title": title, "about": about, "says": says, "x": _plain(x.flatten()[order]),
            "real": _plain(real.flatten()[order]), "predicted": _plain(predicted.flatten()[order])}


def actual_vs_predicted(title: str, actual, predicted, *, about: str = "", says: str = "") -> dict:
    """One dot per example. A perfect model puts every dot on the diagonal."""
    return {"kind": "diagonal", "title": title, "about": about, "says": says,
            "actual": _plain(actual[:MAX_POINTS]), "predicted": _plain(predicted[:MAX_POINTS])}


def confusion(title: str, counts: torch.Tensor, classes: list[str]) -> dict:
    """counts[i, j]: how many examples of class i were called class j."""
    shares = counts / counts.sum(1, keepdim=True).clamp(min=1)
    wrong = shares.clone().fill_diagonal_(0)
    worst = int(wrong.argmax())
    real, called = divmod(worst, len(classes))
    says = (f"Its most common mistake is taking {classes[real]} for {classes[called]}, {wrong[real, called]:.0%} of the time."
            if wrong[real, called] > 0.005 else "It hardly confuses any classes.")
    return matrix(title, shares, classes, classes, says=says,
                  about="Each row is a real class, and shows what the model called it. The diagonal is right; everything else is a mistake.")


class Map:
    """How the model sees a fixed set of examples: its internal features, flattened to two dimensions.

    Flattened with principal components and turned to line up with the previous picture. Distill's Grand Tour
    (https://distill.pub/2020/grand-tour) explains why: linear maps stay comparable from one moment to the next,
    where t-SNE and UMAP rearrange everything even when the model barely changed.
    """

    def __init__(self, title: str, groups: torch.Tensor, names: list[str]):
        self._title, self._groups, self._names = title, groups[:MAX_POINTS].cpu(), names
        self._before: torch.Tensor | None = None

    def __call__(self, features: torch.Tensor) -> dict:
        x = features[:MAX_POINTS].detach().float().cpu()
        near = torch.cdist(x, x).fill_diagonal_(float("inf")).argmin(1)
        together = float((self._groups[near] == self._groups).float().mean())

        x = x - x.mean(0)
        u, s, _ = torch.linalg.svd(torch.nn.functional.pad(x, (0, max(0, 2 - x.shape[1]))), full_matrices=False)
        flat = u[:, :2] * s[:2]
        flat = flat / flat.norm(dim=1).quantile(0.95).clamp(min=1e-8)
        if self._before is not None:
            a, _, b = torch.linalg.svd(flat.T @ self._before)
            flat = flat @ a @ b
        self._before = flat
        return {"kind": "map", "title": self._title, "names": self._names, "groups": self._groups.tolist(), "x": _plain(flat[:, 0]),
                "y": _plain(flat[:, 1]),
                "about": "Each dot is one example the model never learns from, coloured by its real class. Dots that are close look alike "
                         "to the model. Learning is the colours pulling apart.",
                "says": f"{together:.0%} of examples sit next to one of their own class."}


def _thumbnail(pixels: torch.Tensor) -> str:
    grid = pixels.permute(1, 2, 0).byte().cpu().numpy()
    image = Image.fromarray(grid[:, :, 0] if grid.shape[2] == 1 else grid)
    image.thumbnail((THUMBNAIL, THUMBNAIL))
    kept = io.BytesIO()
    image.save(kept, "PNG")
    return base64.b64encode(kept.getvalue()).decode()


def _plain(values) -> list:
    """Four significant digits is more than a screen can show, and keeps the recording small."""
    def short(v):
        return [short(x) for x in v] if isinstance(v, list) else float(f"{v:.4g}")
    return short(values.tolist() if isinstance(values, torch.Tensor) else list(values))
