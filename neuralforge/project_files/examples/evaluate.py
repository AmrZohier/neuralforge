"""Score a trained model on the test set: python evaluate.py results/<name>-seed-0"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from batches import Batches
from data import load, make_inputs
from models import build
from training import choose_device, make_repeatable

SCORE_BATCH = {{SCORE_BATCH}}  # examples to score at once


def predict(model: nn.Module, examples: tuple[torch.Tensor, ...], settings: dict) -> torch.Tensor:
    """The model's answers: one row per example, with one number per class or one number in all."""
    size = max(SCORE_BATCH, settings["batch_size"])
    return torch.cat([model(*x) for *x, _ in Batches(examples, size, shuffle=False)])


def score(answers: torch.Tensor, y: torch.Tensor, preprocessing: dict, name: str) -> dict[str, float]:
    """`name` is the set that was scored, and goes in front of every measure."""
    scores = _class_scores(answers, y, preprocessing["classes"]) if preprocessing["classes"] else _number_scores(answers[:, 0], y, preprocessing["target_scale"])
    return {f"{name}_{measure}": float(value) for measure, value in scores.items()}


def _class_scores(answers: torch.Tensor, y: torch.Tensor, classes: list[str]) -> dict:
    n = len(classes)
    confusion = torch.bincount(y * n + answers.argmax(1), minlength=n * n).view(n, n).float()  # [real class, answered class]
    right, real, claimed = confusion.diag(), confusion.sum(1), confusion.sum(0)
    here = real > 0
    recall = right[here] / real[here]
    return {"loss": F.cross_entropy(answers, y), "accuracy": right.sum() / real.sum(), "balanced_accuracy": recall.mean(),
            "f1": (2 * right[here] / (real + claimed)[here]).mean()}


def _number_scores(answers: torch.Tensor, y: torch.Tensor, target_scale: float) -> dict:
    error = F.mse_loss(answers, y)
    return {"loss": error, "rmse": error.sqrt() * target_scale, "r2": 1 - error / y.var(correction=0)}


def load_trained(folder: Path, device: torch.device) -> tuple[nn.Module, dict, dict]:
    """The model from a results or runs folder, its config, and how its data was prepared."""
    saved = torch.load(folder / "weights.pt", map_location=device)
    config, preprocessing = saved["config"], saved["preprocessing"]
    classes = preprocessing["classes"]
    model = build(config["model"], make_inputs(preprocessing, config), len(classes) if classes else 1).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), config, preprocessing


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a trained model on the test set.")
    parser.add_argument("folder", type=Path, help="a folder with a weights.pt in it")
    args = parser.parse_args()
    make_repeatable()
    device = choose_device("auto")
    model, config, preprocessing = load_trained(args.folder, device)
    test_set = tuple(t.to(device) for t in load(config).test)
    with torch.no_grad():
        scores = score(predict(model, test_set, config["training"]), test_set[-1], preprocessing, "test")
    for name, value in scores.items():
        print(f"{name:<26}{value:.4f}")


if __name__ == "__main__":
    main()
