"""The training loop. It keeps the best version of a model, and gives the same result every time it is run."""
from __future__ import annotations

import copy
import math
import os
import random
from collections.abc import Callable, Iterable

import numpy as np
import torch
from torch import nn

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # has to be set before the GPU is first used


def make_repeatable() -> None:
    """The GPU's fastest routines add numbers up in a different order each time. This picks the repeatable ones."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.utils.deterministic.fill_uninitialized_memory = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def choose_device(wanted: str) -> torch.device:
    return torch.device("cuda" if wanted != "cpu" and torch.cuda.is_available() else "cpu")


def fit(model: nn.Module, batches: Iterable, loss: Callable[[tuple], torch.Tensor], evaluate: Callable[[], dict[str, float]], settings: dict, *,
        monitor: str = "val_loss", highest: bool = False, epochs: int | None = None, learning_rate: float | None = None) -> list[dict]:
    """Train `model`, and leave it with the weights of its best epoch.

    After every epoch `evaluate` gives the validation scores. The best epoch is the one with the lowest `monitor`, or the
    highest. Returns the scores of every epoch.
    """
    epochs = epochs or settings["epochs"]
    optimizer = make_optimizer(model, settings, learning_rate or settings["learning_rate"])
    steps = epochs * len(batches)
    cosine = settings["schedule"] == "cosine"
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: 0.5 * (1 + math.cos(math.pi * min(i / steps, 1))) if cosine else 1.0)
    best, best_weights, epochs_since_best, history = -math.inf, None, 0, []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in batches:
            value = loss(batch)
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"] or math.inf)
            optimizer.step()
            schedule.step()
            total += value.detach()

        model.eval()
        with torch.no_grad():
            scores = {name: float(score) for name, score in evaluate().items()}
        history.append({"epoch": epoch, "train_loss": float(total) / len(batches), **scores})
        print(f"epoch {epoch:>3}/{epochs}  " + "  ".join(f"{name} {score:.4g}" for name, score in history[-1].items() if name != "epoch"))
        score = scores[monitor] if highest else -scores[monitor]
        if not math.isfinite(score):
            raise ValueError(f"{monitor} stopped being a number in epoch {epoch}. A lower learning rate usually helps.")
        epochs_since_best = 0 if score > best else epochs_since_best + 1
        if score >= best:  # a tie goes to the later version, which has trained longer
            best, best_weights = score, copy.deepcopy(model.state_dict())
        if settings["patience"] and epochs_since_best >= settings["patience"]:
            break

    model.load_state_dict(best_weights)
    model.eval()
    return history


def make_optimizer(model: nn.Module, settings: dict, learning_rate: float) -> torch.optim.Optimizer:
    if settings["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=settings["weight_decay"])
    kind = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[settings["optimizer"]]
    return kind(model.parameters(), lr=learning_rate, weight_decay=settings["weight_decay"])
