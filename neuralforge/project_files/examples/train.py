"""Train one model: python train.py configs/<name>.json --seed 0

Saves the weights and the scores in runs/<name>-seed-<seed>.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from batches import Batches
from data import load, make_inputs
from evaluate import predict, score
from models import build
from training import choose_device, fit, make_repeatable, seed_everything


def train(config: dict, folder: Path) -> dict[str, float]:
    settings = config["training"]
    device = choose_device(settings["device"])
    make_repeatable()
    data = load(config)
    train_set, val_set, test_set = (tuple(t.to(device) for t in part) for part in (data.train, data.val, data.test))
    classes = data.preprocessing["classes"]

    seed_everything(settings["seed"] * 1000)
    model = build(config["model"], make_inputs(data.preprocessing, config), len(classes) if classes else 1).to(device)
    weights = None
    if settings.get("class_weights") and classes:  # a mistake on a rare class costs more
        counts = torch.bincount(train_set[-1], minlength=len(classes)).float()
        weights = counts.sum() / (len(counts) * counts)

    def loss(batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        *x, y = batch
        answers = model(*x)
        return F.cross_entropy(answers, y, weight=weights) if classes else F.mse_loss(answers[:, 0], y)

    def evaluate() -> dict[str, float]:
        return score(predict(model, val_set, settings), val_set[-1], data.preprocessing, "val")

    history = fit(model, Batches(train_set, settings["batch_size"]), loss, evaluate, settings)
    with torch.no_grad():
        scores = score(predict(model, test_set, settings), test_set[-1], data.preprocessing, "test")

    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "preprocessing": data.preprocessing, "model": model.state_dict()}, folder / "weights.pt")
    (folder / "scores.json").write_text(json.dumps({"test": scores, "epochs": history}, indent=2), encoding="utf-8")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one model.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, help="the random choices; the config's own seed by default")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["training"] |= {k: v for k, v in (("seed", args.seed), ("device", args.device)) if v is not None}
    folder = Path("runs") / f"{args.config.stem}-seed-{config['training']['seed']}"
    scores = train(config, folder)
    print(f"\nTest set, saved in {folder}:")
    for name, value in scores.items():
        print(f"  {name:<26}{value:.4f}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # on Windows, PyTorch crashes while closing if it trained an LSTM with dropout on the GPU
