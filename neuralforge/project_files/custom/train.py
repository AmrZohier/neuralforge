"""Train the model: python train.py configs/<name>.json --seed 0

recipe.py says what is special about this project: the data, the model and the loss. The neuralforge folder next to it holds
the training loop that runs it. Everything that is measured goes to runs/<name>-seed-<seed>.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from neuralforge.trainer import Run, train
from recipe import {{RECIPE}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the model.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, help="the random choices; the config's own seed by default")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    settings = {name: value for group in config.values() for name, value in group.items()}
    settings |= {"seed": args.seed} if args.seed is not None else {}
    folder = Path("runs") / f"{args.config.stem}-seed-{settings['seed']}"
    datasets = {value: value for value in settings.values() if isinstance(value, str) and value.startswith("datasets/")}
    scores = train({{RECIPE}}(), Run(folder, {{RECIPE}}.Settings.from_dict(settings), datasets))
    for name, value in scores.items():
        print(f"{name:<26}{value:.4f}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # on Windows, PyTorch crashes while closing if it trained an LSTM with dropout on the GPU
