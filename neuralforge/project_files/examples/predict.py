"""Use a trained model on new data: python predict.py results/<name>-seed-0 <{{NEW_DATA}}>

Writes the answers to predictions.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from data import read_new
from evaluate import load_trained
from training import choose_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Use a trained model on new data.")
    parser.add_argument("folder", type=Path, help="a folder with a weights.pt in it")
    parser.add_argument("new", type=Path, help="{{NEW_DATA}}")
    parser.add_argument("--out", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    device = choose_device("auto")
    model, config, preprocessing = load_trained(args.folder, device)
    names, x = read_new(args.new, preprocessing, config)
    with torch.no_grad():
        answers = torch.cat([model(*(t.to(device) for t in part)).cpu() for part in zip(*(t.split(256) for t in x))])

    with args.out.open("w", newline="", encoding="utf-8") as file:
        table = csv.writer(file)
        if classes := preprocessing["classes"]:
            sure, answer = answers.softmax(1).max(1)
            table.writerow(["example", "prediction", "probability"])
            table.writerows(zip(names, (classes[i] for i in answer.tolist()), (f"{p:.4f}" for p in sure.tolist())))
        else:
            values = answers[:, 0] * preprocessing["target_scale"] + preprocessing["target_mean"]
            table.writerow(["example", "prediction"])
            table.writerows(zip(names, values.tolist()))
    print(f"Wrote {len(names)} predictions to {args.out}")


if __name__ == "__main__":
    main()
