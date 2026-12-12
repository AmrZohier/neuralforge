"""List the layers of a trained model: python describe.py results/<name>-seed-0"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from evaluate import load_trained

WHOLE = (nn.RNNBase, nn.TransformerEncoderLayer, nn.MultiheadAttention)  # shown as one layer


def layers(model: nn.Module, x: torch.Tensor) -> list[tuple[str, str, str, int]]:
    """Name, kind, output shape and number of parameters, in the order they run."""
    rows = []

    def note(name: str, layer: nn.Module):
        def hook(_, __, out):
            out = out[0] if isinstance(out, tuple) else out
            rows.append((name, type(layer).__name__, " × ".join(map(str, out.shape[1:])), sum(p.numel() for p in layer.parameters())))
        return hook

    inside = tuple(f"{name}." for name, layer in model.named_modules() if isinstance(layer, WHOLE))
    hooks = [layer.register_forward_hook(note(name, layer)) for name, layer in model.named_modules()
             if name and (isinstance(layer, WHOLE) or not any(layer.children())) and not name.startswith(inside)]
    with torch.no_grad():
        model(x)
    for hook in hooks:
        hook.remove()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="List the layers of a trained model.")
    parser.add_argument("folder", type=Path, help="a folder with a weights.pt in it")
    args = parser.parse_args()
    network, _, _ = load_trained(args.folder, torch.device("cpu"))
    shape = network.inputs.shape
    print(f"One example: {' × '.join(map(str, shape))}. Parameters: {sum(p.numel() for p in network.parameters()):,}.\n")
    print("| Part | Kind | Gives | Parameters |\n|---|---|---|---:|")
    for name, kind, gives, count in layers(network.model, torch.zeros(2, *shape)):
        print(f"| {name} | {kind} | {gives} | {count:,} |")


if __name__ == "__main__":
    main()
