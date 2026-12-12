"""The data: a folder of images with one subfolder for each class."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from models.inputs import ImageInputs

from .images import KINDS, prepare_images, read_image


@dataclass
class Data:
    """Each set is what the model reads, then the right answers."""

    train: tuple[torch.Tensor, ...]
    val: tuple[torch.Tensor, ...]
    test: tuple[torch.Tensor, ...]
    preprocessing: dict  # what was learned from the training rows, to prepare new ones the same way


def load(config: dict) -> Data:
    s = config["data"]
    found = prepare_images(Path(s["dataset"]), size=s["image_size"], colour=s["colour"], val_fraction=s["val_fraction"], test_fraction=s["test_fraction"],
                           split_seed=s["split_seed"])
    return Data(found.train, found.val, found.test, {"classes": found.classes, "shape": found.shape, "mean": found.mean, "scale": found.scale})


def make_inputs(preprocessing: dict, config: dict) -> ImageInputs:
    """The part of the network that turns pixels into numbers around zero, and varies the training images."""
    return ImageInputs(tuple(preprocessing["shape"]), preprocessing["mean"], preprocessing["scale"], config["training"]["mirror"], config["training"]["shift"])


def read_new(path: Path, preprocessing: dict, config: dict) -> tuple[list[str], tuple[torch.Tensor, ...]]:
    """The names of the images in a folder, or of one image, and what the model reads."""
    channels, size, _ = preprocessing["shape"]
    files = [path] if path.is_file() else sorted(f for f in path.rglob("*") if f.suffix.lower() in KINDS)
    pixels = np.stack([read_image(f, size, "L" if channels == 1 else "RGB") for f in files])
    return [f.name for f in files], (torch.from_numpy(pixels.transpose(0, 3, 1, 2).copy()),)
