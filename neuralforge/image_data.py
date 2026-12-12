"""Turns a folder of images into tensors. Every subfolder is a class: cats/1.jpg, dogs/1.jpg and so on."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

KINDS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")


@dataclass
class ImageSet:
    train: tuple[torch.Tensor, torch.Tensor]  # pixels as whole numbers from 0 to 255 (images, channels, height, width), and the class of each
    val: tuple[torch.Tensor, torch.Tensor]
    test: tuple[torch.Tensor, torch.Tensor]
    classes: list[str]
    mean: list[float]  # of each channel, over the training images only
    scale: list[float]
    notes: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.train[0].shape[1:])


def find_images(folder: Path) -> tuple[list[str], list[Path], list[int]]:
    """The classes, and every image with the number of its class."""
    folder = Path(folder)
    classes = [d.name for d in sorted(folder.iterdir()) if d.is_dir() and any(f.suffix.lower() in KINDS for f in d.rglob("*"))]
    files = [(f, i) for i, name in enumerate(classes) for f in sorted((folder / name).rglob("*")) if f.suffix.lower() in KINDS]
    if len(classes) < 2:
        raise ValueError(f"{folder.name} needs at least two subfolders with images in them, one for each class")
    return classes, [f for f, _ in files], [i for _, i in files]


def prepare_images(folder: Path, *, size: int = 64, colour: str = "auto", val_fraction: float = 0.15, test_fraction: float = 0.15,
                   split_seed: int = 0) -> ImageSet:
    """Load every image at the same size, and split them. A folder that is already split into train and test keeps that test set."""
    folder, notes = Path(folder), []
    ready = {part: next((folder / n for n in names if (folder / n).is_dir()), None) for part, names in
             (("train", ("train", "training")), ("test", ("test", "testing")))}
    already_split = all(ready.values())
    classes, files, labels = find_images(ready["train"] if already_split else folder)
    mode = {"auto": _usual_mode(files), "colour": "RGB", "grey": "L"}[colour]
    pixels, labels, unreadable = _load(files, labels, size, mode)
    pixels, labels, copies = _without_copies(pixels, labels)
    if unreadable:
        notes.append(f"{unreadable} files couldn't be read as images and were left out.")
    if copies:
        notes.append(f"{copies} images were exact copies of another one and were left out. In two sets at once they would make the score look better than it is.")

    if already_split:
        test_classes, test_files, test_labels = find_images(ready["test"])
        if unknown := sorted(set(test_classes) - set(classes)):
            raise ValueError(f"The test folder has classes that never appear in training: {', '.join(unknown[:6])}")
        test_pixels, test_labels, _ = _load(test_files, [classes.index(test_classes[i]) for i in test_labels], size, mode)
        notes.append("The folder was already split, so its own test images are the test set.")
    train_rows, val_rows, test_rows = _split(labels, val_fraction, 0.0 if already_split else test_fraction, split_seed)
    if not already_split:
        test_pixels, test_labels = pixels[test_rows], labels[test_rows]
    if min(len(train_rows), len(val_rows), len(test_labels)) == 0:
        raise ValueError(f"{folder.name} has too few images to split into training, validation and test sets")

    def part(x: np.ndarray, y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(x.transpose(0, 3, 1, 2).copy()), torch.from_numpy(np.asarray(y, np.int64))

    seen = pixels[train_rows].reshape(-1, pixels.shape[-1])[:: max(1, len(train_rows) // 2000)] / 255
    return ImageSet(part(pixels[train_rows], labels[train_rows]), part(pixels[val_rows], labels[val_rows]), part(test_pixels, test_labels), classes,
                    seen.mean(0).tolist(), [max(s, 1e-3) for s in seen.std(0).tolist()], notes)


def read_image(path: Path, size: int, mode: str) -> np.ndarray:
    """One image as (height, width, channels). Cropped to a square around its middle, not squashed."""
    with Image.open(path) as image:
        picture = ImageOps.fit(ImageOps.exif_transpose(image).convert(mode), (size, size))
    return np.asarray(picture, np.uint8).reshape(size, size, -1)


def _usual_mode(files: list[Path]) -> str:
    """Grey when the first images are, colour otherwise."""
    for path in files[:20]:
        try:
            with Image.open(path) as image:
                if image.mode not in ("1", "L", "I", "I;16", "F"):
                    return "RGB"
        except OSError:
            continue
    return "L"


def _load(files: list[Path], labels: list[int], size: int, mode: str) -> tuple[np.ndarray, np.ndarray, int]:
    def read(path: Path) -> np.ndarray | None:
        try:
            return read_image(path, size, mode)
        except (OSError, ValueError):
            return None

    with ThreadPoolExecutor() as threads:
        found = list(threads.map(read, files))
    good = [i for i, x in enumerate(found) if x is not None]
    if not good:
        raise ValueError("None of the files could be read as an image")
    return np.stack([found[i] for i in good]), np.array([labels[i] for i in good], np.int64), len(files) - len(good)


def _without_copies(pixels: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    first = {x.tobytes(): i for i, x in reversed(list(enumerate(pixels)))}
    keep = sorted(first.values())
    return pixels[keep], labels[keep], len(pixels) - len(keep)


def _split(labels: np.ndarray, val: float, test: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random, with every class divided in the same proportions."""
    rng, parts = np.random.default_rng(seed), ([], [], [])
    for c in np.unique(labels):
        group = rng.permutation(np.flatnonzero(labels == c))
        n_val, n_test = round(len(group) * val), round(len(group) * test)
        for part, rows in zip(parts, (group[n_val + n_test:], group[:n_val], group[n_val:n_val + n_test])):
            part.append(rows)
    return tuple(np.sort(np.concatenate(p)) for p in parts)
