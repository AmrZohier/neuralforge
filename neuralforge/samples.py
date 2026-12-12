"""Small made-up datasets, for trying a kind of model before having data for it. They are drawn on this computer, not downloaded."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

SHAPES = {"circle": 0, "triangle": 3, "square": 4, "star": 5}


def make_shapes(folder: Path, each: int = 400, seed: int = 0) -> Path:
    """One bright shape on a dark background in each image, with random colours, sizes, places, angles and noise."""
    rng = np.random.default_rng(seed)
    for name, corners in SHAPES.items():
        (folder / name).mkdir(parents=True, exist_ok=True)
        for i in range(each):
            back, front = rng.integers(0, 90, 3), rng.integers(130, 256, 3)
            image = Image.new("RGB", (64, 64), tuple(int(v) for v in back))
            middle, size, turn = rng.uniform(22, 42, 2), rng.uniform(9, 20), rng.uniform(0, 2 * np.pi)
            draw = ImageDraw.Draw(image)
            if corners:
                points = 2 * corners if name == "star" else corners
                angles = turn + np.arange(points) * 2 * np.pi / points
                reach = np.where(np.arange(points) % 2, 0.45 * size, size) if name == "star" else np.full(points, size)
                draw.polygon([(middle[0] + r * np.cos(a), middle[1] + r * np.sin(a)) for a, r in zip(angles, reach)], fill=tuple(int(v) for v in front))
            else:
                draw.ellipse([*(middle - size), *(middle + size)], fill=tuple(int(v) for v in front))
            noisy = np.asarray(image, np.float64) + rng.normal(0, 22, (64, 64, 3))
            Image.fromarray(noisy.clip(0, 255).astype(np.uint8)).save(folder / name / f"{i:04}.png")
    return folder


def make_demand(path: Path, days: int = 250, seed: int = 0) -> Path:
    """Hourly electricity use of a made-up town: busy days, quiet nights and weekends, and heating when it is cold."""
    rng, hours = np.random.default_rng(seed), np.arange(24 * days)
    hour, day = hours % 24, hours // 24
    weather = np.convolve(rng.normal(0, 1.6, len(hours) + 47), np.ones(48) / 7, "valid")[:len(hours)]
    temperature = 11 - 9 * np.cos(2 * np.pi * day / 365) + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + weather
    weekend = day % 7 >= 5
    demand = (60 + 22 * np.exp(-((hour - 8) / 2.5) ** 2) * ~weekend + 30 * np.exp(-((hour - 19) / 3) ** 2) + 8 * np.exp(-((hour - 13) / 4) ** 2) * weekend
              + 1.8 * np.clip(15 - temperature, 0, None) + rng.normal(0, 2, len(hours)))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": pd.Timestamp("2025-01-01") + pd.to_timedelta(hours, "h"), "temperature": temperature.round(1), "weekend": np.where(weekend, "yes", "no"),
                  "demand": demand.round(1)}).to_csv(path, index=False)
    return path
