"""A complete recipe in one file. Copy it to my_recipes/<your name>.py, change it, and restart the app.

Files that start with an underscore are ignored, so this one doesn't show up itself.
This example learns a noisy wave from points on it.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from neuralforge import Recipe, Settings, Stage, setting
from neuralforge.data import Batches


@dataclass
class WaveSettings(Settings):  # epochs, batch size, learning rate, seed and so on are already included
    hidden_size: int = setting(64, "How many units the middle layer has.", low=1, high=4096)
    noise: float = setting(0.1, "How much random error the examples have.", group="Data", low=0.0, high=10.0)


class Wave(Recipe):
    name = "wave"
    title = "Wave"
    about = "Learn a noisy sine wave from example points."
    Settings = WaveSettings

    def stages(self, run):
        s = run.settings
        x = torch.rand(3000, 1, device=run.device) * 6 - 3
        y = torch.sin(x) + torch.randn_like(x) * s.noise
        train, val, self.test = [(x[a:b], y[a:b]) for a, b in ((0, 2000), (2000, 2500), (2500, 3000))]
        self.model = nn.Sequential(nn.Linear(1, s.hidden_size), nn.GELU(), nn.Linear(s.hidden_size, 1))

        # Want several stages? Yield more than one. Each is fully trained before the next line runs.
        yield Stage(
            "model", self.model, Batches(train, s.batch_size),
            loss=lambda batch: {"loss": self.error(batch)},
            evaluate=lambda: {"val_loss": self.error(val)},
            reference={"val_loss": val[1].var().item()},  # always guessing the average; lets the hints spot a model that isn't learning
        )

    def error(self, batch):
        x, y = batch
        return F.mse_loss(self.model(x), y)

    def finish(self, run):
        return {"test_loss": self.error(self.test)}
