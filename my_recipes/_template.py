"""A complete recipe in one file. Copy it to my_recipes/<your name>.py, change it, and restart the app.

Files that start with an underscore are ignored, so this one doesn't show up itself.
This example learns a noisy wave from points on it.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from neuralforge import Model, Recipe, Settings, Stage, setting
from neuralforge.batches import Batches
from neuralforge.pictures import curve


@dataclass
class WaveSettings(Settings):  # epochs, batch size, learning rate, seed and so on are already included
    # main=True keeps a setting in view. The others wait under "More settings".
    hidden_size: int = setting(64, "How many units the middle layer has.", low=1, high=4096, main=True)
    noise: float = setting(0.1, "How much random error the examples have.", group="Data", low=0.0, high=10.0)


class Wave(Recipe):
    name = "wave"
    title = "Wave"
    about = "Learn a noisy sine wave from example points."
    Settings = WaveSettings
    # Starting points, offered when you start a training or plan a paper. The first one is the usual choice.
    models = (Model("Standard", "One middle layer of 64."),
              Model("Tiny", "Four units. Shows what is lost with too small a model.", {"hidden_size": 4}))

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
            # What to show while it trains. pictures.py has maps, bars, grids, boards and more.
            watch=lambda: [curve("The wave it has learned", val[0], val[1], self.model(val[0]),
                                 about="Dots are examples it never learns from. The line is what the model answers.")],
        )

    def error(self, batch):
        x, y = batch
        return F.mse_loss(self.model(x), y)

    def finish(self, run):
        return {"test_loss": self.error(self.test)}
