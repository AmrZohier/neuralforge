"""Multilayer perceptron."""
from torch import nn

NAME = "MLP"
READS = ("table", "images", "series")


class MLP(nn.Module):
    """The classic neural network: every number in an example goes through a few fully connected layers.

    It has no idea which inputs belong together. That is right for a table, and the baseline to beat on
    images and time series.

    hidden_size: How many units each layer has. Wider layers can learn more detail, but also memorise more.
    layers: How many layers the data passes through. More layers can combine inputs in more complex ways.
        0 makes a plain linear model.
    dropout: Switches off this share of units at random while training, so the model can't lean on any
        single one. The standard defence against overfitting.
    """

    def __init__(self, inputs: tuple[int, ...], outputs: int, hidden_size: int = 256, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        width, blocks = 1, []
        for size in inputs:
            width *= size
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden_size), nn.LayerNorm(hidden_size), nn.GELU(), nn.Dropout(dropout)]
            width = hidden_size
        self.body = nn.Sequential(*blocks, nn.Linear(width, outputs))

    def forward(self, x):
        return self.body(x.flatten(1))
