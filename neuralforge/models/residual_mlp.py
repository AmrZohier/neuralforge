"""Residual multilayer perceptron."""
from torch import nn

NAME = "Residual MLP"
READS = ("table",)


class Block(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, width))

    def forward(self, x):
        return x + self.body(x)


class ResidualMLP(nn.Module):
    """An MLP whose blocks each add a correction to what they receive, instead of replacing it.

    The shortcut around every block lets the network be deep and still easy to train.

    width: How many numbers describe each example inside the network.
    blocks: How many corrections are added, one after another.
    dropout: Switches off this share of units at random while training. Defends against overfitting.
    """

    def __init__(self, inputs: tuple[int], outputs: int, width: int = 128, blocks: int = 4, dropout: float = 0.1):
        super().__init__()
        self.enter = nn.Linear(inputs[0], width)
        self.blocks = nn.Sequential(*(Block(width, dropout) for _ in range(blocks)))
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs))

    def forward(self, x):
        return self.leave(self.blocks(self.enter(x)))
