"""Temporal convolutional network, after Bai et al. (2018)."""
from torch import nn
from torch.nn import functional as F

NAME = "TCN"
READS = ("series",)


class Block(nn.Module):
    """A convolution over time that only looks back, plus a shortcut that skips it."""

    def __init__(self, width: int, kernel: int, gap: int, dropout: float):
        super().__init__()
        self.back = (kernel - 1) * gap
        self.conv = nn.Conv1d(width, width, kernel, dilation=gap)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # (batch, width, steps)
        seen = self.conv(F.pad(x, (self.back, 0)))
        return x + self.dropout(F.gelu(self.norm(seen.transpose(1, 2)).transpose(1, 2)))


class TCN(nn.Module):
    """A CNN for sequences. Each layer looks twice as far back as the one before, so a few layers cover a
    long past.

    It reads all steps at once, which makes it faster than an LSTM on a GPU.

    width: How many patterns every layer looks for.
    layers: How many layers there are. Each one doubles how far back it can see.
    kernel_size: How many steps one filter covers.
    dropout: Switches off this share of units at random while training. Defends against overfitting.
    """

    def __init__(self, inputs: tuple[int, int], outputs: int, width: int = 64, layers: int = 4, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        steps, features = inputs
        self.enter = nn.Conv1d(features, width, kernel_size=1)
        self.blocks = nn.Sequential(*(Block(width, kernel_size, 2**i, dropout) for i in range(layers)))
        self.answer = nn.Linear(width, outputs)

    def forward(self, x):
        seen = self.blocks(self.enter(x.transpose(1, 2)))  # Conv1d wants (batch, features, steps)
        return self.answer(seen[:, :, -1])
