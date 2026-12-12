"""Transformer encoder, after Vaswani et al. (2017), "Attention Is All You Need"."""
import torch
from torch import nn

NAME = "Transformer"
READS = ("series",)


class Transformer(nn.Module):
    """Every step of the sequence looks at every other step and decides for itself which ones matter.

    It has no built-in sense of order, so each position gets a learned marker. It needs more data than an
    LSTM.

    width: How many numbers describe each step. Must be divisible by the number of heads.
    layers: How many rounds of looking at the other steps.
    heads: How many different things each step can look for at once.
    dropout: Switches off this share of units at random while training. Defends against overfitting.
    """

    def __init__(self, inputs: tuple[int, int], outputs: int, width: int = 64, layers: int = 2, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        steps, features = inputs
        self.enter = nn.Linear(features, width)
        self.position = nn.Parameter(0.02 * torch.randn(1, steps, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.answer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs))

    def forward(self, x):
        seen = self.encoder(self.enter(x) + self.position)
        return self.answer(seen.mean(dim=1))
