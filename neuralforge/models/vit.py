"""Vision transformer, after Dosovitskiy et al. (2021), "An Image Is Worth 16x16 Words"."""
import torch
from torch import nn

NAME = "Vision transformer"
READS = ("images",)


class VisionTransformer(nn.Module):
    """Cuts the image into patches and lets every patch look at every other one.

    It knows nothing about images beforehand, so it needs many more examples than a CNN to do well.

    patch: How many pixels wide each patch is. Smaller patches see more detail and cost more.
    width: How many numbers describe each patch. Must be divisible by the number of heads.
    layers: How many rounds of looking at the other patches.
    heads: How many different things each patch can look for at once.
    dropout: Switches off this share of units at random while training. Defends against overfitting.
    """

    def __init__(self, inputs: tuple[int, int, int], outputs: int, patch: int = 8, width: int = 96, layers: int = 4, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        channels, height, wide = inputs
        self.cut = nn.Conv2d(channels, width, kernel_size=patch, stride=patch)
        self.position = nn.Parameter(0.02 * torch.randn(1, (height // patch) * (wide // patch), width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.answer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs))

    def forward(self, x):
        patches = self.cut(x).flatten(2).transpose(1, 2)  # (batch, patches, width)
        return self.answer(self.encoder(patches + self.position).mean(dim=1))
