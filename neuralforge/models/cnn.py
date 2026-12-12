"""Convolutional neural network."""
from torch import nn

NAME = "CNN"
READS = ("images",)


class CNN(nn.Module):
    """Slides small filters over the image to find edges, then shapes, then whole objects.

    Each stage looks at a wider part of the image, at half the resolution and with twice the filters of
    the stage before.

    filters: How many patterns the first stage looks for. Every later stage has twice as many.
    stages: How many times the image is halved. More stages see bigger shapes.
    dropout: Switches off this share of units before the answer while training. Defends against overfitting.
    """

    def __init__(self, inputs: tuple[int, int, int], outputs: int, filters: int = 32, stages: int = 3, dropout: float = 0.2):
        super().__init__()
        channels, blocks = inputs[0], []
        for i in range(stages):
            wide = filters * 2**i
            blocks += [nn.Conv2d(channels, wide, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(wide), nn.ReLU(),
                       nn.Conv2d(wide, wide, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(wide), nn.ReLU(), nn.MaxPool2d(2, ceil_mode=True)]
            channels = wide
        self.find = nn.Sequential(*blocks)
        self.answer = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels, outputs))

    def forward(self, x):
        found = self.find(x)  # (batch, filters, height, width)
        return self.answer(found.mean(dim=(2, 3)))  # how strongly each pattern appears anywhere in the image
