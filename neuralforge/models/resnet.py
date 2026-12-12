"""Residual convolutional network, after He et al. (2016), "Deep Residual Learning for Image Recognition"."""
from torch import nn
from torch.nn import functional as F

NAME = "ResNet"
READS = ("images",)


class Block(nn.Module):
    """Two convolutions, plus a shortcut that skips them."""

    def __init__(self, channels: int, wide: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, wide, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(wide)
        self.conv2 = nn.Conv2d(wide, wide, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(wide)
        self.shortcut = nn.Identity()
        if stride > 1 or channels != wide:
            self.shortcut = nn.Sequential(nn.Conv2d(channels, wide, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(wide))

    def forward(self, x):
        change = self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x)))))
        return F.relu(self.shortcut(x) + change)


class ResNet(nn.Module):
    """A deep CNN whose blocks each add a correction to the image they receive.

    The shortcuts are what make a network of this depth trainable. Slower than the CNN, and usually more
    accurate.

    filters: How many patterns the first stage looks for. Every later stage has twice as many.
    blocks: How many blocks each of the three stages has.
    """

    def __init__(self, inputs: tuple[int, int, int], outputs: int, filters: int = 32, blocks: int = 2):
        super().__init__()
        self.enter = nn.Sequential(nn.Conv2d(inputs[0], filters, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(filters), nn.ReLU())
        channels, stages = filters, []
        for stage in range(3):
            wide = filters * 2**stage
            for i in range(blocks):
                stages.append(Block(channels, wide, stride=2 if stage > 0 and i == 0 else 1))
                channels = wide
        self.blocks = nn.Sequential(*stages)
        self.answer = nn.Linear(channels, outputs)

    def forward(self, x):
        return self.answer(self.blocks(self.enter(x)).mean(dim=(2, 3)))
