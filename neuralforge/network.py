"""What sits between the raw data and a model, so that every model gets the same simple kind of input."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TableInputs(nn.Module):
    """Numbers stay as they are. Each category is looked up in a small table of learned numbers."""

    def __init__(self, numbers: int, category_sizes: list[int]):
        super().__init__()
        widths = [min(50, (n + 1) // 2 + 1) for n in category_sizes]
        self.embeddings = nn.ModuleList(nn.Embedding(n, w) for n, w in zip(category_sizes, widths))
        self.shape = (numbers + sum(widths),)

    def forward(self, numbers: torch.Tensor, categories: torch.Tensor) -> torch.Tensor:
        return torch.cat([numbers, *(e(categories[:, i]) for i, e in enumerate(self.embeddings))], dim=1)


class ImageInputs(nn.Module):
    """Pixels from 0 to 255 become numbers around zero. While training, images can be mirrored and shifted at random, so
    the model sees something new every time."""

    def __init__(self, shape: tuple[int, int, int], mean: list[float], scale: list[float], mirror: bool, shift: int):
        super().__init__()
        self.shape, self.mirror, self.shift = shape, mirror, shift
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("scale", torch.tensor(scale).view(1, -1, 1, 1))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        x = (pixels.float() / 255 - self.mean) / self.scale
        if self.training and self.mirror:
            flip = torch.rand(len(x), device=x.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
        if self.training and self.shift:
            down, right = torch.randint(-self.shift, self.shift + 1, (2,)).tolist()
            s, (_, height, width) = self.shift, self.shape
            x = F.pad(x, (s, s, s, s), mode="replicate")[:, :, s + down:s + down + height, s + right:s + right + width]
        return x


class SeriesInputs(nn.Module):
    """The steps are already numbers around zero, so there is nothing left to do."""

    def __init__(self, shape: tuple[int, int]):
        super().__init__()
        self.shape = shape

    def forward(self, steps: torch.Tensor) -> torch.Tensor:
        return steps


class Network(nn.Module):
    """The inputs and the model together, trained as one."""

    def __init__(self, inputs: nn.Module, model: nn.Module):
        super().__init__()
        self.inputs, self.model = inputs, model

    def forward(self, *x: torch.Tensor) -> torch.Tensor:
        return self.model(self.inputs(*x))


def with_new_names(state: dict) -> dict:
    """Weights saved before there was a choice of models have shorter names. Renames them in place."""
    for key in [k for k in state if k.startswith(("embeddings.", "body."))]:
        state[("inputs." if key.startswith("embeddings.") else "model.") + key] = state.pop(key)
    return state
