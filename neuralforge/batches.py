"""Hands out training examples a batch at a time."""
from __future__ import annotations

from collections.abc import Iterator

import torch


class Batches:
    """Batches of tensors that already sit on the device. One pass is one epoch, in a new order each time."""

    def __init__(self, tensors: tuple[torch.Tensor, ...], batch_size: int, shuffle: bool = True):
        self.tensors, self.batch_size, self.shuffle = tensors, batch_size, shuffle
        self.rows = len(tensors[0])

    def __len__(self) -> int:
        return -(-self.rows // self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, ...]]:
        device = self.tensors[0].device
        order = torch.randperm(self.rows, device=device) if self.shuffle else torch.arange(self.rows, device=device)
        for rows in order.split(self.batch_size):
            yield tuple(t[rows] for t in self.tensors)
