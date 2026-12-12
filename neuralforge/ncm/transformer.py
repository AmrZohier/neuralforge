"""The transformer both models are built from, and an estimate of what running it costs."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    """Pre-norm transformer block. The attention mask comes with each call."""

    def __init__(self, width: int, heads: int, inner: int):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(mixed.transpose(1, 2).reshape(b, s, d))
        return x + self.ff(self.ln2(x))


class Stack(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, inner: int):
        super().__init__()
        self.width = width
        self.blocks = nn.ModuleList(Block(width, heads, inner) for _ in range(layers))
        self.ln = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, mask)
        return self.ln(x)

    def flops(self, length: int) -> float:
        """Multiplications and additions for one sequence of this length, counting matrix products only."""
        weights = sum(p.numel() for name, p in self.named_parameters() if "ln" not in name and p.dim() == 2)
        return 2.0 * weights * length + 4.0 * len(self.blocks) * length * length * self.width


def count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
