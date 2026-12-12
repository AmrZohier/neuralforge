"""Stage 2: reads the problem and answers in concepts, one level per round, coarse to fine.

All concepts of a level come out at once, so an answer takes as many rounds as there are levels, however long it is.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer import resample
from .transformer import Stack


class ConceptGenerator(nn.Module):
    def __init__(self, problem_vocabulary: int, problem_length: int, slots: list[int], codebook: int, *, width: int, layers: int,
                 heads: int, inner: int):
        super().__init__()
        self.problem_length, self.slots, self.levels, self.codebook, self.width = problem_length, list(slots), len(slots), codebook, width
        self.problem = nn.Embedding(problem_vocabulary, width)
        self.problem_position = nn.Parameter(torch.randn(problem_length, width) * 0.02)
        self.concept = nn.ModuleList(nn.Embedding(codebook, width) for _ in slots)
        self.question = nn.ParameterList(nn.Parameter(torch.randn(n, width) * 0.02) for n in slots)
        self.level = nn.Parameter(torch.randn(self.levels, width) * 0.02)
        self.stack = Stack(width, layers, heads, inner)
        self.heads = nn.ModuleList(nn.Linear(width, codebook) for _ in slots)
        # Each level may look at the problem, the levels before it, and itself.
        block = torch.cat([torch.full((size,), i) for i, size in enumerate([problem_length, *slots])])
        self.register_buffer("mask", block[None, :] <= block[:, None], persistent=False)

    def _hidden(self, problems: torch.Tensor, codes: list[torch.Tensor], levels: int) -> list[torch.Tensor]:
        """What the model thinks at each of the first `levels` levels, given the concepts of the levels before."""
        parts, so_far = [self.problem(problems) + self.problem_position], None
        for k in range(levels):
            if k:
                e = self.concept[k - 1](codes[k - 1])
                so_far = e if so_far is None else resample(so_far, self.slots[k - 1]) + e
            x = self.question[k].expand(len(problems), -1, -1) + self.level[k]
            parts.append(x if so_far is None else x + resample(so_far, self.slots[k]))
        x = torch.cat(parts, dim=1)
        h = self.stack(x, self.mask[:x.shape[1], :x.shape[1]])
        return list(h[:, self.problem_length:].split(self.slots[:levels], dim=1))

    def forward(self, problems: torch.Tensor, codes: list[torch.Tensor]) -> list[torch.Tensor]:
        """Scores for every concept at every level, when the levels before are the real ones."""
        return [head(h) for head, h in zip(self.heads, self._hidden(problems, codes, self.levels))]

    def loss(self, problems: torch.Tensor, codes: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        scores = self(problems, codes)
        right = torch.stack([(s.argmax(-1) == c).float().mean() for s, c in zip(scores, codes)]).mean()
        return {"loss": sum(F.cross_entropy(s.flatten(0, 1), c.flatten()) for s, c in zip(scores, codes)) / self.levels,
                "concepts_right": right}

    @torch.no_grad()
    def answer(self, problems: torch.Tensor, temperature: float = 0.0) -> list[torch.Tensor]:
        """Concepts level by level. Temperature 0 always takes the most likely one."""
        codes: list[torch.Tensor] = []
        for k in range(self.levels):
            scores = self.heads[k](self._hidden(problems, codes, k + 1)[k])
            codes.append(pick(scores, temperature))
        return codes

    def log_probabilities(self, problems: torch.Tensor, codes: list[torch.Tensor], temperature: float) -> list[torch.Tensor]:
        """How likely the model finds each of these concepts, per level."""
        return [F.log_softmax(s / temperature, -1).gather(-1, c[..., None])[..., 0] for s, c in zip(self(problems, codes), codes)]

    def flops(self) -> float:
        """For one problem."""
        return self.stack.flops(self.problem_length + sum(self.slots)) + 2.0 * self.width * self.codebook * sum(self.slots)


def pick(scores: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        return scores.argmax(-1)
    p = F.softmax(scores / temperature, -1)
    return torch.multinomial(p.flatten(0, -2), 1).view(scores.shape[:-1])
