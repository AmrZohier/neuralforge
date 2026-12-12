"""The usual way to do it, for comparison: the same transformer writing the solution one token at a time."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .generator import pick
from .transformer import Stack, count


class TokenByToken(nn.Module):
    def __init__(self, problem_vocabulary: int, problem_length: int, vocabulary: int, length: int, *, width: int, layers: int, heads: int,
                 inner: int):
        super().__init__()
        self.problem_length, self.length, self.vocabulary, self.width = problem_length, length, vocabulary, width
        self.problem = nn.Embedding(problem_vocabulary, width)
        self.problem_position = nn.Parameter(torch.randn(problem_length, width) * 0.02)
        self.token = nn.Embedding(vocabulary + 1, width)  # the extra one means "start"
        self.position = nn.Parameter(torch.randn(length, width) * 0.02)
        self.stack = Stack(width, layers, heads, inner)
        self.head = nn.Linear(width, vocabulary)
        size = problem_length + length
        mask = torch.ones(size, size, dtype=torch.bool).tril()
        mask[:problem_length, :problem_length] = True
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, problems: torch.Tensor, solutions: torch.Tensor) -> torch.Tensor:
        """Scores for each position, given the real tokens before it."""
        before = F.pad(solutions[:, :-1], (1, 0), value=self.vocabulary)
        return self._scores(problems, before)

    def _scores(self, problems: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.problem(problems) + self.problem_position, self.token(before) + self.position[:before.shape[1]]], dim=1)
        return self.head(self.stack(x, self.mask[:x.shape[1], :x.shape[1]])[:, self.problem_length:])

    def loss(self, problems: torch.Tensor, solutions: torch.Tensor) -> dict[str, torch.Tensor]:
        scores = self(problems, solutions)
        return {"loss": F.cross_entropy(scores.flatten(0, 1), solutions.flatten()),
                "tokens_right": (scores.argmax(-1) == solutions).float().mean()}

    @torch.no_grad()
    def answer(self, problems: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
        before = problems.new_full((len(problems), 1), self.vocabulary)
        for _ in range(self.length):
            before = torch.cat([before, pick(self._scores(problems, before)[:, -1:], temperature)], dim=1)
        return before[:, 1:]

    def log_probabilities(self, problems: torch.Tensor, solutions: torch.Tensor, temperature: float) -> torch.Tensor:
        return F.log_softmax(self(problems, solutions) / temperature, -1).gather(-1, solutions[..., None])[..., 0]

    def flops(self) -> float:
        """For one problem."""
        return self.stack.flops(self.problem_length + self.length) + 2.0 * self.width * self.vocabulary * self.length


def matching_width(parameters: int, **shape) -> int:
    """The inner width that gives a TokenByToken model as close to this many parameters as possible."""
    def size(inner: int) -> int:
        return count(TokenByToken(**shape, inner=inner))
    per_unit = (size(16) - size(8)) / 8
    return max(8, 8 + round((parameters - size(8)) / per_unit))
