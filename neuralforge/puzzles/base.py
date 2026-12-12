"""Env interface shared by every game.

A puzzle is a JSON-safe dict. The model sees a prefix token sequence
(`encode_prefix`) and must emit a fixed-length solution token sequence
(`sol_len`, vocabulary `sol_vocab`). `check` is the ground-truth constraint
checker that both rewards and the UI use.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

Puzzle = dict[str, Any]


@dataclass
class Check:
    solved: bool
    violations: list[int] = field(default_factory=list)  # indices into the solution sequence
    satisfied: float = 0.0  # fraction of solution positions with no violation, in [0, 1]


class Env(ABC):
    name: str
    difficulties: tuple[str, ...]
    prefix_vocab: int
    sol_vocab: int
    prefix_len: int
    sol_len: int

    def __init__(self, difficulty: str = "easy"):
        if difficulty not in self.difficulties:
            raise ValueError(f"{type(self).__name__}: difficulty {difficulty!r} not in {self.difficulties}")
        self.difficulty = difficulty

    @abstractmethod
    def generate(self, seed: int) -> Puzzle:
        """Deterministic: same seed and difficulty give the same puzzle."""

    @abstractmethod
    def solve(self, puzzle: Puzzle) -> list[int] | None:
        """Ground-truth solution tokens, or None if unsolvable."""

    @abstractmethod
    def encode_prefix(self, puzzle: Puzzle) -> list[int]: ...

    @abstractmethod
    def decode_prefix(self, tokens: list[int]) -> Puzzle: ...

    @abstractmethod
    def check(self, puzzle: Puzzle, sol: list[int]) -> Check: ...

    @abstractmethod
    def partial_violations(self, puzzle: Puzzle, sol: list[int]) -> list[int]:
        """Definite violations among the known entries of `sol`; unknown entries are -1."""

    @abstractmethod
    def render(self, puzzle: Puzzle, sol: list[int] | None) -> dict:
        """Compact board description for the dashboard (kind-specific, JSON-safe).

        `sol` may contain -1 for entries not generated yet."""

    def display_violations(self, puzzle: Puzzle, sol: list[int]) -> list[int]:
        return self.partial_violations(puzzle, sol) if -1 in sol else self.check(puzzle, sol).violations

    def reward(self, puzzle: Puzzle, sol: list[int]) -> float:
        """1.0 only for a fully valid solution; otherwise partial credit below 0.5."""
        c = self.check(puzzle, sol)
        return 1.0 if c.solved else 0.5 * c.satisfied

    def info(self) -> dict:
        return {
            "name": self.name,
            "difficulty": self.difficulty,
            "prefix_vocab": self.prefix_vocab,
            "sol_vocab": self.sol_vocab,
            "prefix_len": self.prefix_len,
            "sol_len": self.sol_len,
        }
