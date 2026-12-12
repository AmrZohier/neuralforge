"""Makes the puzzles. The same number always gives the same puzzle, so the sets never change and never overlap."""
from __future__ import annotations

import torch

from puzzles import Env

FIRST = {"train": 0, "val": 10_000_000, "test": 20_000_000, "practice": 30_000_000}


def make_puzzles(env: Env, part: str, n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Problems and solutions as tokens, one row per puzzle."""
    puzzles = [env.generate(number) for number in range(FIRST[part], FIRST[part] + n)]
    return torch.tensor([env.encode_prefix(p) for p in puzzles], device=device), torch.tensor([env.solve(p) for p in puzzles], device=device)
