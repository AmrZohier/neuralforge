"""Fine-tuning by trial and error: the model answers each puzzle several times, and answers that beat its own average
become more likely (GRPO)."""
from __future__ import annotations

import torch


def advantages(rewards: torch.Tensor, group: int) -> torch.Tensor:
    """How much better each answer is than the average answer to the same puzzle."""
    r = rewards.view(-1, group)
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)


def level_advantages(rewards: torch.Tensor, group: int, credit: str) -> list[torch.Tensor]:
    """rewards[:, k] is the reward of the answer decoded from levels up to k. "final" gives every level the credit of the
    finished answer; "gain" gives each level only what was won after the levels before it."""
    final = rewards[:, -1]
    if credit == "final":
        return [advantages(final, group)] * rewards.shape[1]
    before = torch.cat([torch.zeros_like(rewards[:, :1]), rewards[:, :-1]], dim=1)
    return [advantages(final - before[:, k], group) for k in range(rewards.shape[1])]


def drift(now: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """How far the model has moved from where fine-tuning started (an unbiased estimate of the KL divergence)."""
    d = original - now
    return (d.exp() - d - 1).mean()
