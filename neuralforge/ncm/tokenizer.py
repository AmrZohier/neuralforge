"""Stage 1: learns a vocabulary of concepts that can describe any solution, from coarse to fine.

A multiscale residual VQ-VAE. The solution is encoded into a few slots; each level describes what the levels before it
left out, with its own codebook, and later levels use more slots. Nested dropout makes the decoder work from the first
few levels alone, which is what pushes the big picture into the early ones.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .transformer import Stack

COMMITMENT = 0.25
KMEANS_EXAMPLES, RESTART_EXAMPLES = 1024, 256


def slots_per_level(levels: int, most: int) -> list[int]:
    """Grows geometrically and ends at `most`: 3 levels up to 8 slots gives 2, 4, 8."""
    slots = [max(1, round(most ** ((i + 1) / levels))) for i in range(levels)]
    return [*slots[:-1], most]


def resample(x: torch.Tensor, slots: int) -> torch.Tensor:
    """(batch, slots, width) to another number of slots: averages going down, repeats going up."""
    if x.shape[1] == slots:
        return x
    if slots > x.shape[1]:
        return F.interpolate(x.transpose(1, 2), size=slots, mode="nearest").transpose(1, 2)
    return torch.stack([x[:, i * x.shape[1] // slots:-(-(i + 1) * x.shape[1] // slots)].mean(1) for i in range(slots)], dim=1)


class ConceptTokenizer(nn.Module):
    """`steps` is how long it will train for. The schedule follows from it: first the autoencoder alone, then the
    codebooks (started with k-means), with unused concepts replaced until 60% of the way."""

    def __init__(self, vocabulary: int, length: int, *, width: int = 64, slots: int = 8, levels: int = 3, codebook: int = 64,
                 layers: int = 2, heads: int = 4, steps: int = 2500, nested_dropout: bool = True, kmeans: bool = True,
                 restarts: bool = True):
        super().__init__()
        self.vocabulary, self.length, self.width, self.codebook = vocabulary, length, width, codebook
        self.slots, self.levels = slots_per_level(levels, slots), levels
        self.nested_dropout, self.kmeans, self.restarts = nested_dropout, kmeans, restarts
        self.warmup, self.restart_every, self.restart_until = round(0.16 * steps), max(1, steps // 25), round(0.6 * steps)
        self.steps_taken = 0

        self.token = nn.Embedding(vocabulary, width)
        self.position = nn.Parameter(torch.randn(length, width))
        self.read = nn.Parameter(torch.randn(slots, width))
        self.write = nn.Parameter(torch.randn(length, width))
        self.slot = nn.Parameter(torch.randn(slots, width))
        self.encoder, self.decoder = Stack(width, layers, heads, 4 * width), Stack(width, layers, heads, 4 * width)
        self.out = nn.Linear(width, vocabulary)
        self.codebooks = nn.ModuleList(nn.Embedding(codebook, width) for _ in range(levels))
        for book in self.codebooks:
            nn.init.normal_(book.weight, std=0.5)
        self.register_buffer("uses", torch.zeros(levels, codebook))

    def get_extra_state(self) -> int:
        return self.steps_taken

    def set_extra_state(self, steps: int) -> None:
        self.steps_taken = steps

    # ---- training
    def loss(self, solutions: torch.Tensor, examples: torch.Tensor) -> dict[str, torch.Tensor]:
        """One training step's loss. `examples` is the whole training set, for setting up and repairing the codebooks."""
        step = self.steps_taken
        self.steps_taken += 1
        z = self.encode(solutions)
        if step < self.warmup:
            return {"loss": self._error(self.decode_latent(z), solutions)}
        if step == self.warmup and self.kmeans:
            self._kmeans(self._some(examples, KMEANS_EXAMPLES))
        elif self.restarts and step <= self.restart_until and (step - self.warmup) % self.restart_every == 0 and step > self.warmup:
            self._replace_unused(self._some(examples, RESTART_EXAMPLES))
        active = torch.randint(1, self.levels + 1, (len(solutions),), device=z.device) if self.nested_dropout else None
        z_hat, codes, misfit = self.quantize(z, active)
        for k, c in enumerate(codes):
            self.uses[k] += torch.bincount(c.flatten(), minlength=self.codebook)
        rebuild = self._error(self.decode_latent(z_hat), solutions)
        return {"loss": rebuild + misfit, "rebuild_loss": rebuild}

    def _error(self, logits: torch.Tensor, solutions: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.flatten(0, 1), solutions.flatten())

    @staticmethod
    def _some(examples: torch.Tensor, n: int) -> torch.Tensor:
        return examples[torch.randint(0, len(examples), (min(n, len(examples)),), device=examples.device)]

    @torch.no_grad()
    def _leftovers(self, solutions: torch.Tensor):
        """What each level is asked to describe: yields (level, vectors), and expects that level's codebook to be final."""
        residual = self.encode(solutions)
        for k in range(self.levels):
            asked = resample(residual, self.slots[k])
            yield k, asked.reshape(-1, self.width)
            residual = residual - resample(self.codebooks[k](self._nearest(asked, k)), self.slots[-1])

    @torch.no_grad()
    def _kmeans(self, solutions: torch.Tensor, rounds: int = 10) -> None:
        for k, vectors in self._leftovers(solutions):
            centres = vectors[torch.randint(0, len(vectors), (self.codebook,), device=vectors.device)]
            centres = centres + 0.01 * torch.randn_like(centres)
            for _ in range(rounds):
                nearest = torch.cdist(vectors, centres).argmin(1)
                for c in range(self.codebook):
                    mine = vectors[nearest == c]
                    if len(mine):
                        centres[c] = mine.mean(0)
            self.codebooks[k].weight.copy_(centres)

    @torch.no_grad()
    def _replace_unused(self, solutions: torch.Tensor) -> None:
        for k, vectors in self._leftovers(solutions):
            unused = (self.uses[k] == 0).nonzero().flatten()
            fresh = vectors[torch.randint(0, len(vectors), (len(unused),), device=vectors.device)]
            self.codebooks[k].weight[unused] = fresh + 0.01 * torch.randn_like(fresh)
        self.uses.zero_()

    # ---- solutions to concepts and back
    def encode(self, solutions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.token(solutions) + self.position, self.read.expand(len(solutions), -1, -1)], dim=1)
        return self.encoder(x)[:, self.length:]

    def _nearest(self, vectors: torch.Tensor, level: int) -> torch.Tensor:
        book = self.codebooks[level].weight
        return (vectors.square().sum(-1, keepdim=True) - 2 * vectors @ book.T + book.square().sum(-1)).argmin(-1)

    def quantize(self, z: torch.Tensor, active: torch.Tensor | None = None) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """The described latent, the concept ids per level, and how badly they fit. `active` is how many levels each
        example may use."""
        residual, z_hat, codes, misfit = z, torch.zeros_like(z), [], z.new_zeros(())
        for k in range(self.levels):
            asked = resample(residual, self.slots[k])
            chosen = self._nearest(asked.detach(), k)
            answer = self.codebooks[k](chosen)
            misfit = misfit + F.mse_loss(answer, asked.detach()) + COMMITMENT * F.mse_loss(asked, answer.detach())
            spread = resample(asked + (answer - asked).detach(), self.slots[-1])  # gradients skip the lookup
            z_hat = z_hat + (spread if active is None else spread * (k < active).view(-1, 1, 1))
            residual = residual - spread.detach()
            codes.append(chosen)
        return z_hat, codes, misfit / self.levels

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z + self.slot, self.write.expand(len(z), -1, -1)], dim=1)
        return self.out(self.decoder(x)[:, self.slots[-1]:])

    @torch.no_grad()
    def to_concepts(self, solutions: torch.Tensor) -> list[torch.Tensor]:
        return self.quantize(self.encode(solutions))[1]

    @torch.no_grad()
    def to_logits(self, codes: list[torch.Tensor], levels: int | None = None) -> torch.Tensor:
        """The solution described by the first `levels` levels, as scores for every position."""
        used = codes[:levels or self.levels]
        return self.decode_latent(sum(resample(self.codebooks[k](c), self.slots[-1]) for k, c in enumerate(used)))

    def to_solutions(self, codes: list[torch.Tensor], levels: int | None = None) -> torch.Tensor:
        return self.to_logits(codes, levels).argmax(-1)

    def flops(self) -> float:
        """For one solution."""
        lookups = 2.0 * self.width * self.codebook * sum(self.slots)
        return (self.encoder.flops(self.length + self.slots[-1]) + self.decoder.flops(self.length + self.slots[-1]) + lookups
                + 2.0 * self.width * self.vocabulary * self.length)
