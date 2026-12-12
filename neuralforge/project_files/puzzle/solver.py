"""Puts a whole puzzle solver together, with concepts (NCM) or one token at a time."""
from __future__ import annotations

import torch
from torch import nn

from ncm import ConceptGenerator, ConceptTokenizer, TokenByToken, matching_width
from ncm.transformer import count
from puzzles import Env

SIZES = {"small": dict(width=64, layers=2, inner=192, concept_width=48, slots=8),
         "medium": dict(width=96, layers=3, inner=384, concept_width=64, slots=8),
         "large": dict(width=128, layers=4, inner=512, concept_width=64, slots=12)}
HEADS = 4


class PuzzleSolver(nn.Module):
    """Reads problems and gives solutions. `concepts` is the vocabulary that the answer is written in; without one, the
    model writes the solution itself, one token at a time."""

    def __init__(self, model: nn.Module, concepts: ConceptTokenizer | None = None):
        super().__init__()
        self.model, self.concepts = model, concepts

    def forward(self, problems: torch.Tensor) -> torch.Tensor:
        answer = self.model.answer(problems)
        return self.concepts.to_solutions(answer) if self.concepts else answer


def build_concepts(config: dict, env: Env) -> PuzzleSolver:
    """Next-Concept Modeling: a vocabulary of concepts, and a model that answers in them from the rough idea to the details."""
    s, training = config["model"], config["training"]
    size = size_of(config, env)
    steps = s["vocabulary_epochs"] * -(-config["data"]["train_puzzles"] // training["batch_size"])
    concepts = ConceptTokenizer(env.sol_vocab, env.sol_len, width=size["concept_width"], slots=s["slots"] or size["slots"], levels=s["levels"], codebook=s["codebook"],
                                heads=HEADS, steps=steps, nested_dropout=s["nested_dropout"], kmeans=s["kmeans_start"], restarts=s["replace_unused"])
    model = ConceptGenerator(env.prefix_vocab, env.prefix_len, concepts.slots, s["codebook"], width=size["width"], layers=size["layers"], heads=HEADS,
                             inner=size["inner"])
    return PuzzleSolver(model, concepts)


def build_tokens(config: dict, env: Env, like: PuzzleSolver) -> tuple[PuzzleSolver, int]:
    """The usual way, and how many epochs to train it. With fair_match it gets as many parameters, and as much computing, as
    the concepts model `like`, so that a difference comes from the method."""
    s, training, size = config["model"], config["training"], size_of(config, env)
    shape = dict(problem_vocabulary=env.prefix_vocab, problem_length=env.prefix_len, vocabulary=env.sol_vocab, length=env.sol_len, width=size["width"],
                 layers=size["layers"], heads=HEADS)
    model = TokenByToken(**shape, inner=matching_width(count(like.model), **shape) if s["fair_match"] else size["inner"])
    if not s["fair_match"]:
        return PuzzleSolver(model), training["epochs"]
    computing = s["vocabulary_epochs"] * like.concepts.flops() + training["epochs"] * like.model.flops()
    return PuzzleSolver(model), max(1, round(computing / model.flops()))


def size_of(config: dict, env: Env) -> dict[str, int]:
    name = config["model"]["size"]
    if name == "auto":
        name = "small" if config["data"]["puzzle"] == "sudoku4" else "medium" if env.difficulty == "easy" and env.name in ("maze", "sokoban") else "large"
    return SIZES[name]
