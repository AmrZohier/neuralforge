"""Quick checks: python -m pytest"""
import pytest
import torch

from data import make_puzzles
from evaluate import score
from puzzles import PUZZLES, make_env
from solver import build_concepts, build_tokens

CONFIG = {"data": {"puzzle": "sudoku4", "difficulty": "easy", "train_puzzles": 16}, "training": {"batch_size": 8, "epochs": 2},
          "model": {"size": "small", "slots": 0, "levels": 3, "codebook": 16, "vocabulary_epochs": 2, "nested_dropout": True, "kmeans_start": True,
                    "replace_unused": True, "fair_match": True}}


@pytest.mark.parametrize("name", PUZZLES)
def test_the_known_solutions_are_right(name):
    env = make_env(name)
    for number in range(5):
        puzzle = env.generate(number)
        assert env.check(puzzle, env.solve(puzzle)).solved


def test_both_solvers_answer_every_puzzle():
    env = make_env("sudoku4")
    problems, solutions = make_puzzles(env, "test", 4, torch.device("cpu"))
    concepts = build_concepts(CONFIG, env).eval()
    tokens, _ = build_tokens(CONFIG, env, like=concepts)
    for solver in (concepts, tokens.eval()):
        assert solver(problems).shape == solutions.shape
        assert 0 <= score(solver, env, problems, "test")["test_solved"] <= 1
