"""Score a trained solver on the test puzzles: python evaluate.py results/<name>-seed-0"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from data import make_puzzles
from puzzles import Env, make_env
from solver import PuzzleSolver, build_concepts, build_tokens
from training import choose_device, make_repeatable


def score(solver: PuzzleSolver, env: Env, problems: torch.Tensor, name: str) -> dict[str, float]:
    """The share of puzzles with every cell right, and the share of cells that follow the rules. Checked by the rules of the
    puzzle, so any valid solution counts."""
    checks = [env.check(puzzle, solution) for puzzle, solution in zip(boards(env, problems), solver(problems).tolist())]
    return {f"{name}_solved": float(np.mean([c.solved for c in checks])), f"{name}_satisfied": float(np.mean([c.satisfied for c in checks]))}


def boards(env: Env, problems: torch.Tensor) -> list[dict]:
    return [env.decode_prefix(p) for p in problems.tolist()]


def rewards(env: Env, solutions: torch.Tensor, wanted: list[dict]) -> torch.Tensor:
    return torch.tensor([env.reward(puzzle, solution) for puzzle, solution in zip(wanted, solutions.tolist())], device=solutions.device)


def load_trained(folder: Path, device: torch.device) -> tuple[PuzzleSolver, Env, dict]:
    """The solver from a results or runs folder, its puzzle, and its config."""
    saved = torch.load(folder / "weights.pt", map_location=device)
    config = saved["config"]
    env = make_env(config["data"]["puzzle"], config["data"]["difficulty"])
    solver = build_concepts(config, env)
    if config["model"]["name"] == "tokens":
        solver, _ = build_tokens(config, env, like=solver)
    solver.load_state_dict(saved["model"])
    return solver.to(device).eval(), env, config


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a trained solver on the test puzzles.")
    parser.add_argument("folder", type=Path, help="a folder with a weights.pt in it")
    args = parser.parse_args()
    make_repeatable()
    device = choose_device("auto")
    solver, env, config = load_trained(args.folder, device)
    problems, _ = make_puzzles(env, "test", config["data"]["test_puzzles"], device)
    for name, value in score(solver, env, problems, "test").items():
        print(f"{name:<20}{value:.4f}")


if __name__ == "__main__":
    main()
