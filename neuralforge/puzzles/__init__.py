"""Puzzles with a generator, an exact solver and a checker, so there is always a correct answer to learn from."""
from .base import Check, Env, Puzzle
from .maze import Maze
from .sokoban import Sokoban
from .sudoku import Sudoku

PUZZLES = {"maze": Maze, "sudoku4": lambda d: Sudoku(d, 4), "sudoku6": lambda d: Sudoku(d, 6), "sudoku9": lambda d: Sudoku(d, 9),
           "sokoban": Sokoban}


def make_env(name: str, difficulty: str = "easy") -> Env:
    if name not in PUZZLES:
        raise ValueError(f"Unknown puzzle {name!r}. Choose from {', '.join(PUZZLES)}")
    return PUZZLES[name](difficulty)


__all__ = ["Check", "Env", "Puzzle", "PUZZLES", "make_env"]
