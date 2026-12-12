from __future__ import annotations

import random

from .base import Check, Env, Puzzle

# size -> (box rows, box cols)
BOX = {4: (2, 2), 6: (2, 3), 9: (3, 3)}
# fraction of cells given, per difficulty
GIVENS = {
    4: {"easy": 10, "medium": 8, "hard": 6},
    6: {"easy": 22, "medium": 17, "hard": 13},
    9: {"easy": 40, "medium": 32, "hard": 26},
}


def _peers(n: int):
    br, bc = BOX[n]
    peers = []
    for i in range(n * n):
        r, c = divmod(i, n)
        s = set()
        for k in range(n):
            s.add(r * n + k)
            s.add(k * n + c)
        r0, c0 = r // br * br, c // bc * bc
        for rr in range(r0, r0 + br):
            for cc in range(c0, c0 + bc):
                s.add(rr * n + cc)
        s.discard(i)
        peers.append(tuple(sorted(s)))
    return peers


_PEER_CACHE: dict[int, list] = {}


def peers(n: int):
    if n not in _PEER_CACHE:
        _PEER_CACHE[n] = _peers(n)
    return _PEER_CACHE[n]


def solve_grid(grid: list[int], n: int, limit: int = 1, rng: random.Random | None = None) -> list[list[int]]:
    """Backtracking with minimum-remaining-values. Returns up to `limit` solutions (cell values 1..n)."""
    pe = peers(n)
    g = list(grid)
    sols: list[list[int]] = []
    full = (1 << n) - 1

    def cands(i: int) -> int:
        used = 0
        for p in pe[i]:
            if g[p]:
                used |= 1 << (g[p] - 1)
        return full & ~used

    def rec() -> bool:
        best, best_mask, best_cnt = -1, 0, n + 1
        for i in range(n * n):
            if g[i] == 0:
                m = cands(i)
                cnt = bin(m).count("1")
                if cnt < best_cnt:
                    best, best_mask, best_cnt = i, m, cnt
                    if cnt <= 1:
                        break
        if best < 0:
            sols.append(list(g))
            return len(sols) >= limit
        vals = [v for v in range(n) if best_mask >> v & 1]
        if rng is not None:
            rng.shuffle(vals)
        for v in vals:
            g[best] = v + 1
            if rec():
                return True
        g[best] = 0
        return False

    rec()
    return sols


class Sudoku(Env):
    difficulties = ("easy", "medium", "hard")

    def __init__(self, difficulty: str = "easy", size: int = 4):
        if size not in BOX:
            raise ValueError(f"sudoku size must be one of {sorted(BOX)}")
        super().__init__(difficulty)
        self.size = size
        self.name = f"sudoku{size}"
        self.prefix_vocab = size + 1  # 0 = blank
        self.sol_vocab = size  # digit d is token d-1
        self.prefix_len = self.sol_len = size * size

    def generate(self, seed: int) -> Puzzle:
        n = self.size
        rng = random.Random(f"sudoku{n}-{self.difficulty}-{seed}")
        full = solve_grid([0] * (n * n), n, 1, rng)[0]
        keep = GIVENS[n][self.difficulty]
        grid = list(full)
        order = list(range(n * n))
        rng.shuffle(order)
        givens = n * n
        for i in order:
            if givens <= keep:
                break
            saved = grid[i]
            grid[i] = 0
            if len(solve_grid(grid, n, 2)) == 1:
                givens -= 1
            else:
                grid[i] = saved
        return {"grid": grid, "size": n, "seed": seed, "difficulty": self.difficulty}

    def solve(self, puzzle: Puzzle) -> list[int] | None:
        s = solve_grid(puzzle["grid"], self.size, 1)
        return [v - 1 for v in s[0]] if s else None

    def count_solutions(self, puzzle: Puzzle, limit: int = 2) -> int:
        return len(solve_grid(puzzle["grid"], self.size, limit))

    def encode_prefix(self, puzzle: Puzzle) -> list[int]:
        return list(puzzle["grid"])

    def decode_prefix(self, tokens: list[int]) -> Puzzle:
        return {"grid": list(tokens), "size": self.size, "difficulty": self.difficulty}

    def check(self, puzzle: Puzzle, sol: list[int]) -> Check:
        n = self.size
        pe = peers(n)
        grid = puzzle["grid"]
        bad: set[int] = set()
        for i in range(n * n):
            v = sol[i]
            if grid[i] and v != grid[i] - 1:
                bad.add(i)
            for p in pe[i]:
                if sol[p] == v:
                    bad.add(i)
                    break
        viol = sorted(bad)
        return Check(not viol, viol, 1 - len(viol) / (n * n))

    def partial_violations(self, puzzle: Puzzle, sol: list[int]) -> list[int]:
        n, pe, grid = self.size, peers(self.size), puzzle["grid"]
        bad = set()
        for i in range(n * n):
            v = sol[i]
            if v < 0:
                continue
            if grid[i] and v != grid[i] - 1:
                bad.add(i)
            if any(sol[p] == v for p in pe[i]):
                bad.add(i)
        return sorted(bad)

    def render(self, puzzle: Puzzle, sol: list[int] | None) -> dict:
        n = self.size
        vals = [g if g else (sol[i] + 1 if sol and sol[i] >= 0 else 0) for i, g in enumerate(puzzle["grid"])]
        bad = self.display_violations(puzzle, sol) if sol else []
        return {"kind": "sudoku", "n": n, "box": list(BOX[n]), "given": [int(g > 0) for g in puzzle["grid"]],
                "vals": vals, "bad": bad}
