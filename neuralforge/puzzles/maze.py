from __future__ import annotations

import random
from collections import deque

from .base import Check, Env, Puzzle

# prefix tokens: 0 open, 1 wall, 2 start, 3 goal. solution tokens: 1 = on the path.
SIZES = {"easy": 7, "medium": 9, "hard": 11}
OPEN, WALL, START, GOAL = 0, 1, 2, 3


def _nbrs(i: int, n: int):
    r, c = divmod(i, n)
    if r > 0:
        yield i - n
    if r < n - 1:
        yield i + n
    if c > 0:
        yield i - 1
    if c < n - 1:
        yield i + 1


class Maze(Env):
    """Perfect maze on an odd n x n grid (walls are cells). The path is unique."""

    difficulties = ("easy", "medium", "hard")
    prefix_vocab = 4
    sol_vocab = 2

    def __init__(self, difficulty: str = "easy"):
        super().__init__(difficulty)
        self.n = SIZES[difficulty]
        self.name = "maze"
        self.prefix_len = self.sol_len = self.n * self.n

    def generate(self, seed: int) -> Puzzle:
        n = self.n
        rng = random.Random(f"maze-{self.difficulty}-{seed}")
        grid = [WALL] * (n * n)
        cells = [(r, c) for r in range(1, n, 2) for c in range(1, n, 2)]
        start = rng.choice(cells)
        grid[start[0] * n + start[1]] = OPEN
        stack = [start]
        while stack:
            r, c = stack[-1]
            opts = [(r + dr, c + dc, dr, dc) for dr, dc in ((2, 0), (-2, 0), (0, 2), (0, -2))
                    if 0 < r + dr < n and 0 < c + dc < n and grid[(r + dr) * n + c + dc] == WALL]
            if not opts:
                stack.pop()
                continue
            nr, nc, dr, dc = rng.choice(opts)
            grid[(r + dr // 2) * n + c + dc // 2] = OPEN
            grid[nr * n + nc] = OPEN
            stack.append((nr, nc))
        far = self._bfs_far(grid, start[0] * n + start[1])
        g = self._bfs_far(grid, far)
        grid[far] = START
        grid[g] = GOAL
        return {"grid": grid, "n": n, "seed": seed, "difficulty": self.difficulty}

    def _bfs_far(self, grid, src):
        n = self.n
        dist = {src: 0}
        q = deque([src])
        last = src
        while q:
            u = q.popleft()
            last = u
            for v in _nbrs(u, n):
                if grid[v] != WALL and v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return last

    def solve(self, puzzle: Puzzle) -> list[int] | None:
        n, grid = self.n, puzzle["grid"]
        s, g = grid.index(START), grid.index(GOAL)
        prev = {s: None}
        q = deque([s])
        while q:
            u = q.popleft()
            if u == g:
                break
            for v in _nbrs(u, n):
                if grid[v] != WALL and v not in prev:
                    prev[v] = u
                    q.append(v)
        if g not in prev:
            return None
        sol = [0] * (n * n)
        u = g
        while u is not None:
            sol[u] = 1
            u = prev[u]
        return sol

    def count_paths(self, puzzle: Puzzle) -> int:
        """Number of simple S-G paths (DFS); used to verify uniqueness in tests."""
        n, grid = self.n, puzzle["grid"]
        s, g = grid.index(START), grid.index(GOAL)
        count = 0

        def dfs(u, seen):
            nonlocal count
            if u == g:
                count += 1
                return
            for v in _nbrs(u, n):
                if grid[v] != WALL and v not in seen:
                    seen.add(v)
                    dfs(v, seen)
                    seen.discard(v)

        dfs(s, {s})
        return count

    def encode_prefix(self, puzzle: Puzzle) -> list[int]:
        return list(puzzle["grid"])

    def decode_prefix(self, tokens: list[int]) -> Puzzle:
        return {"grid": list(tokens), "n": self.n, "difficulty": self.difficulty}

    def check(self, puzzle: Puzzle, sol: list[int]) -> Check:
        """A solution is the set of marked cells; it must be exactly one simple S-G path."""
        n, grid = self.n, puzzle["grid"]
        s, g = grid.index(START), grid.index(GOAL)
        bad: set[int] = set()
        marked = [i for i in range(n * n) if sol[i] == 1]
        mset = set(marked)
        for i in marked:
            if grid[i] == WALL:
                bad.add(i)
        for e in (s, g):
            if e not in mset:
                bad.add(e)
        for i in marked:
            deg = sum(1 for v in _nbrs(i, n) if v in mset)
            want = 1 if i in (s, g) else 2
            if deg != want:
                bad.add(i)
        reach = set()
        if s in mset:
            q = deque([s])
            reach.add(s)
            while q:
                u = q.popleft()
                for v in _nbrs(u, n):
                    if v in mset and v not in reach:
                        reach.add(v)
                        q.append(v)
        for i in mset - reach:
            bad.add(i)
        if g not in reach:
            bad.add(g)
        viol = sorted(bad)
        return Check(not viol, viol, 1 - len(viol) / (n * n))

    def partial_violations(self, puzzle: Puzzle, sol: list[int]) -> list[int]:
        n, grid = self.n, puzzle["grid"]
        marked = {i for i in range(n * n) if sol[i] == 1}
        bad = {i for i in marked if grid[i] == WALL}
        for i in marked:
            if sum(1 for v in _nbrs(i, n) if v in marked) > 2:
                bad.add(i)
        return sorted(bad)

    def render(self, puzzle: Puzzle, sol: list[int] | None) -> dict:
        path = [i for i, v in enumerate(sol) if v == 1] if sol else []
        bad = self.display_violations(puzzle, sol) if sol else []
        return {"kind": "maze", "n": self.n, "grid": puzzle["grid"], "path": path, "bad": bad}
