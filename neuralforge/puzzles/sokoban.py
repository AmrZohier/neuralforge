from __future__ import annotations

import random
from collections import deque

from .base import Check, Env, Puzzle

FLOOR, WALL, BOX, GOAL, PLAYER, BOX_GOAL, PLAYER_GOAL = range(7)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # U D L R
NOOP = 4
MOVE_CHARS = "UDLR."
# size, boxes, horizon T, min optimal length, extra inner walls
LEVELS = {
    "easy": dict(size=6, boxes=1, T=14, min_len=4, walls=1),
    "medium": dict(size=7, boxes=2, T=24, min_len=10, walls=2),
    "hard": dict(size=7, boxes=2, T=30, min_len=13, walls=3),
}


class Sokoban(Env):
    difficulties = ("easy", "medium", "hard")
    prefix_vocab = 7
    sol_vocab = 5

    def __init__(self, difficulty: str = "easy"):
        super().__init__(difficulty)
        cfg = LEVELS[difficulty]
        self.cfg = cfg
        self.n = cfg["size"]
        self.name = "sokoban"
        self.prefix_len = self.n * self.n
        self.sol_len = cfg["T"]

    @staticmethod
    def _parse(grid: list[int], n: int):
        walls = {i for i, t in enumerate(grid) if t == WALL}
        goals = {i for i, t in enumerate(grid) if t in (GOAL, BOX_GOAL, PLAYER_GOAL)}
        boxes = frozenset(i for i, t in enumerate(grid) if t in (BOX, BOX_GOAL))
        player = next(i for i, t in enumerate(grid) if t in (PLAYER, PLAYER_GOAL))
        return walls, goals, boxes, player

    @staticmethod
    def _build(n, walls, goals, boxes, player) -> list[int]:
        g = [FLOOR] * (n * n)
        for w in walls:
            g[w] = WALL
        for x in goals:
            g[x] = GOAL
        for b in boxes:
            g[b] = BOX_GOAL if b in goals else BOX
        g[player] = PLAYER_GOAL if player in goals else PLAYER
        return g

    def _step(self, n, walls, boxes, player, move):
        """Returns (new_boxes, new_player, legal)."""
        dr, dc = MOVES[move]
        r, c = divmod(player, n)
        nr, nc = r + dr, c + dc
        if not (0 <= nr < n and 0 <= nc < n):
            return boxes, player, False
        t = nr * n + nc
        if t in walls:
            return boxes, player, False
        if t in boxes:
            br, bc = nr + dr, nc + dc
            if not (0 <= br < n and 0 <= bc < n):
                return boxes, player, False
            bt = br * n + bc
            if bt in walls or bt in boxes:
                return boxes, player, False
            return (boxes - {t}) | {bt}, t, True
        return boxes, t, True

    def generate(self, seed: int) -> Puzzle:
        cfg, n = self.cfg, self.n
        rng = random.Random(f"sokoban-{self.difficulty}-{seed}")
        interior = [r * n + c for r in range(1, n - 1) for c in range(1, n - 1)]
        for _ in range(2000):
            walls = {i for i in range(n * n) if i not in interior}
            free = list(interior)
            rng.shuffle(free)
            walls.update(free[: cfg["walls"]])
            free = free[cfg["walls"]:]
            goals = set(free[: cfg["boxes"]])
            boxes = set(goals)
            player = free[cfg["boxes"]]
            # reverse play: pull boxes away from their goals
            for _ in range(150):
                m = rng.randrange(4)
                dr, dc = MOVES[m]
                r, c = divmod(player, n)
                nr, nc = r + dr, c + dc
                t = nr * n + nc
                if not (0 < nr < n - 1 and 0 < nc < n - 1) or t in walls or t in boxes:
                    continue
                # pulling: box sits behind the player (opposite to the move direction)
                br, bc = r - dr, c - dc
                bt = br * n + bc
                if 0 < br < n - 1 and 0 < bc < n - 1 and bt in boxes and rng.random() < 0.7:
                    boxes.remove(bt)
                    boxes.add(player)
                player = t
            if boxes == goals:
                continue
            puzzle = {"grid": self._build(n, walls, goals, boxes, player), "n": n, "seed": seed,
                      "difficulty": self.difficulty}
            sol = self.solve(puzzle)
            if sol is None:
                continue
            length = sum(1 for m in sol if m != NOOP)
            if cfg["min_len"] <= length <= cfg["T"]:
                return puzzle
        raise RuntimeError("sokoban generator failed to find a puzzle")

    def solve(self, puzzle: Puzzle) -> list[int] | None:
        n = self.n
        walls, goals, boxes, player = self._parse(puzzle["grid"], n)
        start = (player, boxes)
        if boxes <= goals:
            return [NOOP] * self.sol_len
        prev = {start: None}
        q = deque([start])
        end = None
        while q:
            state = q.popleft()
            p, b = state
            for m in range(4):
                nb, np_, ok = self._step(n, walls, b, p, m)
                if not ok:
                    continue
                ns = (np_, nb)
                if ns in prev:
                    continue
                prev[ns] = (state, m)
                if nb <= goals:
                    end = ns
                    q.clear()
                    break
                q.append(ns)
        if end is None:
            return None
        moves = []
        s = end
        while prev[s] is not None:
            s, m = prev[s]
            moves.append(m)
        moves.reverse()
        if len(moves) > self.sol_len:
            return None
        return moves + [NOOP] * (self.sol_len - len(moves))

    def encode_prefix(self, puzzle: Puzzle) -> list[int]:
        return list(puzzle["grid"])

    def decode_prefix(self, tokens: list[int]) -> Puzzle:
        return {"grid": list(tokens), "n": self.n, "difficulty": self.difficulty}

    def simulate(self, puzzle: Puzzle, sol: list[int]):
        """Yields (boxes, player, legal) after each move; illegal moves leave the state unchanged."""
        n = self.n
        walls, goals, boxes, player = self._parse(puzzle["grid"], n)
        out = []
        for m in sol:
            if m == NOOP:
                out.append((boxes, player, True))
                continue
            boxes, player, ok = self._step(n, walls, boxes, player, m)
            out.append((boxes, player, ok))
        return out, goals

    def check(self, puzzle: Puzzle, sol: list[int]) -> Check:
        trace, goals = self.simulate(puzzle, sol)
        viol = [i for i, (_, _, ok) in enumerate(trace) if not ok]
        boxes = trace[-1][0]
        solved = boxes <= goals and not viol
        on_goal = len(boxes & goals) / max(1, len(boxes))
        satisfied = 0.5 * (1 - len(viol) / self.sol_len) + 0.5 * on_goal
        return Check(solved, viol, 1.0 if solved else min(satisfied, 0.999))

    @staticmethod
    def _known(sol: list[int]) -> list[int]:
        return sol[: sol.index(-1)] if -1 in sol else sol

    def partial_violations(self, puzzle: Puzzle, sol: list[int]) -> list[int]:
        trace, _ = self.simulate(puzzle, self._known(sol))
        return [i for i, (_, _, ok) in enumerate(trace) if not ok]

    def render(self, puzzle: Puzzle, sol: list[int] | None) -> dict:
        n = self.n
        walls, goals, boxes, player = self._parse(puzzle["grid"], n)
        moves, bad = "", []
        if sol:
            known = self._known(sol)
            trace, _ = self.simulate(puzzle, known)
            if trace:
                boxes, player, _ = trace[-1]
            moves = "".join(MOVE_CHARS[m] for m in known) + "?" * (len(sol) - len(known))
            bad = [i for i, (_, _, ok) in enumerate(trace) if not ok]
        static = [1 if i in walls else (3 if i in goals else 0) for i in range(n * n)]
        return {"kind": "sokoban", "n": n, "grid": static, "boxes": sorted(boxes), "player": player,
                "moves": moves, "bad": bad}
