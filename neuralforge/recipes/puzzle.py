"""Teach a model to solve puzzles: Next-Concept Modeling, or the usual one-token-at-a-time way for comparison."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch

from neuralforge import Model, Recipe, Settings, Stage, setting
from neuralforge.batches import Batches
from neuralforge.files import replace
from neuralforge.hints import Hint
from neuralforge.ncm import ConceptGenerator, ConceptTokenizer, TokenByToken, matching_width
from neuralforge.ncm.rewards import advantages, drift, level_advantages
from neuralforge.ncm.transformer import count
from neuralforge.pictures import bars, boards, matrix
from neuralforge.puzzles import PUZZLES, make_env

FIRST_SEED = {"train": 0, "val": 10_000_000, "test": 20_000_000, "practice": 30_000_000}  # so no puzzle is in two sets
SIZES = {"small": dict(width=64, layers=2, inner=192, concept_width=48, slots=8),
         "medium": dict(width=96, layers=3, inner=384, concept_width=64, slots=8),
         "large": dict(width=128, layers=4, inner=512, concept_width=64, slots=12)}
HEADS = 4
CONCEPTS = ("model", "concepts")  # for settings that only matter to this model
SOLVED_WHILE_TRAINING = 128  # checking every validation puzzle after every epoch would take longer than training
PRACTICE_PUZZLES, PUZZLES_PER_STEP, TRIES = 256, 32, 8


@dataclass
class PuzzleSettings(Settings):
    epochs: int = setting(64, "How many times the solver sees the whole training set.", group="Training", low=1, high=100_000, main=True)
    batch_size: int = setting(128, "How many puzzles the model looks at before each small correction.", group="Training", low=1, high=100_000)
    schedule: str = setting("constant", "How the learning rate changes during training. Constant keeps it the same; cosine glides down to zero.",
                            group="Training", choices=("constant", "cosine"))
    patience: int = setting(0, "Stop early when the validation score has not improved for this many epochs. Off (0) by default, because "
                            "stopping one model early would make the comparison unfair.", label="Early stopping patience", group="Training",
                            low=0, high=10_000)
    puzzle: str = setting("maze", "The kind of puzzle. Mazes: mark the path. Sudoku: fill the grid. Sokoban: list the moves that push every "
                          "box onto a goal.", group="Data", choices=tuple(PUZZLES), main=True)
    difficulty: str = setting("easy", "Bigger grids, fewer clues or more boxes.", group="Data", choices=("easy", "medium", "hard"), main=True)
    train_puzzles: int = setting(6000, "How many solved puzzles to learn from. They are made once and reused.", label="Training puzzles", group="Data", low=10, high=10_000_000, main=True)
    val_puzzles: int = setting(200, "Puzzles used to check progress after every epoch.", label="Validation puzzles", group="Data", low=10, high=100_000)
    test_puzzles: int = setting(300, "Puzzles kept aside until the very end, for the score to report.", group="Data", low=10, high=100_000)
    model: str = setting("concepts", "Concepts (NCM) first learns a vocabulary of ideas, then answers in a few coarse-to-fine rounds. Tokens is the "
                         "usual way: it writes the answer one cell at a time. Train both to compare them.", choices=("concepts", "tokens"), main=True)
    size: str = setting("auto", "How big the model is. Auto picks one that suits the puzzle.", choices=("auto", *SIZES))
    fair_match: bool = setting(True, "Give it the same number of parameters and the same amount of computing as the concepts "
                               "model, so a difference comes from the method. Copy a concepts run and switch the model to match that one.",
                               label="Match the concepts model", only_if=("model", "tokens"))
    vocabulary_epochs: int = setting(54, "How long to learn the vocabulary before the solver starts.", low=1, high=100_000, only_if=CONCEPTS)
    levels: int = setting(3, "How many rounds an answer takes, from the rough idea to the details.", low=1, high=12, only_if=CONCEPTS)
    slots: int = setting(0, "How many concepts the last round uses. 0 picks one that suits the size.", low=0, high=512, only_if=CONCEPTS)
    codebook: int = setting(64, "How many different concepts each level can choose from.", label="Concepts per level", low=2, high=65_536,
                            only_if=CONCEPTS)
    nested_dropout: bool = setting(True, "Often rebuild the answer from the first levels alone, which pushes the big picture into them.",
                                   without=False, only_if=CONCEPTS)
    kmeans_start: bool = setting(True, "Start the vocabulary from groups found in the data instead of at random.", label="k-means start",
                                 without=False, only_if=CONCEPTS)
    replace_unused: bool = setting(True, "During the first 60% of vocabulary training, replace concepts nobody uses.",
                                   label="Replace unused concepts", without=False, only_if=CONCEPTS)
    practice_epochs: int = setting(0, "After training, keep practising by trial and error: several tries per puzzle, and the better ones become more "
                                   "likely. 0 skips it. In earlier runs on mazes it lowered the score, so compare with and without.",
                                   label="Practice rounds", low=0, high=100_000, without=0)
    practice_credit: str = setting("gain", "Gain rewards each level for what it added; final gives every level the same credit.",
                                   choices=("gain", "final"), only_if=CONCEPTS)
    practice_learning_rate: float = setting(3e-4, "How big the corrections are while practising.", low=1e-8, high=1.0)
    practice_leash: float = setting(0.02, "Holds the model close to what it knew before practising. Higher is safer but learns less.", low=0.0, high=100.0)


class PuzzleRecipe(Recipe):
    name = "puzzle"
    title = "Puzzles (NCM)"
    about = "Solve mazes, Sudoku and Sokoban with Next-Concept Modeling, and compare it with a standard model."
    Settings = PuzzleSettings
    models = (Model("NCM", "First learns a vocabulary of ideas, then answers in three rounds, from the rough idea to the details.", {"model": "concepts"}),
              Model("Token by token", "The usual way: writes the answer one cell at a time. Same size and computing as NCM, so a gap comes from the method.",
                    {"model": "tokens"}),
              Model("NCM, one round", "Answers in a single round. Shows whether going from rough to detailed matters.", {"levels": 1}),
              Model("NCM, big vocabulary", "Four times as many concepts. Worth trying when the vocabulary can't rebuild the solutions.", {"codebook": 256}),
              Model("NCM with practice", "Keeps practising by trial and error after training.", {"practice_epochs": 5}))

    # ---- training
    def stages(self, run):
        s, self.device = run.settings, run.device
        self.env = make_env(s.puzzle, s.difficulty)
        self.shape = SIZES[_auto_size(s) if s.size == "auto" else s.size]
        (train, self.val, self.test) = (self._puzzles(run, part, n) for part, n in
                                        (("train", s.train_puzzles), ("val", s.val_puzzles), ("test", s.test_puzzles)))
        self.val_boards, self.before_practice = self._boards(self.val[0][:SOLVED_WHILE_TRAINING]), None

        steps = s.vocabulary_epochs * -(-s.train_puzzles // s.batch_size)
        self.concepts = ConceptTokenizer(self.env.sol_vocab, self.env.sol_len, width=self.shape["concept_width"], slots=s.slots or self.shape["slots"],
                                         levels=s.levels, codebook=s.codebook, heads=HEADS, steps=steps, nested_dropout=s.nested_dropout,
                                         kmeans=s.kmeans_start, restarts=s.replace_unused)
        size = dict(width=self.shape["width"], layers=self.shape["layers"], heads=HEADS)
        self.solver = ConceptGenerator(self.env.prefix_vocab, self.env.prefix_len, self.concepts.slots, s.codebook, **size, inner=self.shape["inner"])
        self.training_flops = 3 * s.train_puzzles * (s.vocabulary_epochs * self.concepts.flops() + s.epochs * self.solver.flops())

        if s.model == "concepts":
            yield self._vocabulary_stage(s, train)
            yield self._concept_solver_stage(s, train)
        else:
            yield self._token_solver_stage(run, size, train)
        if s.practice_epochs:
            self.before_practice = self._solved(self._answers(self.test[0]), self._boards(self.test[0]))
            yield self._practice_stage(run)

    def _vocabulary_stage(self, s, train):
        val = self.val[1]

        def evaluate():
            codes = self.concepts.to_concepts(val)
            logits = self.concepts.to_logits(codes)
            used = torch.stack([(torch.bincount(c.flatten(), minlength=s.codebook) > 0).float().mean() for c in codes]).mean()
            return {"val_loss": torch.nn.functional.cross_entropy(logits.flatten(0, 1), val.flatten()),
                    "val_rebuilt": (logits.argmax(-1) == val).all(1).float().mean(), "val_concepts_used": used}

        def watch():
            codes = self.concepts.to_concepts(val)
            rebuilt = [self.concepts.to_solutions([c[:1] for c in codes], k + 1)[0].tolist() for k in range(s.levels)]
            shares = [torch.bincount(c.flatten(), minlength=s.codebook).float() for c in codes]
            idle = sum(int((u == 0).sum()) for u in shares)
            return [self._board_picture("Describing one solution in concepts", 0, [(f"After level {k + 1}", r) for k, r in enumerate(rebuilt)],
                                        about="The solution is squeezed into a handful of concepts and rebuilt from them, first from the rough ones "
                                              "only, then with more detail. Red marks what is wrong."),
                    matrix("Which concepts it uses", torch.stack([u / u.max().clamp(min=1) for u in shares]), [f"Level {k + 1}" for k in range(s.levels)],
                           about="Each cell is one concept in the vocabulary; stronger colour means used more often. Empty cells are concepts it never uses.",
                           says=f"{idle} of {s.levels * s.codebook} concepts are unused.")]

        return Stage("vocabulary", self.concepts, Batches((train[1],), s.batch_size), lambda batch: self.concepts.loss(batch[0], train[1]), evaluate,
                     epochs=s.vocabulary_epochs, watch=watch, reference={"val_loss": self._guess(train[1])},
                     about="It is inventing a small vocabulary of concepts that can describe any solution. It doesn't solve puzzles yet.")

    def _concept_solver_stage(self, s, train):
        codes = [torch.cat(level) for level in zip(*(self.concepts.to_concepts(part) for part in train[1].split(1024)))]
        val_codes = self.concepts.to_concepts(self.val[1])
        return Stage("solver", self.solver, Batches((train[0], *codes), s.batch_size), lambda batch: self.solver.loss(batch[0], list(batch[1:])),
                     lambda: {"val_loss": self.solver.loss(self.val[0], val_codes)["loss"]} | self._val_scores(), "val_solved", "max", watch=self._watch_solver,
                     about="It reads a puzzle and answers in concepts, from the rough idea to the details.")

    def _token_solver_stage(self, run, size, train):
        s, shape = run.settings, dict(problem_vocabulary=self.env.prefix_vocab, problem_length=self.env.prefix_len, vocabulary=self.env.sol_vocab,
                                      length=self.env.sol_len)
        inner, epochs = self.shape["inner"], s.epochs
        if s.fair_match:
            inner = matching_width(count(self.solver), **shape, **size)
        self.solver = TokenByToken(**shape, **size, inner=inner)
        per_epoch = 3 * s.train_puzzles * self.solver.flops()
        if s.fair_match:
            epochs = max(1, round(self.training_flops / per_epoch))
            run.note(f"Matched to the concepts model with these settings: {count(self.solver):,} parameters and {epochs} epochs, which costs about the same "
                     "computing as its vocabulary and solver together.")
        self.training_flops = epochs * per_epoch
        return Stage("solver", self.solver, Batches(train, s.batch_size), lambda batch: self.solver.loss(*batch),
                     lambda: {"val_loss": self.solver.loss(*self.val)["loss"]} | self._val_scores(), "val_solved", "max", epochs=epochs,
                     watch=self._watch_solver, reference={"val_loss": self._guess(train[1])},
                     about="It reads a puzzle and writes the solution one cell at a time, each based on the cells before it.")

    def _practice_stage(self, run):
        s, original = run.settings, copy.deepcopy(self.solver).requires_grad_(False).to(run.device)
        problems, _ = self._puzzles(run, "practice", PRACTICE_PUZZLES)

        def loss(batch):
            puzzles = batch[0].repeat_interleave(TRIES, 0)
            tries, wanted = self.solver.answer(puzzles, temperature=1.0), self._boards(puzzles)
            if s.model == "concepts":
                rewards = torch.stack([self._rewards(self.concepts.to_solutions(tries, k + 1), wanted) for k in range(s.levels)], 1)
                credit, final = level_advantages(rewards, TRIES, s.practice_credit), rewards[:, -1]
                now, before = (m.log_probabilities(puzzles, tries, 1.0) for m in (self.solver, original))
            else:
                final = self._rewards(tries, wanted)
                credit = [advantages(final, TRIES)]
                now, before = ([m.log_probabilities(puzzles, tries, 1.0)] for m in (self.solver, original))
            moved = sum(drift(a, b) for a, b in zip(now, before)) / len(now)
            policy = -sum((c[:, None] * p).mean() for c, p in zip(credit, now)) / len(now)
            return {"loss": policy + s.practice_leash * moved, "reward": final.mean(), "solved": (final == 1).float().mean(), "drift": moved}

        return Stage("practice", self.solver, Batches((problems,), PUZZLES_PER_STEP), loss, self._val_scores, "val_solved", "max", epochs=s.practice_epochs,
                     learning_rate=s.practice_learning_rate, watch=self._watch_solver,
                     about="It is practising: it tries each puzzle several times, and whatever worked better than its average becomes more likely.")

    # ---- answering and scoring
    def _answers(self, problems: torch.Tensor) -> torch.Tensor:
        """The model's solutions. Every model is loaded with its best weights by the time this matters."""
        answer = self.solver.answer(problems)
        return self.concepts.to_solutions(answer) if isinstance(answer, list) else answer

    def _boards(self, problems: torch.Tensor) -> list[dict]:
        return [self.env.decode_prefix(p) for p in problems.tolist()]

    def _rewards(self, solutions: torch.Tensor, wanted: list[dict]) -> torch.Tensor:
        return torch.tensor([self.env.reward(p, s) for p, s in zip(wanted, solutions.tolist())], device=self.device)

    def _solved(self, solutions: torch.Tensor, wanted: list[dict]) -> float:
        return float(np.mean([self.env.check(p, s).solved for p, s in zip(wanted, solutions.tolist())]))

    def _val_scores(self) -> dict[str, float]:
        answers = self._answers(self.val[0][:SOLVED_WHILE_TRAINING])
        checks = [self.env.check(p, s) for p, s in zip(self.val_boards, answers.tolist())]
        return {"val_solved": np.mean([c.solved for c in checks]), "val_satisfied": np.mean([c.satisfied for c in checks])}

    def _guess(self, solutions: torch.Tensor) -> float:
        """The validation loss of answering with how often each value appears at each position."""
        often = torch.nn.functional.one_hot(solutions, self.env.sol_vocab).float().mean(0).clamp(min=1e-4)
        return -often.log().expand(len(self.val[1]), -1, -1).gather(-1, self.val[1][..., None]).mean().item()

    def finish(self, run):
        problems, solutions = self.test
        wanted, scores = self._boards(problems), {}
        started = time.perf_counter()
        answers = self._answers(problems).tolist()
        seconds = time.perf_counter() - started
        checks = [self.env.check(p, a) for p, a in zip(wanted, answers)]
        scores |= {"test_solved": np.mean([c.solved for c in checks]), "test_satisfied": np.mean([c.satisfied for c in checks])}
        if self.before_practice is not None:
            scores["solved_before_practice"] = self.before_practice
        pictures = [self._solving(problems, i, title) for title, i in
                    (("A test puzzle it solved", next((i for i, c in enumerate(checks) if c.solved), None)),
                     ("A test puzzle it got wrong", next((i for i, c in enumerate(checks) if not c.solved), None))) if i is not None]
        if run.settings.model == "concepts":
            codes = self.solver.answer(problems)
            by_level = [self._solved(self.concepts.to_solutions(codes, k + 1), wanted) for k in range(len(codes))]
            pictures.append(bars("Solved after each level", [f"Level {k + 1}" for k in range(len(codes))], by_level,
                                 about="The share of test puzzles already solved when only the first levels are used."))
            scores["vocabulary_limit"] = self._solved(self.concepts.to_solutions(self.concepts.to_concepts(solutions)), wanted)
        run.show(pictures)
        return scores | {"rounds_per_puzzle": len(self.concepts.slots) if run.settings.model == "concepts" else self.env.sol_len,
                         "milliseconds_per_puzzle": 1000 * seconds / len(problems), "training_teraflops": self.training_flops / 1e12}

    # ---- pictures
    def _watch_solver(self) -> list[dict]:
        return [self._solving(self.val[0], i, f"Solving puzzle {i + 1}") for i in range(2)]

    def _solving(self, problems: torch.Tensor, i: int, title: str) -> dict:
        answer = self.solver.answer(problems[i:i + 1])
        if isinstance(answer, list):
            steps = [(f"After level {k + 1}", self.concepts.to_solutions(answer, k + 1)[0].tolist()) for k in range(len(answer))]
            about = "The same puzzle every time. Each board is the answer after one more level of concepts. Red marks rule breaks."
        else:
            cells, n = answer[0].tolist(), self.env.sol_len
            steps = [(f"{done} of {n} cells" if self.env.name != "sokoban" else f"{done} of {n} moves", cells[:done] + [-1] * (n - done))
                     for done in (n // 3, 2 * n // 3, n)]
            about = "The same puzzle every time. The model writes its answer one cell after another. Red marks rule breaks."
        return self._board_picture(title, i, steps, about=about, problems=problems)

    def _board_picture(self, title: str, i: int, steps: list[tuple[str, list[int]]], *, about: str, problems: torch.Tensor | None = None) -> dict:
        puzzle = self.env.decode_prefix((self.val[0] if problems is None else problems)[i].tolist())
        final = self.env.check(puzzle, steps[-1][1])
        says = "The answer is completely right." if final.solved else f"{final.satisfied:.0%} of the answer follows the rules."
        return boards(title, [("The puzzle", self.env.render(puzzle, None)), *((label, self.env.render(puzzle, s)) for label, s in steps)],
                      about=about, says=says)

    # ---- data
    def _puzzles(self, run, part: str, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Problems and solutions as tokens. Every seed always makes the same puzzle, so the sets are kept for other runs."""
        path = run.cache(f"{run.settings.puzzle}-{run.settings.difficulty}-{part}-{n}.npz")
        if not path.exists():
            problems, solutions = [], []
            for seed in range(FIRST_SEED[part], FIRST_SEED[part] + n):
                puzzle = self.env.generate(seed)
                problems.append(self.env.encode_prefix(puzzle))
                solutions.append(self.env.solve(puzzle))
                run.check_stop()
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, problems=np.array(problems), solutions=np.array(solutions))
            replace(temp, path)
        with np.load(path) as saved:
            return tuple(torch.tensor(saved[k].astype(np.int64), device=run.device) for k in ("problems", "solutions"))

    # ---- advice
    @staticmethod
    def hints(history, settings, state):
        stages, found = {stage.name: stage for stage in history.stages}, []
        vocabulary, solver = stages.get("vocabulary"), stages.get("solver")
        if vocabulary and vocabulary.over:
            rebuilt, used = vocabulary.best["val"]["val_rebuilt"], vocabulary.best["val"]["val_concepts_used"]
            if rebuilt < 0.9:
                slots = settings["slots"] or SIZES[_auto_size(PuzzleSettings(**settings)) if settings["size"] == "auto" else settings["size"]]["slots"]
                more = {"slots": slots * 2, "vocabulary_epochs": settings["vocabulary_epochs"] * 2}
                found.append(Hint("warning", "The vocabulary is too small for these puzzles",
                                  f"Only {rebuilt:.0%} of solutions can be rebuilt exactly from their concepts.",
                                  "The solver answers in this vocabulary, so it can never solve many more puzzles than that, however long it trains.",
                                  f"Try {more['slots']} slots and {more['vocabulary_epochs']} vocabulary epochs.", more))
            if used < 0.3:
                found.append(Hint("tip", "Most of the vocabulary is unused", f"It uses {used:.0%} of its concepts.",
                                  "Unused concepts are wasted space. Either the puzzles need fewer, or training settled too early.",
                                  f"Try {max(2, settings['codebook'] // 2)} concepts per level.", {"codebook": max(2, settings["codebook"] // 2)}))
        if solver and solver.over and solver.best["val"]["val_solved"] == 0:
            found.append(Hint("warning", "It can't solve a single puzzle yet", f"After {len(solver.finished)} epochs, none of the validation puzzles are fully right.",
                              f"A puzzle only counts when every cell is right. {solver.best['val']['val_satisfied']:.0%} of its cells follow the rules, so it may "
                              "be closer than it looks.", "Train longer, use more training puzzles, or start with an easier difficulty."))
        final = history.final or {}
        if "solved_before_practice" in final and final["test_solved"] < final["solved_before_practice"]:
            found.append(Hint("warning", "Practising made it worse", f"It solved {final['solved_before_practice']:.1%} of test puzzles before practising and "
                              f"{final['test_solved']:.1%} after.", "Trial and error is noisy, and a model that is already good has more to lose than to gain.",
                              "Skip practice for this puzzle, or use a smaller practice learning rate.", {"practice_epochs": 0}))
        return found


def _auto_size(s: PuzzleSettings) -> str:
    if s.puzzle == "sudoku4":
        return "small"
    return "medium" if s.difficulty == "easy" and s.puzzle in ("maze", "sokoban") else "large"
