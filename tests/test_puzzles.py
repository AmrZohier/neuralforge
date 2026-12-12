"""The puzzles, the NCM models and the puzzle recipe."""
import pytest
import torch

from neuralforge.history import History, Recording
from neuralforge.ncm import ConceptGenerator, ConceptTokenizer, TokenByToken, matching_width
from neuralforge.ncm.rewards import level_advantages
from neuralforge.ncm.transformer import count
from neuralforge.puzzles import PUZZLES, make_env
from neuralforge.recipe import load_recipes
from neuralforge.trainer import Run, Stopped, train

RECIPE = load_recipes()[0]["puzzle"]
TINY = {"puzzle": "sudoku4", "train_puzzles": 256, "val_puzzles": 40, "test_puzzles": 40, "epochs": 3, "vocabulary_epochs": 4, "batch_size": 64,
        "device": "cpu"}


def settings(**changes):
    return RECIPE.Settings.from_dict(TINY | changes)


@pytest.mark.parametrize("name", PUZZLES)
def test_every_puzzle_accepts_its_own_solution_and_rejects_a_broken_one(name):
    env = make_env(name, "easy")
    for seed in range(5):
        puzzle = env.generate(seed)
        solution = env.solve(puzzle)
        assert len(solution) == env.sol_len and len(env.encode_prefix(puzzle)) == env.prefix_len
        assert env.check(puzzle, solution).solved and env.reward(puzzle, solution) == 1
        assert env.generate(seed) == puzzle
        assert not env.check(env.decode_prefix(env.encode_prefix(puzzle)), [0] * env.sol_len).solved


def test_the_vocabulary_learns_to_describe_solutions():
    torch.manual_seed(0)
    env = make_env("sudoku4", "easy")
    solutions = torch.tensor([env.solve(env.generate(seed)) for seed in range(256)])
    model = ConceptTokenizer(env.sol_vocab, env.sol_len, width=48, slots=8, levels=3, codebook=32, heads=4, steps=300)
    adam = torch.optim.AdamW(model.parameters(), 2e-3)
    for _ in range(300):
        adam.zero_grad()
        model.loss(solutions[torch.randint(256, (64,))], solutions)["loss"].backward()
        adam.step()
    with torch.no_grad():
        codes = model.to_concepts(solutions)
        right = (model.to_solutions(codes) == solutions).float().mean()
        rough = (model.to_solutions(codes, 1) == solutions).float().mean()
    assert right > 0.4 and right > rough  # always guessing one digit would get 0.25


def test_the_matched_baseline_has_the_same_size():
    env = make_env("maze", "easy")
    concepts = ConceptGenerator(env.prefix_vocab, env.prefix_len, (2, 4, 8), 64, width=96, layers=3, heads=4, inner=384)
    shape = dict(problem_vocabulary=env.prefix_vocab, problem_length=env.prefix_len, vocabulary=env.sol_vocab, length=env.sol_len, width=96, layers=3, heads=4)
    tokens = TokenByToken(**shape, inner=matching_width(count(concepts), **shape))
    assert abs(count(tokens) / count(concepts) - 1) < 0.01


def test_gain_credits_each_level_for_what_it_added():
    rewards = torch.tensor([[0.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 0.0]])  # four tries at one puzzle, two levels
    gain, final = level_advantages(rewards, 4, "gain"), level_advantages(rewards, 4, "final")
    assert gain[1][0] > gain[1][2] > gain[1][3]  # adding a right answer beats keeping one, which beats losing one
    assert final[0].tolist() == final[1].tolist()


@pytest.mark.parametrize("model", ["concepts", "tokens"])
def test_a_run_gives_scores_and_pictures(tmp_path, model):
    final = train(RECIPE(), Run(tmp_path / "runs" / "a", settings(model=model, practice_epochs=1)))
    assert {"test_solved", "test_satisfied", "rounds_per_puzzle", "solved_before_practice"} <= set(final)
    assert final["rounds_per_puzzle"] == (3 if model == "concepts" else 16)
    stages = [s.name for s in History(tmp_path / "runs" / "a").stages]
    assert stages == (["vocabulary", "solver", "practice"] if model == "concepts" else ["solver", "practice"])
    recorded = Recording(tmp_path / "runs" / "a").stages
    assert set(recorded) == {*stages, "test"}
    assert recorded["solver"][0]["at"] == 0 and recorded["solver"][0]["pictures"][0]["kind"] == "boards"


def test_both_models_cost_about_the_same_to_train(tmp_path):
    cost = {m: train(RECIPE(), Run(tmp_path / "runs" / m, settings(model=m, epochs=10, vocabulary_epochs=10)))["training_teraflops"]
            for m in ("concepts", "tokens")}
    assert cost["tokens"] == pytest.approx(cost["concepts"], rel=0.05)


@pytest.mark.parametrize("model", ["concepts", "tokens"])
def test_stopping_and_resuming_changes_nothing(tmp_path, model):
    """In every stage, because the vocabulary keeps its own count of steps and practice draws random tries."""
    def score(name, stops):
        run = Run(tmp_path / "runs" / name, settings(model=model, practice_epochs=2))
        for stage, epoch in stops:
            with pytest.raises(Stopped):
                train(RECIPE(), StopsAfter(run.folder, run.settings, stage, epoch))
        final = train(RECIPE(), Run(run.folder, run.settings))
        return {k: v for k, v in final.items() if k != "milliseconds_per_puzzle"}

    stops = [("vocabulary", 2), ("solver", 1), ("practice", 1)] if model == "concepts" else [("solver", 1), ("practice", 1)]
    assert score("whole", []) == score("stopped", stops)


class StopsAfter(Run):
    """A run whose user presses Stop once a stage has finished some epochs."""

    def __init__(self, folder, settings, stage, epoch):
        super().__init__(folder, settings)
        self._wanted = (stage, epoch)

    def check_stop(self):
        history = History(self.folder)
        if any((s.name, len(s.finished)) == self._wanted for s in history.stages):
            raise Stopped
        super().check_stop()
