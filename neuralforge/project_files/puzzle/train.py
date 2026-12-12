"""Train one puzzle solver: python train.py configs/<name>.json --seed 0

Saves the weights and the scores in runs/<name>-seed-<seed>.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from batches import Batches
from data import make_puzzles
from evaluate import boards, rewards, score
from ncm.rewards import advantages, drift, level_advantages
from puzzles import Env, make_env
from solver import PuzzleSolver, build_concepts, build_tokens
from training import choose_device, fit, make_repeatable, seed_everything

CHECKED = 128  # validation puzzles to solve after every epoch; all of them would take longer than training
PRACTICE_PUZZLES, PUZZLES_PER_STEP, TRIES = 256, 32, 8


def train(config: dict, folder: Path) -> dict[str, float]:
    settings, data = config["training"], config["data"]
    device = choose_device(settings["device"])
    make_repeatable()
    stage = itertools.count()

    def new_stage() -> None:
        """Every stage has its own seed, so a change in one doesn't change the luck of the next."""
        seed_everything(settings["seed"] * 1000 + next(stage))

    new_stage()
    env = make_env(data["puzzle"], data["difficulty"])
    train_set, val_set, test_set = (make_puzzles(env, part, data[f"{part}_puzzles"], device) for part in ("train", "val", "test"))
    solver, history = build_concepts(config, env), {}

    def solved() -> dict[str, float]:
        return score(solver, env, val_set[0][:CHECKED], "val")

    if config["model"]["name"] == "concepts":
        solver.to(device)
        history["vocabulary"] = learn_vocabulary(solver, config, train_set, val_set)
        new_stage()
        history["solver"] = learn_to_answer_in_concepts(solver, config, train_set, val_set, solved)
    else:
        solver, epochs = build_tokens(config, env, like=solver)
        solver.to(device)
        history["solver"] = fit(solver.model, Batches(train_set, settings["batch_size"]), lambda batch: solver.model.loss(*batch)["loss"],
                                lambda: {"val_loss": solver.model.loss(*val_set)["loss"]} | solved(), settings, monitor="val_solved", highest=True, epochs=epochs)
    if config["model"]["practice_epochs"]:
        new_stage()
        history["practice"] = practise(solver, config, env, device, solved)

    scores = score(solver, env, test_set[0], "test")
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "model": solver.state_dict()}, folder / "weights.pt")
    (folder / "scores.json").write_text(json.dumps({"test": scores, "epochs": history}, indent=2), encoding="utf-8")
    return scores


def learn_vocabulary(solver: PuzzleSolver, config: dict, train_set, val_set) -> list[dict]:
    """Stage 1: describe any solution in a few concepts, and rebuild it from them."""
    concepts, solutions, val = solver.concepts, train_set[1], val_set[1]

    def evaluate() -> dict[str, float]:
        logits = concepts.to_logits(concepts.to_concepts(val))
        return {"val_loss": F.cross_entropy(logits.flatten(0, 1), val.flatten()), "val_rebuilt": (logits.argmax(-1) == val).all(1).float().mean()}

    return fit(concepts, Batches((solutions,), config["training"]["batch_size"]), lambda batch: concepts.loss(batch[0], solutions)["loss"], evaluate,
               config["training"], epochs=config["model"]["vocabulary_epochs"])


def learn_to_answer_in_concepts(solver: PuzzleSolver, config: dict, train_set, val_set, solved) -> list[dict]:
    """Stage 2: read a puzzle, and give the concepts of its solution, one level at a time."""
    model = solver.model
    codes = [torch.cat(level) for level in zip(*(solver.concepts.to_concepts(part) for part in train_set[1].split(1024)))]
    val_codes = solver.concepts.to_concepts(val_set[1])
    return fit(model, Batches((train_set[0], *codes), config["training"]["batch_size"]), lambda batch: model.loss(batch[0], list(batch[1:]))["loss"],
               lambda: {"val_loss": model.loss(val_set[0], val_codes)["loss"]} | solved(), config["training"], monitor="val_solved", highest=True)


def practise(solver: PuzzleSolver, config: dict, env: Env, device: torch.device, solved) -> list[dict]:
    """Stage 3, optional: try each puzzle several times, and make the tries that beat the average more likely (GRPO)."""
    s, model = config["model"], solver.model
    original = copy.deepcopy(model).requires_grad_(False)
    problems, _ = make_puzzles(env, "practice", PRACTICE_PUZZLES, device)

    def loss(batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        puzzles = batch[0].repeat_interleave(TRIES, 0)
        tries, wanted = model.answer(puzzles, temperature=1.0), boards(env, puzzles)
        now, before = (m.log_probabilities(puzzles, tries, 1.0) for m in (model, original))
        if solver.concepts:
            by_level = torch.stack([rewards(env, solver.concepts.to_solutions(tries, k + 1), wanted) for k in range(s["levels"])], 1)
            credit = level_advantages(by_level, TRIES, s["practice_credit"])
        else:
            credit, now, before = [advantages(rewards(env, tries, wanted), TRIES)], [now], [before]
        moved = sum(drift(a, b) for a, b in zip(now, before)) / len(now)
        policy = -sum((c[:, None] * p).mean() for c, p in zip(credit, now)) / len(now)
        return policy + s["practice_leash"] * moved

    return fit(model, Batches((problems,), PUZZLES_PER_STEP), loss, solved, config["training"], monitor="val_solved", highest=True,
               epochs=s["practice_epochs"], learning_rate=s["practice_learning_rate"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one puzzle solver.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, help="the random choices; the config's own seed by default")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["training"] |= {k: v for k, v in (("seed", args.seed), ("device", args.device)) if v is not None}
    folder = Path("runs") / f"{args.config.stem}-seed-{config['training']['seed']}"
    print(f"\nTest set, saved in {folder}:", train(config, folder))


if __name__ == "__main__":
    main()
