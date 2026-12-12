# Contributing

1. Set up with `.\setup.ps1` (see the [README](README.md)).
2. Make your change, with a test that fails without it.
3. Run `.venv\Scripts\python.exe -m pytest`.

Rules worth knowing:

- **One training loop.** Anything that trains a model is a recipe. If a recipe can't do what you need, improve `trainer.py`.
- **Preprocessing learns from training rows only.** `tests/test_data.py` guards this.
- **Resume is exact.** Anything random in the trainer has to survive a checkpoint. `tests/test_trainer.py` guards this.
- **A hint shows its evidence.** New rules in `hints.py` quote the numbers they are based on, say what they mean in plain words, and
  get a made-up run in `tests/test_hints.py`.
- **Colours and icons** come from `neuralforge/app/theme.py`, so light and dark both work.
