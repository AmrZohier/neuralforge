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
- **The coach finds, the AI only words.** `coach.py` decides what happened from the numbers. The AI may suggest a reason, and an answer
  with a number that isn't in the facts is thrown away. When luck could explain a result, the AI isn't asked for a reason.
- **A model is one file in `neuralforge/models/`** that needs only PyTorch. Its class takes `inputs` (the shape of one example) and
  `outputs`, and every other argument has a default and a line in the docstring. The app builds the form from that.
- **Exported code gives the same scores.** A change to the trainer, the data or a recipe also has to reach `project_files/`.
  `tests/test_project.py` trains with both and compares.
- **A tick never rebuilds a page.** It updates the widgets that are there. `test_nothing_flickers_while_training` guards this.
- **Pictures never change the training.** A stage's `watch` returns pictures from `pictures.py`. The app, the replay and the paper
  figures all draw the same data, so a new kind of picture needs drawing in both `app/picture_view.py` and `figures.py`.
- **Settings describe themselves.** `without=` names the value that switches a part of the method off, so papers can ask for that test.
  `only_if=` hides a setting when it does nothing. `main=True` keeps a setting in view; the rest
  wait under "More settings". `Recipe.models` lists starting points, and `Recipe.hints` adds advice only that recipe can give.
- **A paper's to-do list is never stored.** `papers.py` works it out from the runs, figures and text each time.
- **Colours and icons** come from `neuralforge/app/theme.py`, and the look of buttons, panels and lists from `app/style.py`, so light and
  dark both work. A page has one `primary` button. Anything that isn't needed at first goes in a `Fold`.
