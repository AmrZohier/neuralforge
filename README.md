# NeuralForge

A Windows app for training PyTorch models on your own computer. It runs the training, shows what is happening, and explains it in
plain words.

You describe what is special about a project (data, model, loss) in one small file called a **recipe**. NeuralForge does the rest:
training loop, GPU, checkpoints, resume, early stopping, seeds, charts and hints.

## Start

1. Set it up once, in PowerShell. If you already have an environment with PyTorch, reuse it and skip a 3 GB download:

   ```powershell
   .\setup.ps1 -TorchFrom E:\AI\venv
   ```

   Without one, run `.\setup.ps1`.
2. Double-click `NeuralForge.cmd`.
3. Add a data file (CSV, TSV or Parquet), choose the column to predict, and press **Start training**.

## What it does

- **Explains training while it happens.** Every setting and chart says what it means. Hints point out overfitting, exploding loss, a
  model that isn't learning, misleading accuracy, possible data leakage and more. Each one shows the numbers it is based on, and can
  set up a new run with the fix filled in.
- **Keeps scores honest.** Rows are split into training, validation and test sets first, and preprocessing is learned from the
  training rows only. The test set is scored once, at the end.
- **Resumes exactly.** A stopped run that is resumed gives the same result as one that was never interrupted.
- **Keeps training when the app is closed.** Each run is its own process. Queued runs start one at a time while the app is open.
- **Records what you did.** Every run keeps its settings, seed, dataset fingerprint, PyTorch version, GPU, measurements and model.

## Make your own recipe

Copy [my_recipes/_template.py](my_recipes/_template.py) to `my_recipes/<name>.py`, change it, and restart the app. The form, charts,
hints and resume work without any extra code. A recipe can have several stages that train one after another, each using the models
before it.

## How it is put together

| File | Job |
|---|---|
| `neuralforge/recipe.py` | What a recipe is: `Recipe`, `Stage`, `Settings`, `setting()` |
| `neuralforge/trainer.py` | The only training loop |
| `neuralforge/data.py` | Tables to tensors, without leaks between the splits |
| `neuralforge/recipes/` | Recipes that come with the app |
| `neuralforge/workspace.py`, `worker.py` | Datasets, the queue, and one process per run |
| `neuralforge/history.py`, `hints.py` | Reading a run's measurements, and what to say about them |
| `neuralforge/app/` | The window |
| `workspace/` | Your datasets list and runs (not in Git) |
| `legacy/` | The earlier web version, kept for reference. Nothing uses it. |

A run's folder holds `run.json` (what was asked), `status.json`, `metrics.jsonl` (everything measured), `checkpoints/`, and
`console.log` if you need to see an error in full.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
```

They train real models in real processes and click through the app, so they take about a minute.

## Not there yet

Comparing runs side by side, paper figures and tables, hyperparameter search, image and NCM recipes.

## License

MIT
