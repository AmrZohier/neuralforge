# NeuralForge

A Windows app for training PyTorch models on your own computer. It runs the training, shows what the model is learning while it
learns, explains it in plain words, and helps you turn the results into a paper.

You describe what is special about a project (data, model, loss) in one small file called a **recipe**. NeuralForge does the rest:
training loop, GPU, checkpoints, resume, early stopping, seeds, charts and hints.

![Replaying a training: four mixed-up colours, one for each class, pull apart as the model learns](docs/images/watch.gif)

## Start

You need Windows and Python 3.12 or newer. An NVIDIA graphics card makes training faster but isn't required.

1. Get the code and set it up once, in PowerShell:

   ```powershell
   git clone https://github.com/AmrZohier/neuralforge.git
   cd neuralforge
   powershell -ExecutionPolicy Bypass -File setup.ps1
   ```

   If you already have an environment with PyTorch, reuse it and skip a 3 GB download:

   ```powershell
   powershell -ExecutionPolicy Bypass -File setup.ps1 -TorchFrom C:\path\to\environment
   ```
2. Double-click `NeuralForge.cmd`.
3. Add your data, choose a model, and press **Start training**. Data is a CSV, TSV or Parquet file, or a folder of images with one
   folder inside it per class.

To try it without data of your own, make an example on the **Data** page, or pick the **Puzzles (NCM)** recipe, which makes its own
Sudokus, mazes and Sokoban levels.

## Models

| Data | Models that come with the app |
|---|---|
| Tables | MLP, residual MLP |
| Images | CNN, ResNet, vision transformer, MLP |
| Time series | LSTM, GRU, temporal CNN, transformer, MLP |
| Puzzles | Next-Concept Modeling, token by token |

Add any other model on the **Models** page, in one of three ways:

- **Stack layers.** Pick layers from a list, and the app writes the PyTorch code while you do. It says so when two layers don't fit.
- **Describe it.** A small AI on your own computer suggests the layers. You can also copy a request for a bigger AI, and paste its answer.
- **Paste code.** Any PyTorch `nn.Module` works. Arguments with a default become settings.

Every model is tried on made-up data before it is saved, and mistakes are shown with their line number. Your models are plain files in
`my_models/`. Only add code you trust: it runs on your computer.

## The code behind a model

The **Code** tab of a training shows everything needed to train that model again, as a project with its own README, model, data,
training loop, tests, settings and results. **Save as a project** writes it to a folder, and it runs without NeuralForge. **Export the
code** in a paper does the same for all the models the paper compares. The same seed gives the same scores as in the app.

## What it does

| Compare models fairly | See how a training went |
|---|---|
| ![The Compare page: three models with three seeds each, and whether the gaps are more than luck](docs/images/compare.png) | ![The charts of one training, with the coach's notes beside them](docs/images/charts.png) |

- **Shows the model learning.** **Watch** shows the model's answers on real examples, the map it draws of your data, what it
  mixes up, and which layers are still changing. It updates live, and you can replay the whole run afterwards.
- **Has a coach that watches.** It speaks up when something happens: the model starts to learn, suddenly improves, falls behind an
  earlier one, overfits, or stops improving. When a training ends, it compares it with your most similar earlier model, names what you
  changed, and says whether the gap could be luck. It also points out problems and can set up a run with the fix filled in.
- **Explains why, in plain words.** A small AI on your own computer adds its best guess at the reason, marked as a guess, and answers
  your questions about a training. What happened always comes from the measurements, never from the AI.
- **Keeps scores honest.** Rows are split into training, validation and test sets first, and preprocessing is learned from the
  training rows only. The test set is scored once, at the end.
- **Repeats and resumes exactly.** The same settings and seed give the same scores, on the GPU too, and a stopped run that is
  resumed gives the same result as one that was never interrupted.
- **Keeps training when the app is closed.** Each run is its own process. Queued runs start one at a time while the app is open.
- **Records what you did.** Every run keeps its settings, seed, dataset fingerprint, PyTorch version, GPU, measurements and model.
- **Compares models fairly.** Runs that differ only in their seed count as one model. Compare shows the average, how sure it is, and
  whether a gap is more than luck. It warns when models were not scored on the same test.
- **Makes paper figures.** PDF and PNG figures, LaTeX and CSV tables, from one button.
- **Plans papers before anything is trained.** Choose the problem and the models to compare, ready-made or your own. The paper then
  queues the trainings and shows how many are done and how long the rest will take.
- **Keeps track of papers.** A paper works out what is left from your runs: missing seeds, parts of the method nobody has tested,
  figures and text that no longer match the results. It tells you where you were when you come back.
- **Helps with the first draft.** Experiments, Results and Limitations can be drafted from the runs without AI. For the rest, a small
  AI on your own computer can suggest text. Numbers that are not in your results are pointed out. Its claims are yours to check.

The AI is optional. The app starts it when it is needed. It needs [Ollama](https://ollama.com) with a small model: `ollama pull qwen3:4b-instruct` (2.5 GB). Nothing you
write leaves your computer.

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
| `neuralforge/image_data.py`, `series_data.py` | The same for folders of images, and for tables in order of time |
| `neuralforge/recipes/` | Recipes that come with the app: tables, images, time series and puzzles |
| `neuralforge/supervised.py` | What the first three have in common |
| `neuralforge/models/` | The neural networks, one file each |
| `neuralforge/architectures.py`, `try_model.py` | Finds and saves models, and tries one before it is trusted |
| `neuralforge/layers.py`, `designer.py` | Writes a model's code from a list of layers, and asks an AI for that list |
| `neuralforge/project.py`, `project_files/` | Saves a model's code as a project of its own |
| `neuralforge/ncm/`, `puzzles/` | Next-Concept Modeling, the token-by-token baseline, and the puzzles they solve |
| `neuralforge/watch.py`, `pictures.py` | Pictures of a model while it trains, saved as plain data |
| `neuralforge/compare.py` | Seeds, averages, and whether a gap is more than luck |
| `neuralforge/papers.py`, `draft.py`, `assistant.py` | What is left to do, first drafts, and the local AI |
| `neuralforge/figures.py`, `tables.py` | Files for papers |
| `neuralforge/workspace.py`, `worker.py` | Datasets, the queue, and one process per run |
| `neuralforge/history.py`, `hints.py`, `coach.py` | Reading a run's measurements, what needs fixing, and what happened and why |
| `neuralforge/app/` | The window |
| `workspace/` | Your datasets list and runs (not in Git) |

A run's folder holds `run.json` (what was asked), `status.json`, `metrics.jsonl` (everything measured), `watch.jsonl` (the pictures),
`checkpoints/`, and `console.log` if you need to see an error in full. A paper is a folder in `workspace/papers/`.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
```

They train real models in real processes and click through the app, so they take about six minutes.

## Not there yet

Hyperparameter search, language models, and starting from a model that was already trained.

## Built with

- [PyTorch](https://github.com/pytorch/pytorch), [PySide6](https://doc.qt.io/qtforpython-6/),
  [pyqtgraph](https://github.com/pyqtgraph/pyqtgraph) and [Matplotlib](https://github.com/matplotlib/matplotlib).
- [SciencePlots](https://github.com/garrettj403/SciencePlots) (MIT) styles the paper figures.
- [Ollama](https://github.com/ollama/ollama) (MIT) runs the local AI.
- Next-Concept Modeling follows [HazyResearch/ncm](https://github.com/HazyResearch/ncm) (MIT).
- The live pictures borrow ideas, not code, from [TensorFlow Playground](https://github.com/tensorflow/playground) and
  [Distill's Grand Tour](https://distill.pub/2020/grand-tour/).

## License

MIT
