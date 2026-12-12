# NeuralForge

A Windows app for training PyTorch models on your own computer. It runs the training, shows what the model is learning while it
learns, explains it in plain words, and helps you turn the results into a paper.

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

To try it without data of your own, pick the **Puzzles (NCM)** recipe, which makes its own Sudokus, mazes and Sokoban levels.

## What it does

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
| `neuralforge/recipes/` | Recipes that come with the app: tables, and puzzles |
| `neuralforge/ncm/`, `puzzles/` | Next-Concept Modeling, the token-by-token baseline, and the puzzles they solve |
| `neuralforge/watch.py`, `pictures.py` | Pictures of a model while it trains, saved as plain data |
| `neuralforge/compare.py` | Seeds, averages, and whether a gap is more than luck |
| `neuralforge/papers.py`, `draft.py`, `assistant.py` | What is left to do, first drafts, and the local AI |
| `neuralforge/figures.py`, `tables.py` | Files for papers |
| `neuralforge/workspace.py`, `worker.py` | Datasets, the queue, and one process per run |
| `neuralforge/history.py`, `hints.py`, `coach.py` | Reading a run's measurements, what needs fixing, and what happened and why |
| `neuralforge/app/` | The window |
| `workspace/` | Your datasets list and runs (not in Git) |
| `legacy/` | The earlier web version, kept for reference. Nothing uses it. |

A run's folder holds `run.json` (what was asked), `status.json`, `metrics.jsonl` (everything measured), `watch.jsonl` (the pictures),
`checkpoints/`, and `console.log` if you need to see an error in full. A paper is a folder in `workspace/papers/`.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
```

They train real models in real processes and click through the app, so they take about two minutes.

## Not there yet

Hyperparameter search, and recipes for images and language models.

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
