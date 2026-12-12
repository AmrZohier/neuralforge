"""The process that trains one run: python -m neuralforge.worker <run folder>"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

import psutil

from .files import read_json, write_json


def main(folder: Path) -> int:
    me = {"pid": os.getpid(), "pid_started": psutil.Process().create_time()}

    def status(state: str, **fields) -> None:
        write_json(folder / "status.json", {"state": state, "updated": time.time(), **me, **fields})

    status("starting")
    # Imported late: PyTorch takes seconds to load, and the app should see "starting" at once.
    import torch

    from .recipe import load_recipes
    from .trainer import Diverged, Run, Stopped, train

    info = read_json(folder / "run.json")
    try:
        recipes, problems = load_recipes()
        if info["recipe"] not in recipes:
            raise ValueError(f"No recipe called {info['recipe']!r}. " + " ".join(problems))
        recipe = recipes[info["recipe"]]()
        settings = recipe.Settings.from_dict(info["settings"])
        run = Run(folder, settings, info["datasets"])
        write_json(folder / "environment.json", {
            "python": sys.version.split()[0], "torch": torch.__version__, "device": str(run.device),
            "gpu": torch.cuda.get_device_name() if run.device.type == "cuda" else None})
        status("running")
        final = train(recipe, run)
    except Stopped:
        status("stopped")
        return 0
    except Diverged as e:
        status("failed", error=str(e), diverged=True)
        return 1
    except Exception as e:
        traceback.print_exc()
        status("failed", error=_readable(e))
        return 1
    status("finished", final=final)
    return 0


def _readable(e: Exception) -> str:
    if "out of memory" in str(e).lower():
        return "The GPU ran out of memory. Try a smaller batch size or a smaller model."
    return str(e) if isinstance(e, (ValueError, FileNotFoundError)) and str(e) else f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    code = main(Path(sys.argv[1]))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # on Windows, PyTorch crashes while closing if it trained an LSTM with dropout on the GPU
