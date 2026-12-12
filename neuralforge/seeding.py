"""Every source of randomness in one place, so runs repeat and resume exactly."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # has to be set before the GPU is first used


def same_answer_every_time() -> None:
    """The GPU's fastest routines add numbers up in a different order each time, and training blows those tiny differences
    up into different scores. This picks the repeatable ones. An operation that has none still runs, with a warning in
    the run's console.log."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)  # the attention routine that is not repeatable
    torch.utils.deterministic.fill_uninitialized_memory = False  # only costs time: nothing here reads memory before writing it


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def random_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_random(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
