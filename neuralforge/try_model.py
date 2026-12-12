"""Runs a model once on made-up data, in a process of its own: python -m neuralforge.try_model <file> <kind>

Someone else's code may be wrong, slow or never finish, and none of that may reach the app.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .recipe import PROJECT

PATIENCE = 90  # seconds
OUTPUTS = 4
EXAMPLES = 3


@dataclass(frozen=True)
class Trial:
    problem: str = ""
    warnings: list[str] = field(default_factory=list)
    parameters: int = 0
    layers: list[list[str]] = field(default_factory=list)  # name, what it is, the shape it gives, its parameters


def try_model(path: Path, kind: str) -> Trial:
    """Takes a few seconds. Never raises because of what is in the file."""
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    python = Path(sys.executable)
    python = python.with_name("python.exe") if python.name.lower() == "pythonw.exe" else python
    try:
        done = subprocess.run([str(python), "-m", "neuralforge.try_model", str(path), kind], cwd=PROJECT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=PATIENCE, creationflags=flags, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return Trial(f"The model didn't answer within {PATIENCE} seconds.")
    answer = [line for line in done.stdout.splitlines() if line.startswith("{")]
    return Trial(**json.loads(answer[-1])) if answer else Trial(f"The model stopped without an answer. {done.stderr[-300:]}")


def _try(path: Path, kind: str) -> Trial:
    import torch
    from torch import nn

    from . import architectures
    from .layers import EXAMPLE

    shape = EXAMPLE[kind]
    torch.manual_seed(0)
    model = architectures.construct(architectures.read(path), kind, shape, OUTPUTS, {})
    rows: list[list[str]] = []

    def note(name: str, module: nn.Module):
        def hook(_, __, out):
            out = out[0] if isinstance(out, tuple) else out
            size = " × ".join(map(str, out.shape[1:])) if isinstance(out, torch.Tensor) else ""
            rows.append([name, type(module).__name__, size, f"{sum(p.numel() for p in module.parameters()):,}"])
        return hook

    whole = (nn.RNNBase, nn.TransformerEncoderLayer, nn.MultiheadAttention)
    inside = [f"{name}." for name, m in model.named_modules() if isinstance(m, whole)]
    hooks = [m.register_forward_hook(note(name, m)) for name, m in model.named_modules()
             if name and (isinstance(m, whole) or not any(m.children())) and not any(name.startswith(i) for i in inside)]
    out = model(torch.randn(EXAMPLES, *shape))
    for hook in hooks:
        hook.remove()

    if not isinstance(out, torch.Tensor):
        return Trial(f"forward() should return one tensor, but it returned {type(out).__name__}.")
    if tuple(out.shape) != (EXAMPLES, OUTPUTS):
        return Trial(f"For {EXAMPLES} examples and {OUTPUTS} outputs the answer should have the shape ({EXAMPLES}, {OUTPUTS}), but it is {tuple(out.shape)}. "
                     "The last layer should give `outputs` numbers per example.")
    warnings = []
    if (out >= 0).all() and torch.allclose(out.sum(1), torch.ones(EXAMPLES), atol=1e-4):
        warnings.append("It ends with a softmax. The training already does that, and twice makes it learn slowly. Remove it.")
    if not out.requires_grad:
        return Trial("It has nothing to learn: the answer doesn't depend on any weights.")
    out.square().sum().backward()
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    if unused:
        warnings.append(f"These weights don't affect the answer, so they will never learn: {', '.join(unused[:4])}{' and more' if len(unused) > 4 else ''}.")
    return Trial(parameters=sum(p.numel() for p in model.parameters()), layers=rows, warnings=warnings)


def _where(e: Exception, path: Path) -> str:
    """The line of the user's own file that went wrong, if it was one."""
    lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).name == path.name]
    return f"Line {lines[-1]}: " if lines else ""


def main(path: Path, kind: str) -> None:
    try:
        trial = _try(path, kind)
    except Exception as e:  # whatever is wrong with it, the user should read it
        trial = Trial(f"{_where(e, path)}{str(e) or type(e).__name__}".strip())
    print(json.dumps(vars(trial)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
