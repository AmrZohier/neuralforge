"""Turns a wish such as "a small LSTM with attention" into layers, with the small AI on this computer. Also words the request
for people who would rather ask another AI for code."""
from __future__ import annotations

import json

from . import assistant
from .architectures import KINDS as DATA, SHAPES
from .layers import FLAT, IMAGE, KINDS, READY_MADE, START, STEPS, clean, write

FORMS = {IMAGE: "image", STEPS: "steps", FLAT: "numbers"}
FIRST = "_layer"  # Ollama writes the keys of an object in alphabetical order, and the AI has to choose the layer before its sizes
SMALLEST = {"table": 2, "images": 4, "series": 2}  # layers; fewer is hardly a design
RULES = """You design small neural networks for a research app. You answer with a list of layers, in the order the data passes through them.
Do what the person asks. If they name a kind of network, use its layers: an LSTM needs the lstm layer, a CNN needs conv and pool, a transformer needs positions and then attention.
Keep it modest: 3 to 12 layers, trained on one ordinary graphics card. Never add the final layer that gives the answer, the app adds it.
The name is two to four ordinary words."""


def design(kind: str, wish: str, *, gpu_busy: bool = False) -> tuple[str, list[dict]]:
    """A name and the layers. Raises assistant.Unavailable when there is no AI, and ValueError when its answer can't be built."""
    model = assistant.find_model()
    task = _task(kind, wish)
    problem = ""
    for _ in range(3):
        answer = "".join(assistant.chat(model, RULES, task, words=700, gpu_busy=gpu_busy, shape=_shape(kind)))
        try:
            found = json.loads(answer)
        except json.JSONDecodeError:
            problem = "The answer was cut off. Use fewer layers."
        else:
            layers = clean([{"layer": x.pop(FIRST), **x} for x in found["layers"]])
            problem = write(found["name"], "", kind, layers).problem or ("" if len(layers) >= SMALLEST[kind] else "That is too little. Use more layers.")
            if not problem:
                return found["name"].strip(), layers
        task = f"{_task(kind, wish)}\n\nYour last answer was:\n{answer}\n\nIt can't be built: {problem}\nCorrect that."
    raise ValueError(f"The AI's design can't be built: {problem} Describe it differently, or choose the layers yourself.")


def _task(kind: str, wish: str) -> str:
    rows = []
    for name, k in KINDS.items():
        if reachable(kind, name):
            choices = ", ".join(f"{c.name}: {' or '.join(c.options)}" if c.options else f"{c.name} (usually {c.default})" for c in k.choices)
            rows.append(f"- {name}: {k.about} Needs {' or '.join(FORMS[f] for f in k.works_on)}." + (f" Gives {FORMS[k.gives]}." if k.gives else "")
                        + (f" Choices: {choices}." if choices else ""))
    example = json.dumps([{FIRST: x.pop("layer"), **x} for x in clean(READY_MADE[kind])])
    return (f"The data: {DATA[kind].lower()}. The first layer receives {FORMS[START[kind]]}, with the shape {SHAPES[kind]}.\n\nThe layers you can use:\n" + "\n".join(rows)
            + f"\n\nAn example that works: {example}\n\nThe person asks for: {wish.strip()}")


def reachable(kind: str, layer: str) -> bool:
    """Whether a layer can ever be used with this kind of data."""
    forms = {START[kind]}
    for k in KINDS.values():
        if k.gives and forms & set(k.works_on):
            forms.add(k.gives)
    return bool(forms & set(KINDS[layer].works_on))


def _shape(kind: str) -> dict:
    """The JSON schema of an answer. Ollama makes sure the model keeps to it."""
    kinds = []
    for name, k in KINDS.items():
        if not reachable(kind, name):
            continue
        choices = {c.name: {"enum": list(c.options)} if c.options else {"type": "integer" if isinstance(c.default, int) else "number"} for c in k.choices}
        kinds.append({"type": "object", "properties": {FIRST: {"const": name}} | choices, "required": [FIRST, *choices]})
    return {"type": "object", "required": ["layers", "name"], "properties": {
        "layers": {"type": "array", "minItems": SMALLEST[kind], "maxItems": 16, "items": {"anyOf": kinds}}, "name": {"type": "string", "maxLength": 40}}}


def request_for_another_ai(kind: str, wish: str) -> str:
    """Something to paste into ChatGPT, Claude or another assistant. Its answer can be pasted straight back."""
    shape = SHAPES[kind]
    return f"""Write a PyTorch model in one Python file.

What I want: {wish.strip() or "(describe the model here)"}

Rules for the file:
- One main class that inherits from torch.nn.Module. Helper classes in the same file are fine.
- Its constructor starts with: def __init__(self, inputs, outputs, ...). `inputs` is the shape of one example as a tuple, here {shape}. `outputs` is how many numbers the model must answer with.
- Every other argument needs a default that is a number, True/False or a string, such as hidden_size: int = 128. Each becomes a setting in my training app.
- forward(self, x) takes a batch of shape (batch, {shape.strip('(),')}) and returns a tensor of shape (batch, outputs).
- No softmax or sigmoid at the end. The training adds it.
- Work out every size from `inputs`. Don't assume an image size, a sequence length or a number of columns.
- Import only torch and the standard library. No training code, no data loading, no example at the bottom.
- The class has a docstring: one or two sentences on how it works, an empty line, and then one line for each setting, such as "hidden_size: What it does.".

Answer with the Python code only."""
