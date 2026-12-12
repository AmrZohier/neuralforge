"""Writes the PyTorch code of a model from a list of layers, so nobody has to know PyTorch to design one.

A layer is a dictionary such as {"layer": "conv", "filters": 64}. What passes between layers is one of three forms: an
image (channels, height, width), a sequence of steps (steps, features), or plain numbers. Each layer works on some of the
forms, and a few turn one form into another.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

IMAGE, STEPS, FLAT = "image", "steps", "flat"
START = {"table": FLAT, "images": IMAGE, "series": STEPS}
EXAMPLE = {"table": (12,), "images": (3, 64, 64), "series": (24, 6)}  # shapes to show and to try a model with
NAMED = {"table": ("features",), "images": ("channels", "height", "width"), "series": ("steps", "features")}
ACTIVATIONS = {"relu": "nn.ReLU()", "gelu": "nn.GELU()", "tanh": "nn.Tanh()", "none": ""}


@dataclass(frozen=True)
class Choice:
    """Something to set about a layer."""

    name: str
    default: int | float | str
    options: tuple = ()  # for words; numbers have low and high
    low: float = 0
    high: float = 0


@dataclass(frozen=True)
class Kind:
    title: str
    about: str
    works_on: tuple[str, ...]
    choices: tuple[Choice, ...] = ()
    gives: str = ""  # the form afterwards, when it changes


ACTIVATION = Choice("activation", "relu", tuple(ACTIVATIONS))
KINDS: dict[str, Kind] = {
    "conv": Kind("Convolution", "Slides small filters along the image or the steps, looking for patterns.", (IMAGE, STEPS),
                 (Choice("filters", 32, low=1, high=4096), Choice("kernel", 3, low=1, high=31), ACTIVATION)),
    "pool": Kind("Pooling", "Keeps the strongest signal of every two neighbours, which halves the size.", (IMAGE, STEPS)),
    "residual": Kind("Residual block", "Two layers with a shortcut around them. Makes deep networks easy to train.", (IMAGE, STEPS, FLAT)),
    "dense": Kind("Dense", "Every number is combined with every other one. On steps, each step is handled alone.", (FLAT, STEPS),
                  (Choice("units", 128, low=1, high=16384), ACTIVATION)),
    "lstm": Kind("LSTM", "Reads the steps in order and remembers what matters.", (STEPS,),
                 (Choice("units", 128, low=1, high=4096), Choice("layers", 1, low=1, high=8), Choice("reads", "forwards", ("forwards", "both ways")))),
    "gru": Kind("GRU", "A simpler and faster LSTM.", (STEPS,),
                (Choice("units", 128, low=1, high=4096), Choice("layers", 1, low=1, high=8), Choice("reads", "forwards", ("forwards", "both ways")))),
    "attention": Kind("Attention", "A transformer block: every step looks at all the others.", (STEPS,),
                      (Choice("width", 64, low=2, high=2048), Choice("heads", 4, low=1, high=32))),
    "positions": Kind("Position markers", "Tells attention where in the sequence each step is.", (STEPS,)),
    "norm": Kind("Normalisation", "Keeps the numbers in a steady range, so training is faster and calmer.", (IMAGE, STEPS, FLAT)),
    "dropout": Kind("Dropout", "Switches off a share of the numbers at random while training. Defends against overfitting.", (IMAGE, STEPS, FLAT),
                    (Choice("share", 0.2, low=0.0, high=0.95),)),
    "patches": Kind("Cut into patches", "Turns an image into a sequence of small squares, for attention or an LSTM to read.", (IMAGE,),
                    (Choice("size", 8, low=1, high=128), Choice("width", 64, low=1, high=2048)), gives=STEPS),
    "average": Kind("Average", "The average over the whole image or all steps. Leaves one number per filter.", (IMAGE, STEPS), gives=FLAT),
    "last": Kind("Last step", "Keeps only what is known after the last step.", (STEPS,), gives=FLAT),
    "flatten": Kind("Flatten", "Puts all numbers in one long row. Keeps where things are, and needs many more parameters.", (IMAGE, STEPS), gives=FLAT),
}

HELPERS = {
    "Residual": '''class Residual(nn.Module):
    """Adds what its layers find to what they received."""

    def __init__(self, *layers: nn.Module):
        super().__init__()
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.layers(x)
''',
    "Positions": '''class Positions(nn.Module):
    """Adds a learned marker to every step, because attention has no sense of order."""

    def __init__(self, steps: int, width: int):
        super().__init__()
        self.marks = nn.Parameter(0.02 * torch.randn(1, steps, width))

    def forward(self, x):
        return x + self.marks
''',
}
READY_MADE = {  # somewhere to start from, for each kind of data
    "table": ("dense", "dropout", "dense"),
    "images": ("conv", "norm", "pool", {"layer": "conv", "filters": 64}, "norm", "pool", "average", "dropout"),
    "series": ("lstm", "last", "dropout"),
}


@dataclass(frozen=True)
class Size:
    """One side of the data: how the code says it, and how much it is in the example."""

    code: str
    example: int
    halved: int = 1  # by how much it has been divided since `code`

    @classmethod
    def of(cls, value: int) -> "Size":
        return cls(str(value), value)

    def divided(self, by: int) -> "Size":
        return replace(self, example=self.example // by, halved=self.halved * by)

    def __str__(self) -> str:
        return self.code if self.halved == 1 else f"{self.code} // {self.halved}"


@dataclass
class _Writer:
    """The code so far, and the form and size of the data at this point."""

    form: str
    sizes: list[Size]
    sideways: bool = False  # steps are (batch, features, steps) at the moment, which is how convolutions want them
    helpers: set[str] = field(default_factory=set)
    blocks: list[tuple[str, list[str]]] = field(default_factory=list)  # (attribute, its modules)
    forward: list[str] = field(default_factory=list)
    open: bool = False  # the last block can take more modules
    shares: list[str] = field(default_factory=list)

    # ---- sizes by what they mean
    @property
    def width(self) -> Size:
        """How many numbers there are at each place: channels, or features."""
        return self.sizes[0] if self.form == IMAGE else self.sizes[-1]

    @width.setter
    def width(self, value: Size) -> None:
        self.sizes[0 if self.form == IMAGE else -1] = value

    # ---- writing
    def add(self, *modules: str) -> None:
        """Modules that simply follow each other end up in one nn.Sequential."""
        if not self.open:
            name = self._name({IMAGE: "convolutions", STEPS: "steps", FLAT: "dense"}[self.form])
            self.blocks.append((name, []))
            self.forward.append(f"x = self.{name}(x)  # {self._shape()}")
            self.open = True
        self.blocks[-1][1].extend(m for m in modules if m)

    def own_line(self, name: str, module: str, line: str) -> None:
        """A module that can't go in a Sequential, with its own line in forward()."""
        name = self._name(name)
        self.blocks.append((name, [module]))
        self.forward.append(line.format(name=name))
        self.open = False

    def line(self, code: str) -> None:
        self.forward.append(code)
        self.open = False

    def turn(self, sideways: bool) -> None:
        if self.form == STEPS and self.sideways != sideways:
            self.sideways = sideways
            self.line("x = x.transpose(1, 2)" + ("  # convolutions want (batch, features, steps)" if sideways else ""))

    def describe_last(self) -> None:
        """The comment after a line says what its result looks like."""
        self.forward[-1] = f"{self.forward[-1].split('  # ')[0]}  # {self._shape()}"

    def _shape(self) -> str:
        sizes = list(reversed(self.sizes)) if self.sideways else self.sizes
        return f"({', '.join(['batch', *map(str, sizes)])})"

    def _name(self, wanted: str) -> str:
        taken = {name for name, _ in self.blocks}
        return wanted if wanted not in taken else next(n for i in range(2, 99) if (n := f"{wanted}{i}") not in taken)


def clean(layers: list[dict]) -> list[dict]:
    """The same layers with every choice filled in and within its limits. What isn't known is dropped."""
    found = []
    for layer in layers:
        layer = {"layer": layer} if isinstance(layer, str) else layer
        kind = KINDS.get(layer.get("layer"))
        if kind:
            found.append({"layer": layer["layer"]} | {c.name: _within(c, layer.get(c.name, c.default)) for c in kind.choices})
    return found


def _within(c: Choice, value):
    if c.options:
        return value if value in c.options else c.default
    try:
        return type(c.default)(min(max(float(value), c.low), c.high))
    except (TypeError, ValueError):
        return c.default


@dataclass(frozen=True)
class Result:
    code: str
    shapes: list[str]  # after every layer, in the example
    problem: str = ""  # why the layers can't work, or ""
    at: int = -1  # which layer the problem is in


def forms(kind: str, layers: list[dict]) -> list[str]:
    """The form the data has before each layer, and after the last."""
    found = [START[kind]]
    for layer in layers:
        found.append(KINDS[layer["layer"]].gives or found[-1])
    return found


def write(title: str, about: str, kind: str, layers: list[dict]) -> Result:
    """The code of a model for this kind of data."""
    layers = clean(layers)
    w = _Writer(START[kind], [Size(name, size) for name, size in zip(NAMED[kind], EXAMPLE[kind])])
    same_share = len({layer["share"] for layer in layers if layer["layer"] == "dropout"}) == 1
    shapes: list[str] = []
    for i, layer in enumerate(layers):
        known = KINDS[layer["layer"]]
        if w.form not in known.works_on:
            return Result("", shapes, _wrong_form(known, w.form), i)
        try:
            _write_layer(w, layer, "dropout" if same_share else "")
        except ValueError as e:
            return Result("", shapes, str(e), i)
        shapes.append(" × ".join(f"{s.example:,}" for s in w.sizes))
    _finish(w)
    return Result(_file(title, about, kind, w, next((layer["share"] for layer in layers if layer["layer"] == "dropout"), None) if same_share else None), shapes)


def _wrong_form(kind: Kind, form: str) -> str:
    now = {IMAGE: "an image", STEPS: "a sequence of steps", FLAT: "plain numbers"}
    fix = {FLAT: "Remove the layer before it that flattens or averages.", IMAGE: "Add Average, Flatten or Cut into patches before it.",
           STEPS: "Add Last step, Average or Flatten before it."}
    return f"{kind.title} works on {' or '.join(now[f] for f in kind.works_on)}, but here the data is {now[form]}. {fix[form]}"


def _write_layer(w: _Writer, layer: dict, share: str) -> None:
    match layer["layer"]:
        case "conv":
            w.turn(sideways=True)
            two = "2d" if w.form == IMAGE else "1d"
            padding = layer["kernel"] // 2 if layer["kernel"] % 2 else '"same"'
            w.add(f"nn.Conv{two}({w.width}, {layer['filters']}, kernel_size={layer['kernel']}, padding={padding})", ACTIVATIONS[layer["activation"]])
            w.width = Size.of(layer["filters"])
        case "pool":
            small = w.sizes[1:] if w.form == IMAGE else w.sizes[:1]
            if min(s.example for s in small) < 2:
                raise ValueError("There is nothing left to halve. Remove a pooling layer.")
            w.turn(sideways=True)
            w.add("nn.MaxPool2d(2)" if w.form == IMAGE else "nn.MaxPool1d(2)")
            w.sizes = [w.sizes[0], *(s.divided(2) for s in w.sizes[1:])] if w.form == IMAGE else [w.sizes[0].divided(2), w.sizes[1]]
        case "residual":
            w.helpers.add("Residual")
            width = w.width
            if w.form == FLAT:
                w.add(f"Residual(nn.LayerNorm({width}), nn.Linear({width}, {width}), nn.GELU(), nn.Linear({width}, {width}))")
            else:
                w.turn(sideways=True)
                two = "2d" if w.form == IMAGE else "1d"
                conv = f"nn.Conv{two}({width}, {width}, kernel_size=3, padding=1)"
                w.add(f"Residual({conv}, nn.BatchNorm{two}({width}), nn.ReLU(), {conv}, nn.BatchNorm{two}({width}))", "nn.ReLU()")
        case "dense":
            w.turn(sideways=False)
            w.add(f"nn.Linear({w.width}, {layer['units']})", ACTIVATIONS[layer["activation"]])
            w.width = Size.of(layer["units"])
        case "lstm" | "gru" as name:
            w.turn(sideways=False)
            both = layer["reads"] == "both ways"
            extra = (f", num_layers={layer['layers']}" if layer["layers"] > 1 else "") + (", bidirectional=True" if both else "")
            module = f"nn.{name.upper()}({w.width}, {layer['units']}{extra}, batch_first=True)"
            w.width = Size.of(layer["units"] * (2 if both else 1))
            w.own_line(name, module, "x, _ = self.{name}(x)")
        case "attention":
            if layer["width"] % layer["heads"]:
                raise ValueError(f"The width ({layer['width']}) must be divisible by the number of heads ({layer['heads']}).")
            w.turn(sideways=False)
            if str(w.width) != str(layer["width"]):
                w.add(f"nn.Linear({w.width}, {layer['width']})")
            w.width = Size.of(layer["width"])
            w.add(f"nn.TransformerEncoderLayer({layer['width']}, nhead={layer['heads']}, dim_feedforward={4 * layer['width']}, activation=\"gelu\", batch_first=True, norm_first=True)")
        case "positions":
            w.helpers.add("Positions")
            w.turn(sideways=False)
            w.add(f"Positions({w.sizes[0]}, {w.width})")
        case "norm":
            w.add(f"nn.BatchNorm2d({w.width})" if w.form == IMAGE else f"nn.BatchNorm1d({w.width})" if w.sideways else f"nn.LayerNorm({w.width})")
        case "dropout":
            w.add(f"nn.Dropout({share or format(layer['share'], 'g')})")
        case "patches":
            size, (_, height, width) = layer["size"], w.sizes
            if size > min(height.example, width.example):
                raise ValueError("The patches are bigger than the image.")
            module = f"nn.Conv2d({w.width}, {layer['width']}, kernel_size={size}, stride={size})"
            tall, wide = height.divided(size), width.divided(size)
            w.form, w.sizes = STEPS, [Size(f"({tall}) * ({wide})", tall.example * wide.example), Size.of(layer["width"])]
            w.own_line("cut", module, "x = self.{name}(x).flatten(2).transpose(1, 2)")
        case "average":
            dims = "(2, 3)" if w.form == IMAGE else "2" if w.sideways else "1"
            w.sizes, w.form, w.sideways = [w.width], FLAT, False
            w.line(f"x = x.mean(dim={dims})")
        case "last":
            w.line("x = x[:, :, -1]" if w.sideways else "x = x[:, -1]")
            w.sizes, w.form, w.sideways = [w.width], FLAT, False
        case "flatten":
            w.turn(sideways=False)
            total = 1
            for s in w.sizes:
                total *= s.example
            code = " * ".join(f"({s})" if s.halved > 1 else str(s) for s in w.sizes)
            w.sizes, w.form = [Size(code, total)], FLAT
            w.line("x = x.flatten(1)")
    w.describe_last()


def _finish(w: _Writer) -> None:
    """One answer per example, whatever came before."""
    if w.form != FLAT:
        _write_layer(w, {"layer": "average"}, "")
    w.blocks.append(("answer", [f"nn.Linear({w.width}, outputs)"]))


def _file(title: str, about: str, kind: str, w: _Writer, share: float | None) -> str:
    init = []
    body = "\n".join(", ".join(modules) for _, modules in w.blocks)
    names = [n if re.search(rf"\b{n}\b", body) else "_" for n in NAMED[kind]]
    if kind == "table":
        init.append("features, = inputs")
    else:
        init.append(f"{', '.join(names)} = inputs")
    for name, modules in w.blocks:
        if len(modules) == 1:
            init.append(f"self.{name} = {modules[0]}")
        else:
            init += [f"self.{name} = nn.Sequential(", *(f"    {m}," for m in modules), ")"]
    indent = " " * 8
    arguments = f"self, inputs: tuple[{', '.join(['int'] * len(EXAMPLE[kind]))}], outputs: int" + (f", dropout: float = {share:g}" if share is not None else "")
    explained = "\n\n    dropout: Switches off this share of units at random while training. Defends against overfitting." if share is not None else ""
    helpers = "".join(f"{HELPERS[h]}\n\n" for h in HELPERS if h in w.helpers)
    imports = "import torch\nfrom torch import nn" if "Positions" in w.helpers else "from torch import nn"
    about = " ".join(about.split()).replace('"""', "'''") or f"{title}, made from layers in NeuralForge."
    return (f'{imports}\n\n\n{helpers}class {class_name(title)}(nn.Module):\n    """{about}{explained}{chr(10) + "    " if explained else ""}"""\n\n'
            f"    def __init__({arguments}):\n{indent}super().__init__()\n" + "".join(f"{indent}{line}\n" for line in init)
            + "\n    def forward(self, x):\n" + "".join(f"{indent}{line}\n" for line in w.forward) + f"{indent}return self.answer(x)\n")


def class_name(title: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", title)
    name = "".join(w[0].upper() + w[1:] for w in words)
    return name if name and not name[0].isdigit() and name not in HELPERS else f"Model{name}"
