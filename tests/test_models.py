"""Adding models: reading files, stacking layers, and trying a model before it is trusted."""
import pytest
import torch

from neuralforge import architectures, layers
from neuralforge.recipe import load_recipes
from neuralforge.try_model import try_model

FROM_ELSEWHERE = """import torch.nn as nn

class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        return x + self.conv(x).relu()

class Net(nn.Module):
    def __init__(self, in_channels, num_classes=10, width=8):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(in_channels, width, 3), Block(width))
        self.out = nn.Linear({inputs}, num_classes)

    def forward(self, x):
        return self.out(self.body(x).mean((2, 3)))
"""


@pytest.fixture
def my_models(tmp_path, monkeypatch):
    monkeypatch.setattr(architectures, "OWN", tmp_path / "my_models")
    return tmp_path / "my_models"


def test_every_built_in_model_answers_for_every_kind_of_data_it_reads():
    found, problems = architectures.find((architectures.BUILT_IN,))
    assert not problems and {"mlp", "cnn", "resnet", "vit", "lstm", "gru", "tcn", "transformer"} <= set(found)
    for model in found.values():
        assert model.about and all(p.help for p in model.parameters)
        for kind in model.reads:
            shape = layers.EXAMPLE[kind]
            assert architectures.construct(model, kind, shape, 5, {})(torch.randn(3, *shape)).shape == (3, 5)


def test_code_from_elsewhere_becomes_a_model_with_settings(my_models):
    model = architectures.save(FROM_ELSEWHERE.format(inputs="width"), "My net", ("images",))
    assert (model.class_name, model.title, model.reads) == ("Net", "My net", ("images",))
    assert [p.name for p in model.parameters] == ["width"]
    assert try_model(model.path, "images").problem == ""
    recipe = load_recipes()[0]["images"]
    assert recipe.Settings.from_dict({"model": "my_net"}).to_dict()["my_net_width"] == 8
    assert "my_net_width" not in recipe.Settings().to_dict()  # so adding it changed nothing about other models
    assert architectures.save(model.code, "My net", ("images",)).id == "my_net_2"
    assert "NAME" not in architectures.without_marks(model.code)


def test_mistakes_are_explained(my_models, tmp_path):
    path = tmp_path / "net.py"
    path.write_text(FROM_ELSEWHERE.format(inputs="99"))
    assert try_model(path, "images").problem.startswith("Line 18: ")
    for code, words in (("def f(:", "isn't valid Python"), ("x = 1", "no model in this code"),
                        ("from torch import nn\nclass N(nn.Module):\n    def __init__(self, inputs, mystery): pass", "Give it a default")):
        with pytest.raises(ValueError, match=words):
            architectures.save(code, "Broken", ("images",))
    assert not my_models.exists()


@pytest.mark.parametrize("kind, stack", [("images", ["conv", "residual", "pool", "flatten", "dense"]), ("images", ["patches", "positions", "attention"]),
                                         ("series", ["conv", "norm", "pool", "gru", "last"]), ("table", ["dense", "residual"]), ("table", [])])
def test_a_stack_of_layers_becomes_code_that_runs(kind, stack, tmp_path):
    result = layers.write("A stack", "Made in a test.", kind, layers.clean(stack))
    assert not result.problem and len(result.shapes) == len(stack)
    path = tmp_path / "stack.py"
    path.write_text(result.code)
    trial = try_model(path, kind)
    assert not trial.problem and trial.parameters > 0


def test_layers_that_do_not_fit_say_where_and_why():
    result = layers.write("A stack", "", "images", layers.clean(["conv", "lstm"]))
    assert result.at == 1 and "LSTM works on a sequence of steps" in result.problem
