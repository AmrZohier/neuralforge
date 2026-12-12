"""Quick checks that need no data: python -m pytest"""
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from models import make_model

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.json"))
SHAPE = {{SHAPE}}  # {{SHAPE_NAMES}}
CLASSES = 3


@pytest.fixture(params=CONFIGS, ids=lambda path: path.stem)
def model(request):
    torch.manual_seed(0)
    return make_model(json.loads(request.param.read_text(encoding="utf-8"))["model"], SHAPE, CLASSES)


def test_it_gives_one_number_per_class(model):
    assert model(torch.randn(5, *SHAPE)).shape == (5, CLASSES)


def test_every_weight_learns(model):
    model(torch.randn(8, *SHAPE)).square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_it_can_learn_a_few_examples_by_heart(model):
    x, y = torch.randn(12, *SHAPE), torch.arange(12) % CLASSES
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = F.cross_entropy(model(x), y).item()
    for _ in range(60):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    assert loss.item() < first / 2
