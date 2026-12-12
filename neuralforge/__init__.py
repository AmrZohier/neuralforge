"""NeuralForge: a native Windows station for training and comparing models.

Write a Recipe (data, model, loss); the station does the training loop, checkpoints,
resume, seeds, live charts and hints. See README.md for a complete example.
"""
from .recipe import Model, Recipe, Settings, Stage, setting

__version__ = "0.2.0"
__all__ = ["Model", "Recipe", "Settings", "Stage", "setting"]
