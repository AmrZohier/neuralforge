"""Say what is in an image."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
import torch

from neuralforge import Settings, setting
from neuralforge.architectures import ready_made
from neuralforge.files import replace, sha256
from neuralforge.image_data import ImageSet, prepare_images
from neuralforge.network import ImageInputs
from neuralforge.pictures import gallery
from neuralforge.supervised import Examples, Supervised, settings_class

WATCHED, SHOWN_AT_THE_END = 8, 16


@dataclass
class ImageSettings(Settings):
    batch_size: int = setting(64, "How many images the model looks at before each small correction. Bigger batches run faster and use more of the GPU's memory.",
                              group="Training", low=1, high=100_000)
    dataset: str = setting("", "The folder of images to learn from. Every subfolder is one class.", label="Images", group="Data", kind="images", main=True)
    image_size: int = setting(64, "Every image is cropped to a square and scaled to this many pixels. Bigger shows more detail and trains more slowly.",
                              group="Data", low=8, high=512, main=True)
    colour: str = setting("auto", "Auto keeps colour when the images have any.", group="Data", choices=("auto", "colour", "grey"))
    val_fraction: float = setting(0.15, "Share of images used to check progress after every epoch. The model never learns from them.", label="Validation share",
                                  group="Data", low=0.01, high=0.45)
    test_fraction: float = setting(0.15, "Share of images locked away until the very end, for the score to report. Not used when the folder has its own test images.",
                                   label="Test share", group="Data", low=0.01, high=0.45)
    split_seed: int = setting(0, "Fixes which images go where. Keep it the same when comparing models, so they all face the same test.", group="Data",
                              low=0, high=2**31 - 1)
    mirror: bool = setting(False, "Shows half of the images mirrored while training, so the model sees more variety. Leave it off when left and right matter, as in text.",
                           label="Mirror at random", group="Training", without=False)
    shift: int = setting(0, "Moves the images by up to this many pixels while training, so the model doesn't depend on exact positions.", label="Shift at random",
                         group="Training", low=0, high=64, without=0)
    class_weights: bool = setting(False, "Makes mistakes on rare classes cost more. Useful when some classes have far fewer images.", group="Training")


class ImageRecipe(Supervised):
    name = "images"
    title = "Images"
    about = "Say which class an image belongs to, from a folder with one subfolder for each class."
    kind = "images"
    Settings = settings_class(ImageSettings, "images", "cnn")
    models = ready_made("images", "cnn")

    def examples(self, run):
        s, folder = run.settings, run.dataset(run.settings.dataset)
        self.images = found = _prepared(run, folder)
        preprocessing = {"classes": found.classes, "shape": found.shape, "mean": found.mean, "scale": found.scale,
                         "images": {name: len(part[1]) for name, part in (("train", found.train), ("validation", found.val), ("test", found.test))}}
        return Examples(found.train, found.val, found.test, found.classes, partial(ImageInputs, found.shape, found.mean, found.scale, s.mirror, s.shift),
                        preprocessing, found.notes)

    def pictures(self, sample):
        return [self._gallery("What it says about a few images", tuple(t[:WATCHED] for t in sample))]

    def final_pictures(self):
        out = self.predict(self.test).softmax(1)
        sure, said = out.max(1)
        wrong = (said != self.test[1]).nonzero()[:, 0]
        worst = wrong[sure[wrong].argsort(descending=True)][:SHOWN_AT_THE_END]
        return [self._gallery("The mistakes it was most sure about", tuple(t[worst] for t in self.test))] if len(worst) else []

    def _gallery(self, title, part):
        out = self.predict(part).softmax(1)
        sure, said = (t.tolist() for t in out.max(1))
        right = sum(a == b for a, b in zip(said, part[1].tolist()))
        return gallery(title, part[0], [f"{self.classes[c]} {p:.0%}" for c, p in zip(said, sure)], [self.classes[c] for c in part[1].tolist()],
                       [a == b for a, b in zip(said, part[1].tolist())], says=f"{right} of {len(said)} are right." if right else "",
                       about="Under each image is what the model says, and how sure it is. Where it is wrong, the real class is below that.")


def _prepared(run, folder) -> ImageSet:
    """Reading thousands of images takes a while, so what comes out is kept for the next run."""
    s = run.settings
    path = run.cache(f"images-{sha256(folder)[:16]}-{s.image_size}-{s.colour}-{s.val_fraction:g}-{s.test_fraction:g}-{s.split_seed}.npz")
    parts = ("train", "val", "test")
    if path.exists():
        with np.load(path) as saved:
            return ImageSet(*((torch.from_numpy(saved[f"{p}_x"]), torch.from_numpy(saved[f"{p}_y"])) for p in parts), *(saved[k].tolist() for k in ("classes", "mean", "scale", "notes")))
    found = prepare_images(folder, size=s.image_size, colour=s.colour, val_fraction=s.val_fraction, test_fraction=s.test_fraction, split_seed=s.split_seed)
    temp = path.with_suffix(".tmp.npz")
    arrays = {f"{p}_{k}": t.numpy() for p in parts for k, t in zip("xy", getattr(found, p))}
    np.savez(temp, **arrays, classes=np.array(found.classes), mean=np.array(found.mean), scale=np.array(found.scale), notes=np.array(found.notes, dtype=str))
    replace(temp, path)
    return found
