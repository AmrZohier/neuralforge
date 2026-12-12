"""Predict what comes next."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from neuralforge import Settings, setting
from neuralforge.architectures import ready_made
from neuralforge.data import read_table
from neuralforge.network import SeriesInputs
from neuralforge.pictures import curve
from neuralforge.series_data import prepare_series
from neuralforge.supervised import Examples, Supervised, settings_class

SHOWN_STEPS = 200


@dataclass
class SeriesSettings(Settings):
    batch_size: int = setting(128, "How many stretches the model looks at before each small correction.", group="Training", low=1, high=1_000_000)
    dataset: str = setting("", "A table whose rows follow each other in time.", group="Data", kind="dataset", main=True)
    target: str = setting("", "The column to predict.", group="Data", kind="column", main=True)
    window: int = setting(24, "How many rows the model looks back at.", label="Looks back", group="Data", low=2, high=10_000, main=True)
    ahead: int = setting(1, "How many rows into the future to predict. 1 is the very next row.", label="Looks ahead", group="Data", low=1, high=10_000, main=True)
    order_by: str = setting("", "The column that says when each row happened. Without one, the rows must already be in order.", label="Time column", group="Data",
                            kind="column or none")
    ignore: list = setting([], "Columns the model must not see.", label="Columns to leave out", group="Data", kind="columns")
    task: str = setting("auto", "Classification picks one of several classes; regression predicts a number. Auto decides from the target column.", group="Data",
                        choices=("auto", "classification", "regression"))
    val_fraction: float = setting(0.15, "Share of rows, just before the test rows, used to check progress after every epoch.", label="Validation share", group="Data",
                                  low=0.01, high=0.45)
    test_fraction: float = setting(0.15, "Share of rows, the newest ones, locked away until the very end. The model is judged on a future it has never seen.",
                                   label="Test share", group="Data", low=0.01, high=0.45)


class SeriesRecipe(Supervised):
    name = "series"
    title = "Time series"
    about = "Predict a later row from the rows before it, such as tomorrow's demand or the next sensor reading."
    kind = "series"
    Settings = settings_class(SeriesSettings, "series", "lstm")
    models = ready_made("series", "lstm")

    def examples(self, run):
        s = run.settings
        d = prepare_series(read_table(run.dataset(s.dataset)), s.target, window=s.window, ahead=s.ahead, order_by=s.order_by, ignore=s.ignore, task=s.task,
                           val_fraction=s.val_fraction, test_fraction=s.test_fraction)
        self.last_known = d.last_known
        return Examples(d.train, d.val, d.test, d.classes, partial(SeriesInputs, d.shape), d.preprocessing, d.notes, middle=d.target_mean, scale=d.target_scale,
                        easy_guess=None if d.classes else d.last_known["val"])

    def pictures(self, sample):
        return [] if self.classes else [self._over_time(self.val, "Its predictions over time")]

    def final_pictures(self):
        return [] if self.classes else [self._over_time(self.test, "Its predictions over time, on the test set")]

    def finish(self, run):
        scores = super().finish(run)
        if not self.classes:
            easy = self._number_scores(self.last_known["test"].to(run.device), self.test[-1], "test")
            scores["rmse_of_last_value"] = easy["test_rmse"]
        return scores

    def _over_time(self, part, title):
        newest = tuple(t[-SHOWN_STEPS:] for t in part)
        real, said = (v * self.data.scale + self.data.middle for v in (newest[-1], self.predict(newest)[:, 0]))
        return curve(title, real.new_tensor(range(len(real))), real, said,
                     about="Dots are what really happened, in order of time. The line is what the model predicted beforehand.")
