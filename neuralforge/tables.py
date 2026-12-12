"""Result tables for a paper, as LaTeX and CSV."""
from __future__ import annotations

import csv
from pathlib import Path

from .compare import Method, differences
from .hints import metric_name
from .recipe import label_of, shown


def results_rows(chosen: list[Method], metrics: list[str]) -> tuple[list[str], list[list[str]]]:
    head = ["Model", "Parameters", "Seeds", *(metric_name(m) for m in metrics)]
    rows = []
    for method in chosen:
        if method.finished:
            scores = [method.score(m) for m in metrics]
            rows.append([method.name, f"{method.parameters:,}" if method.parameters else "", str(len(method.seeds)),
                         *(s.text if s else "" for s in scores)])
    return head, rows


def save(chosen: list[Method], metrics: list[str], folder: Path, fields: dict) -> None:
    """results.tex and results.csv with the scores, every single run's scores, and the settings that differ."""
    folder.mkdir(parents=True, exist_ok=True)
    head, rows = results_rows(chosen, metrics)
    (folder / "results.tex").write_text(latex_table(head, rows,
        "Test scores: mean and 95\\% confidence interval over seeds. With two seeds, both scores.", "tab:results"), encoding="utf-8")
    _csv(folder / "results.csv", head, rows)
    _csv(folder / "every_run.csv", ["Model", "Run", "Seed", *metrics],
         [[m.name, r.id, r.info["settings"]["seed"], *(r.status["final"].get(k, "") for k in metrics)] for m in chosen for r in m.finished])
    changed = [[label_of(fields[k]) if k in fields else k.capitalize(), *(shown(fields.get(k), v) for v in values)] for k, values in differences(chosen)]
    if changed:
        head = ["Setting", *(m.name for m in chosen)]
        (folder / "settings.tex").write_text(latex_table(head, changed, "Settings that differ between the models.", "tab:settings"), encoding="utf-8")


def latex_table(head: list[str], rows: list[list[str]], caption: str, name: str) -> str:
    """`caption` is already LaTeX; cells are plain text. Needs the booktabs package."""
    lines = [" & ".join(map(latex, row)) + r" \\" for row in (head, *rows)]
    return "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{name}}}",
                      rf"\begin{{tabular}}{{l{'r' * (len(head) - 1)}}}", r"\toprule", lines[0], r"\midrule", *lines[1:], r"\bottomrule",
                      r"\end{tabular}", r"\end{table}", ""])


def latex(text: str) -> str:
    special = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "±": r"$\pm$", "→": r"$\rightarrow$", "²": r"$^2$",
               **{c: "\\" + c for c in "&%$#_{}"}}
    return "".join(special.get(c, c) for c in text)


def _csv(path: Path, head: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # the mark makes Excel read accents correctly
        csv.writer(f).writerows([head, *rows])
