"""Turns finished runs into text: the facts, first drafts that need no AI, and the exported paper.

Every number written here is read from a run. `unsupported` checks that text from elsewhere, such as an AI, does the same.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import tables
from .compare import THE_TEST, Method, cautions, main_metric, shared_metrics, verdicts
from .hints import metric_name
from .papers import PLACEHOLDER, SECTIONS, Paper, version_of
from .recipe import Recipe, applies, label_of

NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?", re.I)
REFERENCES = {("Table", "1"): "tab:results", ("Table", "2"): "tab:settings", ("Figure", "1"): "fig:scores", ("Figure", "2"): "fig:learning_curves"}
Recipes = dict[str, type[Recipe]]


def facts(paper: Paper, chosen: list[Method], recipes: Recipes) -> str:
    """Everything known about the results, as plain sentences and tables."""
    done = [m for m in chosen if m.finished]
    lines = [f"Title: {paper.name}", f"Question: {paper.get('question') or 'not written yet'}"]
    if paper.get("notes").strip():
        lines += ["", "The author's notes:", paper.get("notes").strip()]
    if not done:
        return "\n".join([*lines, "", "No runs have finished yet."])
    lines += ["", *(f"The task: {recipes[name].about}" for name in dict.fromkeys(m.recipe for m in done) if name in recipes)]
    lines += ["", f"Our model: {done[0].name}", "", "The models:", *(f"- {m.name}: {_describe(m, recipes)}" for m in done)]
    lines += ["", "How they were trained:", *(f"- {m.name}: {_stages(m)}" for m in done),
              *(f"- {note}" for m in done for note in m.history(m.finished[0]).notes)]
    metrics = _metrics(done)
    head, rows = tables.results_rows(done, metrics)
    lines += ["", "Table 1, test scores (mean and 95% confidence interval over seeds):", " | ".join(head), *(" | ".join(r) for r in rows)]
    if metrics:
        lines += ["", "What the statistics say:", *(f"- {v.words}" for v in verdicts(done, metrics[0]))]
    return "\n".join(lines + [f"- {c}" for c in cautions(done)])


def first_draft(section: str, chosen: list[Method], recipes: Recipes) -> str:
    """A section written from the runs alone. Gaps only the author can fill are marked [TODO: ...]."""
    done = [m for m in chosen if m.finished]
    return DRAFTS[section](done, recipes) if done else ""


def _experiments(done: list[Method], recipes: Recipes) -> str:
    shared = {k: v for k, v in done[0].settings.items() if all(m.settings.get(k) == v for m in done)}
    fields = recipes[done[0].recipe].Settings.__dataclass_fields__ if done[0].recipe in recipes else {}
    test = [f"{label_of(fields[k]).lower()} {shared[k]}" for k in THE_TEST if k in shared and k in fields and shared[k] not in ("", "auto")]
    data = f"All models use the same data and test examples ({', '.join(test)}). " if test else ""
    models = f"We compare {_listed([m.name for m in done])}." + "".join(f" {m.name} has {m.parameters:,} parameters." for m in done if m.parameters)
    if len(done) > 1:
        models += " Table 2 lists every setting that differs."
    seeds = sorted({len(m.seeds) for m in done})
    counted = f"{seeds[0]} random seed{'' if seeds == [1] else 's'}" if len(seeds) == 1 else f"{seeds[0]} to {seeds[-1]} random seeds"
    return "\n\n".join([
        f"**Data.** {data}The test examples are used once, after training. [TODO: say where the data comes from]",
        f"**Models.** {models}",
        f"**Training.** {' '.join(f'{m.name} trains {_stages(m)}.' for m in done)} {_training(shared)}",
        f"**Statistics.** Each model is trained with {counted}. We report the mean and its 95% confidence interval (Student t), and compare models "
        "with Welch's interval for the difference."])


def _training(shared: dict) -> str:
    """How every model was trained, from the settings they have in common."""
    optimizer = {"adamw": "AdamW", "adam": "Adam", "sgd": "SGD"}.get(shared.get("optimizer"))
    how = [f"in batches of {shared['batch_size']}" if "batch_size" in shared else "",
           f"with {optimizer}" if optimizer else "",
           f"at a learning rate of {shared['learning_rate']:g}" if "learning_rate" in shared else ""]
    more = ["The learning rate follows a cosine schedule." if shared.get("schedule") == "cosine" else "",
            f"Weight decay is {shared['weight_decay']:g}." if shared.get("weight_decay") else "",
            f"Gradients are clipped to a norm of {shared['grad_clip']:g}." if shared.get("grad_clip") else "",
            f"Training stops early after {shared['patience']} epochs without improvement." if shared.get("patience") else "",
            "The version with the best validation score is kept."]
    return " ".join(filter(None, [f"All train {' '.join(filter(None, how))}." if any(how) else "", *more]))


def _stages(m: Method) -> str:
    """How long each stage really was. The settings alone don't say, because a recipe can change it."""
    stages = m.history(m.finished[0]).stages
    return _listed([f"{f'its {s.name} ' if len(stages) > 1 else ''}for up to {s.epochs} epochs" for s in stages])


def _results(done: list[Method], recipes: Recipes) -> str:
    metrics = _metrics(done)
    if not metrics:
        return "[TODO: these models report no score in common, so describe each one on its own]"
    main, *others = metrics
    scores = _listed([f"{m.name} reaches {m.score(main).text}" for m in done])
    return "\n\n".join(filter(None, [
        f"Table 1 and Figure 1 show the test scores. On {metric_name(main).lower()}, {scores}.",
        " ".join(v.words for v in verdicts(done, main)),
        " ".join(f"{metric_name(k)}: {_listed([f'{m.name} {m.score(k).text}' for m in done])}." for k in others[:3]),
        "[TODO: say what these results mean for your question]"]))


def _limitations(done: list[Method], recipes: Recipes) -> str:
    parts, metrics = list(cautions(done)), _metrics(done)
    if metrics:
        parts += [v.words for v in verdicts(done, metrics[0]) if not v.clear]
    if len({tuple(str(m.settings.get(k)) for k in ("dataset", "puzzle", "difficulty")) for m in done}) == 1:
        parts.append("All results come from a single task, so they may not carry over to others.")
    return "\n\n".join([*parts, "[TODO: add what else might not hold, such as the size of the models or the kind of data]"])


DRAFTS = {"Experiments": _experiments, "Results": _results, "Limitations": _limitations}


OTHERS = re.compile(r"\b(prior|previous|existing|earlier|recent|related) (work|works|research|studies|methods|approaches|literature|models)\b|"
                    r"\b(has|have) (been )?(shown|demonstrated|proven)\b|\bthere (is|are|has been|have been) (no|little|few|limited)\b|"
                    r"\b(state.of.the.art|the first to|well.known|widely|remains? (unclear|unexplored|underexplored))\b", re.IGNORECASE)


def ask_for_sources(text: str) -> str:
    """Marks each sentence about other people's work that has no source, so it counts as a gap until the author settles it."""
    def mark(sentence: re.Match) -> str:
        words = sentence[0]
        return words if "[CITE" in words or not OTHERS.search(words) else f"{words[:-1]} [CITE: a source, or delete this claim]{words[-1]}"
    return re.sub(r"[^.!?\s](?:[^.!?]|[.!?](?=\S))*[.!?]", mark, text)


def unsupported(text: str, known: str) -> list[str]:
    """Numbers in `text` that are neither in `known` nor a rounding of a number there."""
    values = [float(n.replace(",", "")) for n in NUMBER.findall(known)]
    found = []
    for n in NUMBER.findall(PLACEHOLDER.sub("", text)):
        plain = n.replace(",", "").rstrip(".")
        places = len(plain.partition(".")[2])
        if not any(v == float(plain) or f"{v:.{places}f}" == plain for v in values):
            found.append(n.rstrip(","))
    return list(dict.fromkeys(found))


# ---- the files
def make_figures(paper: Paper, chosen: list[Method], recipes: Recipes) -> Path:
    """Draw everything the paper needs, and remember which results it shows."""
    from . import figures
    folder = paper.folder / "figures"
    save_comparison(chosen, recipes, folder)
    ours = next(m for m in chosen if m.finished)
    figures.save(figures.of_run(ours.finished[0]), folder / "our_model")
    paper.set("figures_of", version_of(chosen), "making the figures")
    return folder


def save_comparison(chosen: list[Method], recipes: Recipes, folder: Path) -> None:
    """The figures and tables that compare methods."""
    from . import figures  # in here because loading matplotlib would slow down opening the app
    done = [m for m in chosen if m.finished]
    metrics = _metrics(done)
    if not metrics:
        raise ValueError("The models need at least one finished run each, and a score in common")
    figures.save(figures.comparison(done, metrics[0]), folder)
    fields = {k: f for m in done if m.recipe in recipes for k, f in recipes[m.recipe].Settings.__dataclass_fields__.items()}
    tables.save(done, metrics, folder, fields)


def export(paper: Paper, chosen: list[Method], recipes: Recipes) -> Path:
    """Write paper.tex and paper.md next to the figures. Gaps stay visible in bold."""
    from . import figures
    make_figures(paper, chosen, recipes)
    done = [m for m in chosen if m.finished]
    shown = figures.comparison(done, _metrics(done)[0])
    tex, plain = [], [f"# {paper.name}"]
    for section in SECTIONS:
        text = paper.text(section).strip()
        if not text and section not in FIGURES_AND_TABLES:
            continue
        plain.append(f"## {section}\n\n{text}")
        if section == "Abstract":
            tex.append(f"\\begin{{abstract}}\n{_to_latex(text)}\n\\end{{abstract}}")
            continue
        tex += [f"\\section{{{section}}}", _to_latex(text)]
        if section in FIGURES_AND_TABLES and (paper.folder / "figures" / FIGURES_AND_TABLES[section]).exists():
            tex.append(f"\\input{{figures/{FIGURES_AND_TABLES[section]}}}")
        if section == "Results":
            tex += [f"\\begin{{figure}}[t]\n\\centering\n\\includegraphics[width=0.7\\linewidth]{{figures/{f.name}.pdf}}\n"
                    f"\\caption{{{tables.latex(f.caption)}}}\n\\label{{fig:{f.name}}}\n\\end{{figure}}" for f in shown]
            plain += [f"![{f.caption}](figures/{f.name}.png)" for f in shown]
    whole = [r"\documentclass{article}", "\\usepackage[margin=1in]{geometry}\n\\usepackage{booktabs}\n\\usepackage{graphicx}",
             f"\\title{{{tables.latex(paper.name)}}}\n\\author{{[TODO: authors]}}\n\\date{{}}", "\\begin{document}\n\\maketitle", *tex, r"\end{document}"]
    (paper.folder / "paper.tex").write_text("\n\n".join(filter(None, whole)) + "\n", encoding="utf-8")
    (paper.folder / "paper.md").write_text("\n\n".join(plain) + "\n", encoding="utf-8")
    return paper.folder


FIGURES_AND_TABLES = {"Results": "results.tex", "Experiments": "settings.tex"}


def _to_latex(text: str) -> str:
    safe = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", tables.latex(text))
    safe = re.sub(r"\b(Table|Figure) ([12])\b", lambda m: f"{m[1]}~\\ref{{{REFERENCES[m[1], m[2]]}}}", safe)
    return PLACEHOLDER.sub(lambda m: rf"\textbf{{{m[0]}}}", safe)


def _metrics(done: list[Method]) -> list[str]:
    """The main score first, then the other shared ones, few enough for a table."""
    first = main_metric(done)
    return [first, *(m for m in shared_metrics(done) if m != first and not m.startswith("recall_"))][:5] if first else []


def _describe(m: Method, recipes: Recipes) -> str:
    fields = recipes[m.recipe].Settings.__dataclass_fields__ if m.recipe in recipes else {}
    return ", ".join(f"{label_of(fields[k]).lower()} {'on' if v is True else 'off' if v is False else v}" for k, v in m.settings.items()
                     if k in fields and applies(fields[k], m.settings) and v not in ("", []))


def _listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"
