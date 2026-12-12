"""Colours for telling things apart, always used in this order. Checked for colour blindness in both themes."""
SERIES_ON_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES_ON_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")


def colour_of(i: int, total: int, series: tuple[str, ...], rest: str) -> str:
    """Past eight, colours stop being tellable apart, so the rest share one."""
    return series[i] if i < (8 if total <= 8 else 7) else rest
