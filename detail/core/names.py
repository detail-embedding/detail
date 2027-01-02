"""Guessing the name somebody meant, for the message that refuses the one they typed."""

from collections.abc import Iterable
from difflib import get_close_matches


def closest(name: str, known: Iterable[str]) -> str | None:
    """The one of ``known`` most like ``name``, or ``None`` when nothing is close.

    ``0.75`` rather than difflib's 0.6: a wrong guess sends the reader to a setting they did
    not mean, and a name with no close match gets the whole list instead.
    """
    names = list(known)
    found = get_close_matches(name, names, n=1, cutoff=0.75)
    if found:
        return found[0]
    started = [n for n in names if n.startswith(f"{name}_")]  # `conf`, `conf_threshold`
    return started[0] if len(started) == 1 else None
