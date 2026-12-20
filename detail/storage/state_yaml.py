"""The authored-state file of a mutable run (§21) — atomic rewrite, ``schema_version`` first.

An authored run's state is the one thing in its directory that is *not* recomputable: it is
what a person decided. §21 gives it two rules, and both are here rather than in each module
because getting either subtly wrong is a data-loss bug rather than a tidiness one.

**Rewritten atomically, never in place.** A runner subprocess rewrites this while the GUI is
reading it, so a plain truncating write gives a reader an empty or half-written file — the
concurrently-read-file rule (CLAUDE.md). tmp + ``os.replace``, always.

**``schema_version`` is the first key** (Tenet 7), written before any content.

This is the second of §21's two lift-worthy utilities. ``AppendLog`` (``storage/append_log.py``)
came first, extracted when §19's ``audit.csv`` became its second consumer. §21 named this one as
worth lifting too but deliberately left it in ``annotation_runs.py`` while it had a single
implementation — Query is the second, which is the condition the section set, so it moves here
and ``annotation_runs`` is ported onto it.

A state file holds **no status and no counters**. Status lives in ``analysis.yaml`` and nowhere
else; anything countable is derived from the decision log. That is §21's one-writer invariant,
and it is enforced by a scan rather than by a behavioural test, because dual writers on one fact
stay well-formed while they disagree.
"""

from pathlib import Path

from detail.storage import records


def write_state_yaml(path: Path | str, record: dict, format: str) -> Path:
    """Write an authored run's state to ``path`` through the record doorway: atomically,
    the format's number first; a rewrite keeps the number the file carries.

    Args:
        path: The state file itself (e.g. ``<run_dir>/query.yaml``), not the run directory.
        record: The authored state. Any ``schema_version`` it carries is replaced.
        format: The file's line in the table of formats (``"query_state"``).

    Returns:
        The path written.
    """
    path = Path(path)
    records.save_record(path, format, record)
    return path


def read_state_yaml(path: Path | str, format: str) -> dict:
    """Read an authored run's state, as ``format``.

    Raises:
        FileNotFoundError: If the state file is absent.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no {path.name} in {path.parent}")
    return records.read_record(path, format, empty_ok=True)
