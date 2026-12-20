"""Which experiment features a stored body holds (``DESIGN_PLAN.md`` §2, §3 *Old data*).

An experiment feature is something a copy of Detail older than ``v1.1.0`` would read and
misread without an error (``core/formats.py::EXPERIMENT_FEATURES``). The experiment's
number is raised before the first file holding one is written; this module is how a
launch, and the file check, tell that a body holds one.

There is no feature yet, so :func:`job_features` finds none. Each feature adds its case
here in the change that adds its row.
"""

from __future__ import annotations

from collections.abc import Mapping


def job_features(body: Mapping) -> set[str]:
    """The ids of the experiment features a serialized job, config or record body holds.

    Pure: it walks ``body`` and does no I/O.
    """
    found: set[str] = set()
    for _case in _CASES:
        found |= _case(body)
    return found


#: One function per feature, each returning the ids it finds in a body. Empty as of
#: ``v1.1.0``.
_CASES: tuple = ()
