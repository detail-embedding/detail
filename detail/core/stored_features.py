"""Which experiment features a stored body holds (``DESIGN_PLAN.md`` §2, §3 *Old data*).

An experiment feature is something a copy of Detail older than ``v1.1.0`` would read and
misread without an error (``core/formats.py::EXPERIMENT_FEATURES``). The experiment's
number is raised before the first file holding one is written; this module is how a
launch (``storage/experiment.require_features``), and the file check, tell that a body
holds one.

Each feature adds its case here in the change that adds its row. The first is
``compute_field``: a compute block that holds ``any_free_gpu`` (#281).
"""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Mapping


def job_features(body: Mapping) -> set[str]:
    """The ids of the experiment features a serialized job, config or record body holds.

    Pure: it walks ``body`` and does no I/O.
    """
    found: set[str] = set()
    for _case in _CASES:
        found |= _case(body)
    return found


def _mappings(value: object) -> Iterator[Mapping]:
    """``value`` when it is a mapping, and every mapping inside it at any depth, through
    mappings, lists and tuples."""
    waiting = [value]
    while waiting:
        item = waiting.pop()
        if isinstance(item, Mapping):
            yield item
            waiting.extend(item.values())
        elif isinstance(item, (list, tuple)):
            waiting.extend(item)


def _compute_field(body: Mapping) -> set[str]:
    """``compute_field``: a compute block, at any depth, that holds ``any_free_gpu``.

    A compute block is a mapping with ``backend`` and ``device_indices``, what
    ``ComputeTarget.to_dict`` writes. It writes ``any_free_gpu`` only when the run asked
    for any free GPU, so a block with GPU numbers, or on the CPU, has no such key and is
    found as nothing. The key is what counts, not its value: a copy older than ``v1.1.0``
    stops on the key whatever it holds.
    """
    for mapping in _mappings(body):
        if {"backend", "device_indices", "any_free_gpu"} <= mapping.keys():
            return {"compute_field"}
    return set()


#: One function per feature, each returning the ids it finds in a body.
_CASES: tuple = (_compute_field,)
