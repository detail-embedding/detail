"""The job queue's one setting (``DESIGN_PLAN.md`` §6 *The queue's settings*): the single
source for its type, bounds, default, help and label.

It is not a module's run config. The scheduler writes the default into a new
``queue.json`` and checks a ``set`` request against this model; the command line, the app
and ``Queue.set_cpu_slots`` read the same field and build none of their own.

The default goes by the computer: half its cores, at least 1 and at most
:data:`MAX_DEFAULT_CPU_SLOTS`. Measured on a computer with 32 cores, eight runs side by
side cost each about a fifth more time and a GPU run beside them nothing (§6 *The queue's
settings*); a computer with few cores gets fewer. It is worked out once, when a queue's
file is first written, and stays what the file says from then on.
"""

import os

from pydantic import BaseModel
from pydantic import Field

from detail.core import cpu

#: The default never puts more runs than this side by side, however many cores there are.
MAX_DEFAULT_CPU_SLOTS = 8

#: The number of cores to go by, when set, in place of the computer's own. Tests set it,
#: so that the default, and with it which run waits, is the same on every computer.
CORES_ENV = "DETAIL_CPU_CORES"


def default_cpu_slots() -> int:
    """Half the cores this process may run on (``core.cpu.usable_cores``: on a cluster
    node, the job's own and not the node's), at least 1 and at most
    :data:`MAX_DEFAULT_CPU_SLOTS`. Cores that cannot be told count as two."""
    cores = int(os.environ.get(CORES_ENV) or cpu.usable_cores() or 2)
    return min(MAX_DEFAULT_CPU_SLOTS, max(1, cores // 2))


class QueueSettings(BaseModel):
    cpu_slots: int = Field(
        default_factory=default_cpu_slots,
        ge=1,
        le=64,
        description="How many runs that need no GPU may run at once, beside GPU work.",
        json_schema_extra={"label": "Runs without a GPU at once", "advanced": True},
    )
