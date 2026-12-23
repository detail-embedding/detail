"""The job queue's one setting (``DESIGN_PLAN.md`` §6 *The queue's settings*): the single
source for its type, bounds, default, help and label.

It is not a module's run config. The scheduler writes the default into a new
``queue.json`` and checks a ``set`` request against this model; the command line, the app
and ``Queue.set_cpu_slots`` read the same field and build none of their own.
"""

from pydantic import BaseModel
from pydantic import Field


class QueueSettings(BaseModel):
    cpu_slots: int = Field(
        2,
        ge=1,
        le=64,
        description="How many runs that need no GPU may run at once, beside GPU work.",
        json_schema_extra={"label": "Runs without a GPU at once", "advanced": True},
    )
