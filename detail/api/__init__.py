"""The Python API (DESIGN_PLAN §15). The experiment lock's types are re-exported here, so a
script can catch a refusal without importing from ``detail.storage``."""

from detail.storage.experiment_lock import ComputerIdError
from detail.storage.experiment_lock import ExperimentInUseError
from detail.storage.experiment_lock import ExperimentLeftOpenError
from detail.storage.experiment_lock import LockHolder

__all__ = [
    "ComputerIdError",
    "ExperimentInUseError",
    "ExperimentLeftOpenError",
    "LockHolder",
]
