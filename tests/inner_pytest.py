"""The command for a pytest run that a test starts.

Every such run is built here, so each keeps its temp files in a folder of its own; the class
this closes is written up in ``tests/scripts/test_inner_pytest_temp.py``, which fails on a
test that starts one any other way.
"""

from __future__ import annotations

import sys
from pathlib import Path


def pytest_command(tmp_path: Path, *args: str) -> list[str]:
    """``python -m pytest *args``, its temp files under ``tmp_path / "inner-tmp"``.

    pytest empties a ``--basetemp`` folder when it starts, so two runs one test has going at
    once need two ``tmp_path`` folders.
    """
    basetemp = tmp_path / "inner-tmp"
    return [sys.executable, "-m", "pytest", "--basetemp", str(basetemp), *args]
