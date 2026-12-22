"""An owner file's release while another process reads it (#54, found in the review of #189).

**The class: a per-process file that other processes read, deleted with a bare ``unlink``.**
Such a file exists so that others can open it and ask whether its owner is alive: an owner
file (``owner_file.owner_alive``, from a Quick tools rail or an experiment's reconcile in
another window) or a lock's holder file (``experiment_lock.read_holder``, a sibling's prune).
On Windows a file another process has open cannot be deleted for that instant (WinError 32),
so the owner's own clean stop raised ``PermissionError``: here, from a tool run's or an import's
last step, after its record already said the work had ended.

**How it hid.** On Linux and macOS an open file deletes happily, so CI could not see it, and the
reads are short enough that the dev box rarely lands in one. ``core.atomic`` already rode out
the same refusal for ``replace`` and reads; a delete had no seam.

**The rule.** Such a file is deleted through ``core.atomic.unlink``, which retries the refusal.
``tests/file_handles.delete_refused_for`` makes the refusal real on every platform (an open
handle on Windows, a read-only folder elsewhere), so these tests fail without the retry on the
boxes CI runs too. The lock's half is in ``tests/storage/test_experiment_lock.py``.
"""

from detail.storage import owner_file
from tests.file_handles import delete_refused_for


def test_release_rides_out_a_reader_holding_the_owner_file(tmp_path):
    owner = tmp_path / "owner.json"
    owner_file.claim(owner)
    assert owner_file.owner_alive(owner) is True
    with delete_refused_for(owner):
        owner_file.release(owner)
    assert not owner.exists()
    assert owner_file.owner_alive(owner) is None
