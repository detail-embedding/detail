"""A stored fit's per-row columns come out of its shard as they went in, when asked for (§22).

The rule: a frame-labelling method's fit read from a shard holds none of its per-row columns, and
each one asked for equals the fresh fit's, values and dtype. A shard replaced since is refused, not
mixed with the other fit's tree. That no page asks for one is in
``tests/api/test_whole_study_reads.py``.
"""

import copy

import numpy as np
import pytest

from detail.cluster_methods import import_temporal_cluster_methods
from detail.core.registries import TEMPORAL_CLUSTER_METHODS

STEP = 40_000_000
#: Settings that fit a few hundred rows quickly, each used by the methods that have it.
SMALL = {"codewords": 12, "sample_rows": 400, "max_sample_rows": 1000, "max_parts": 2}
SMALL |= {"n_clusters": 3, "starts": 2, "repeats": 2}
COLUMNS = (
    "fine_labels",
    "fine_distance",
    "recording_index",
    "subjects",
    "frame_idx",
    "t_ns",
)
import_temporal_cluster_methods()
METHODS = ("codebook_viterbi",)


@pytest.fixture(scope="module", params=METHODS)
def fresh(request):
    rng = np.random.default_rng(0)
    poses = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    study = []
    for r in range(4):
        rows = poses[np.repeat(rng.integers(4, size=40), 15)]
        rows = (rows + 0.05 * rng.normal(size=rows.shape)).astype(np.float32)
        study.append(
            (f"recording_{r:03d}", 0, rows, np.arange(len(rows), dtype=np.int64) * STEP)
        )
    method = TEMPORAL_CLUSTER_METHODS[request.param]()
    params = {k: v for k, v in SMALL.items() if k in method.config_model.model_fields}
    return method, method.fit(study, params)


def test_every_frame_labelling_method_leaves_its_columns_in_the_file(fresh, tmp_path):
    method, fit = fresh
    path = tmp_path / f"fit{method.shard_suffix}"
    method.serialize(fit, path)
    stored = method.load(path)
    assert method.hierarchy_of(stored).n_leaves == method.hierarchy_of(fit).n_leaves
    assert not set(COLUMNS) & set(vars(stored))
    for name in COLUMNS:
        want, got = getattr(fit, name), getattr(stored, name)
        np.testing.assert_array_equal(got, want)
        assert got.dtype == want.dtype, name
        assert getattr(stored, name) is got, f"{name} was read again"
    assert len(stored) == len(fit)


def test_a_file_replaced_since_is_refused(fresh, tmp_path):
    method, fit = fresh
    path = tmp_path / f"fit{method.shard_suffix}"
    method.serialize(fit, path)
    stored = method.load(path)
    path.unlink()  # nothing holds it open, which on Windows would refuse this
    path.write_bytes(b"another fit")
    with pytest.raises(RuntimeError, match="replaced on disk"):
        stored.t_ns


def test_a_name_that_is_no_column_is_an_attribute_error(fresh, tmp_path):
    method, fit = fresh
    path = tmp_path / f"fit{method.shard_suffix}"
    method.serialize(fit, path)
    stored = method.load(path)
    for one in (fit, stored):
        with pytest.raises(AttributeError, match="no_such_column"):
            one.no_such_column
    np.testing.assert_array_equal(copy.copy(stored).fine_labels, fit.fine_labels)
