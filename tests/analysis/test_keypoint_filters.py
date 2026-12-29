"""The keypoint filters and the candidate path (§26 "Track methods"): each filter held equal to
the per-row research implementation it was measured as, and the two dynamic programs on
evidence a test can see."""

import numpy as np
import pytest

from detail.analysis import keypoint_filters
from detail.analysis.keypoint_filters import (
    hampel_despike,
    moving_rows,
    rows_for_seconds,
    smooth_local_quadratic,
    two_state_path,
    viterbi_path,
)

FPS = 30.0


def _reference(xy, scale, half=3, k=3.0, floor=0.03):
    """The research implementation of the Hampel despike, verbatim in
    behaviour: the per-frame loop the measured results came from."""
    n, kp, _ = xy.shape
    out = xy.copy()
    replaced = np.zeros((n, kp), dtype=bool)
    finite = np.isfinite(xy).all(axis=2)
    for j in range(kp):
        p = xy[:, j]
        for t in range(n):
            if not finite[t, j]:
                continue
            lo, hi = max(0, t - half), min(n, t + half + 1)
            w = p[lo:hi][finite[lo:hi, j]]
            if len(w) < half + 1:
                continue
            med = np.median(w, axis=0)
            dev = 1.4826 * np.median(np.linalg.norm(w - med, axis=1))
            if np.linalg.norm(p[t] - med) > k * max(dev, floor * scale[t]):
                out[t, j] = med
                replaced[t, j] = True
    return out, replaced


def _track(seed: int, n: int = 400, kp: int = 5) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None, None]
    xy = (
        300
        + 40 * np.sin(t / 25.0 + np.arange(kp)[None, :, None])
        + rng.normal(0, 1.5, (n, kp, 2))
    )
    spikes = rng.random((n, kp)) < 0.04
    xy[spikes] += rng.normal(0, 60, (int(spikes.sum()), 2))
    xy[rng.random((n, kp)) < 0.08] = np.nan  # absent points, some in runs
    xy[120:135, 2] = np.nan
    scale = np.full(n, 120.0) + rng.normal(0, 5, n)
    return xy, scale


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("half,k", [(3, 3.0), (2, 2.5), (5, 4.0)])
def test_despike_matches_the_research_filter(seed, half, k):
    xy, scale = _track(seed)
    ours, ours_replaced = hampel_despike(xy, scale, half_window=half, k=k)
    ref, ref_replaced = _reference(xy, scale, half=half, k=k)
    np.testing.assert_array_equal(ours_replaced, ref_replaced)
    np.testing.assert_allclose(ours, ref, equal_nan=True)


def test_a_short_jump_is_removed_and_steady_motion_kept():
    n = 60
    xy = np.stack([np.arange(n) * 2.0, np.full(n, 100.0)], axis=1)[:, None, :]
    xy = np.repeat(xy, 2, axis=1)
    clean = xy.copy()
    xy[30, 0] += (80.0, -80.0)  # one-frame jump on point 0
    out, replaced = hampel_despike(xy, np.full(n, 100.0), half_window=3, k=3.0)
    assert replaced.sum() == 1 and replaced[30, 0]
    np.testing.assert_allclose(out[:, 1], clean[:, 1])  # steady motion untouched
    assert np.linalg.norm(out[30, 0] - clean[30, 0]) < 3.0


def test_absence_stays_absent_and_sparse_points_are_left_alone():
    xy, scale = _track(3)
    out, _ = hampel_despike(xy, scale)
    assert np.isnan(out[np.isnan(xy)]).all()
    sparse = np.full((10, 1, 2), np.nan)
    sparse[4] = (0.0, 0.0)
    sparse[5] = (500.0, 500.0)  # a jump with no neighbours cannot be judged
    out, replaced = hampel_despike(sparse, np.full(10, 100.0))
    assert not replaced.any()
    assert hampel_despike(np.zeros((0, 2, 2)), np.zeros(0))[0].shape == (0, 2, 2)


def _smooth_reference(xy, t_ns, window_s, truncate=3.0, min_points=5):
    """The evaluation's per-row smoothing loop (kernel "quad"),
    the arm the measured results came from."""
    t_s = np.asarray(t_ns, dtype=np.float64) / 1e9
    out = xy.copy()
    present = np.isfinite(xy).all(axis=2)
    filled = np.where(present[..., None], xy, 0.0)
    lo = np.searchsorted(t_s, t_s - truncate * window_s, side="left")
    hi = np.searchsorted(t_s, t_s + truncate * window_s, side="right")
    for i in range(len(t_s)):
        sl = slice(lo[i], hi[i])
        dt = t_s[sl] - t_s[i]
        weight = np.exp(-0.5 * (dt / window_s) ** 2)[:, None] * present[sl]
        den = weight.sum(axis=0)
        value = (weight[..., None] * filled[sl]).sum(axis=0) / np.where(
            den > 0, den, np.nan
        )[:, None]
        design = np.stack([np.ones_like(dt), dt, dt * dt], axis=1)
        normal = np.einsum("mk,mi,mj->kij", weight, design, design)
        rhs = np.einsum("mk,mi,mkd->kid", weight, design, filled[sl])
        ok = ((weight > 1e-6).sum(axis=0) >= min_points) & (
            np.abs(np.linalg.det(normal)) > 1e-18
        )
        if ok.any():
            value = value.copy()
            value[ok] = np.linalg.solve(normal[ok], rhs[ok])[:, 0, :]
        out[i] = np.where(present[i][:, None], value, np.nan)
    return out


def _times(frames) -> np.ndarray:
    return np.round(np.asarray(frames) / FPS * 1e9).astype(np.int64)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("window_s", [0.033, 0.133, 0.267])
def test_smoothing_matches_the_study_arm(seed, window_s):
    xy, _scale = _track(seed)
    frames = np.arange(len(xy))
    frames[200:] += 40  # the track loses the subject for 40 frames
    t_ns = _times(frames)
    ours = smooth_local_quadratic(xy, t_ns, window_s)
    np.testing.assert_allclose(
        ours, _smooth_reference(xy, t_ns, window_s), equal_nan=True
    )


def test_smoothing_keeps_curved_motion_and_removes_noise():
    n = 200
    t = np.arange(n) / FPS
    curve = np.stack([100 + 50 * t * t, 300 - 30 * t], axis=1)[:, None, :]
    rng = np.random.default_rng(0)
    noisy = curve + rng.normal(0, 2.0, curve.shape)
    smoothed = smooth_local_quadratic(noisy, _times(np.arange(n)), 0.133)
    inner = slice(20, -20)
    assert (
        np.abs(smoothed[inner] - curve[inner]).mean()
        < np.abs(noisy[inner] - curve[inner]).mean() / 2
    )
    exact = smooth_local_quadratic(curve, _times(np.arange(n)), 0.133)
    np.testing.assert_allclose(exact, curve, atol=1e-6)  # a quadratic is kept exactly


def test_smoothing_never_fills_absence_and_does_not_reach_across_a_gap():
    xy, _scale = _track(4)
    frames = np.arange(len(xy))
    frames[200:] += 300  # a 10 s gap: nothing on either side reaches the other
    t_ns = _times(frames)
    out = smooth_local_quadratic(xy, t_ns, 0.133)
    assert np.isnan(out[np.isnan(xy)]).all()
    left = smooth_local_quadratic(xy[:200], t_ns[:200], 0.133)
    np.testing.assert_allclose(out[:200], left, equal_nan=True)
    assert smooth_local_quadratic(
        np.zeros((0, 1, 2)), np.zeros(0, np.int64), 0.1
    ).shape == (
        0,
        1,
        2,
    )


def test_a_window_in_seconds_becomes_rows_at_the_cadence():
    assert rows_for_seconds(0.1, 30.0) == 3
    assert rows_for_seconds(0.1, 15.0) == 2  # the same duration, fewer rows
    assert rows_for_seconds(0.001, 30.0) == 1  # never below one row
    with pytest.raises(ValueError, match="positive"):
        rows_for_seconds(0.1, 0.0)
    assert keypoint_filters.SMOOTH_KERNEL == "local_quadratic"


# --------------------------------------------------------------------------- #
# The candidate path
# --------------------------------------------------------------------------- #
def test_the_path_prefers_a_consistent_candidate_over_a_louder_decoy():
    """Candidate 0 is a slightly weaker but steady place; candidate 1 jumps far away on every
    row. With a move cost, the steady one wins the whole path; without one, the loud decoy.
    """
    n = 20
    emission = np.tile([0.6, 0.7], (n, 1))
    positions = np.zeros((n, 2, 2))
    positions[:, 0] = (100.0, 100.0)
    positions[:, 1] = np.where(
        (np.arange(n) % 2 == 0)[:, None], (900.0, 900.0), (100.0, 900.0)
    )

    def cost(i, sigma=20.0):
        d = np.linalg.norm(
            positions[i][None, :, :] - positions[i - 1][:, None, :], axis=2
        )
        return 0.5 * (d / sigma) ** 2

    assert viterbi_path(emission, cost, missing_penalty=2.0).tolist() == [0] * n
    free = viterbi_path(emission, lambda i: np.zeros((2, 2)), missing_penalty=2.0)
    assert free.tolist() == [1] * n


def test_the_path_goes_missing_where_every_candidate_is_absent_or_too_cheap():
    emission = np.array([[0.5, np.nan], [np.nan, np.nan], [0.4, 0.1], [-9.0, -9.0]])
    path = viterbi_path(emission, lambda i: np.zeros((2, 2)), missing_penalty=1.0)
    assert path.tolist() == [
        0,
        -1,
        0,
        -1,
    ]  # absent row and a row cheaper than the penalty
    assert viterbi_path(np.zeros((0, 2)), lambda i: None, 1.0).shape == (0,)


def test_a_swap_must_hold_over_frames_to_win():
    """Evidence for 'swapped' that flickers for one frame is held at 'normal'; a run of it
    switches once and stays."""
    flicker = np.full(30, -1.0)
    flicker[10] = 3.0
    assert not two_state_path(flicker, switch_cost=2.0).any()
    held = np.full(30, -1.0)
    held[12:] = 1.0
    swapped = two_state_path(held, switch_cost=2.0)
    assert swapped[:12].sum() == 0 and swapped[12:].all()
    assert two_state_path(np.full(5, np.nan), 1.0).tolist() == [False] * 5
    assert two_state_path(np.zeros(0), 1.0).shape == (0,)


# --------------------------------------------------------------------------- #
# moving_rows: which rows the animal moves on
# --------------------------------------------------------------------------- #
SCALE_PX = 100.0


def _row_times(n: int, fps: float = FPS) -> np.ndarray:
    return np.round(np.arange(n) * 1e9 / fps).astype(np.int64)


def _body(shift_px: np.ndarray, k: int = 5) -> np.ndarray:
    """``k`` points apart from each other, all carried along x by ``shift_px`` per row."""
    xy = np.zeros((len(shift_px), k, 2))
    xy[..., 0] = 200 + 20 * np.arange(k) + np.asarray(shift_px)[:, None]
    xy[..., 1] = 150
    return xy


def _moving(xy, t_ns, fps=FPS, *, min_speed=0.9, window_s=0.067):
    return moving_rows(
        xy,
        np.full(len(t_ns), SCALE_PX),
        t_ns,
        fps,
        min_speed=min_speed,
        window_s=window_s,
    )


def test_moving_is_the_body_and_not_one_point():
    shift = np.zeros(40)
    shift[20:] = 10.0  # the whole body moves 0.1 of itself into row 20, then rests
    moved = _moving(_body(shift), _row_times(40))
    assert np.flatnonzero(moved).tolist() == [
        18,
        19,
        20,
        21,
        22,
    ]  # two rows either side
    jump = _body(np.zeros(40))
    jump[20, 1] += 80.0  # one point leaps most of a body away and back
    assert not _moving(jump, _row_times(40)).any()
    jump[20, 2:4] += 80.0  # three of five: more of the body than not
    assert _moving(jump, _row_times(40)).any()


def test_a_move_across_a_gap_in_time_is_not_a_speed():
    shift = np.zeros(40)
    shift[20:] = 10.0
    t_ns = _row_times(40)
    t_ns[20:] += 10**9  # the body is elsewhere when it is seen again, a second later
    assert not _moving(_body(shift), t_ns).any()
    # Nor over a few frames, where most of a body in that time would be a fast speed: what
    # happened in between was not seen, and it may be another placement altogether.
    short = np.zeros(40)
    short[20:] = 80.0
    t_ns = _row_times(40)
    t_ns[20:] += 3 * 33_333_333
    assert not _moving(_body(short), t_ns).any()
    t_ns = _row_times(40)
    t_ns[20:] += 10**9
    # Movement right before the gap stays before it: the window is time, not a row count.
    shift[19:] = 10.0
    assert np.flatnonzero(_moving(_body(shift), t_ns)).tolist() == [17, 18, 19]


def test_absent_points_are_left_out_and_too_few_say_nothing():
    shift = np.zeros(40)
    shift[20:] = 10.0
    xy = _body(shift)
    xy[20, :2] = np.nan  # three of five are seen in both rows: enough
    assert _moving(xy, _row_times(40)).any()
    xy[19, 4] = np.nan  # two are: one of them jumping could not be told from the body
    assert not _moving(xy, _row_times(40)).any()
    xy[20:23] = np.nan  # a gap whose rows are there but empty
    assert not _moving(xy, _row_times(40)).any()
    # A skeleton of two points can never say.
    assert not _moving(_body(shift, k=2), _row_times(40)).any()


@pytest.mark.parametrize("n", [0, 1, 2])
def test_a_track_of_a_few_rows_has_no_speed_to_read(n):
    assert _moving(_body(np.zeros(n)), _row_times(n)).tolist() == [False] * n


@pytest.mark.parametrize("fps", [10.0, 25.0, 30.0, 60.0, 120.0])
def test_the_same_motion_is_moving_at_every_frame_rate(fps):
    """One body size a second and a third is movement, half a body size a second is not, and
    detection jitter at rest is not, however little time one row takes: a speed measured from
    row to row reads that jitter as fast at 120 fps."""
    n = int(3 * fps)
    t_ns = _row_times(n, fps)
    seconds = t_ns / 1e9
    assert _moving(_body(133 * seconds), t_ns, fps).all()
    assert not _moving(_body(50 * seconds), t_ns, fps).any()
    jitter = np.random.default_rng(0).normal(0, 0.5, (n, 5, 2))  # 0.5% of a body
    assert not _moving(_body(np.zeros(n)) + jitter, t_ns, fps).any()
