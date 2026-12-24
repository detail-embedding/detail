"""Keypoint heads trained on example frames (§26 *Keypoint heads*), with no DINO.

The backbone is the only thing faked: ``test_patch_match``'s colour histogram, a feature that
identifies a dot. The heads, their training, the changed copies and the reading of a map are
the real code, with a small head and few steps so a training takes about a second on a CPU.

**The class behind the mirror tests:** a mirrored picture taught with its un-mirrored names.
In a mirrored copy the place that looked like the left ear looks like a right one, so a copy
that keeps its names teaches "left" on right ears in half the examples, and every pair ends up
averaged between its two sides. Nothing fails: the loss falls and the points look plausible.
"""

import numpy as np
import pytest

from detail.core.examples import ExampleFrame, ExampleMark, ExampleSet
from detail.core.keypoints import InstanceFrame
from detail.core.progress import OperationCancelled
from detail.core.registries import KEYPOINT_MODELS
from detail.core.skeleton import Skeleton
from detail.models.keypoint_heads import conv_head, copies, training
from detail.models.keypoint_heads.dinov3_conv_head import DINOv3ConvHead
from detail.models.patch_match.view import make_view
from tests.models.test_patch_match import (
    BBOX,
    DOTS,
    PALETTE,
    _ColourBackbone,
    _frame,
)

POSITIONS = [
    [(200, 240), (320, 240), (440, 240)],
    [(220, 250), (330, 230), (430, 236)],
    [(210, 236), (310, 246), (445, 244)],
]
PAIR = Skeleton(
    names=("nose", "left_ear", "right_ear"), pairs=(("left_ear", "right_ear"),)
)


def _linear(channels, n_points):
    from torch import nn

    return nn.Conv2d(channels, n_points, 1)


def small_spec(**over) -> training.HeadSpec:
    """A second head beside the convolutional one, through the same training and storage: one
    layer, which is all a feature that already names each dot needs."""
    recipe = {
        **conv_head.RECIPE,
        "head": "linear_for_tests",
        "seeds": [0, 1],
        "steps": 60,
        "learning_rate": 0.3,
        "weight_decay": 0.0,
        **over,
    }
    return training.HeadSpec(recipe=recipe, build=_linear)


def example_set(positions=POSITIONS, skeleton=DOTS, set_id="ex_01", hide=()):
    """``positions`` marked on one frame each; ``(frame, name)`` in ``hide`` is marked not
    visible there."""
    frames = [
        ExampleFrame(
            image=f"frames/{i:03d}.png",
            recording_id="recording_001",
            tracking_run_id="track_01",
            track_id=0,
            part_id="part_001",
            frame_idx=i,
            t_ns=i,
            bbox=BBOX,
            marks=[
                (
                    ExampleMark(n, visible=False)
                    if (i, n) in hide
                    else ExampleMark(n, x=x / 640, y=y / 480)
                )
                for n, (x, y) in zip(skeleton.names, pts)
            ],
        )
        for i, pts in enumerate(positions)
    ]
    return ExampleSet(
        id=set_id,
        name="dots",
        purpose="example",
        created_at="",
        skeleton=skeleton,
        frames=frames,
    )


def build(monkeypatch, positions=POSITIONS, spec=None, **over):
    """A ``DINOv3ConvHead`` over the colour backbone, with a small head."""
    monkeypatch.setattr(DINOv3ConvHead, "head", spec or small_spec())
    over.setdefault("examples", example_set(positions))
    over.setdefault("example_images", [_frame(p)[0] for p in positions])
    model = DINOv3ConvHead(crop_px=448, **over)
    monkeypatch.setattr(model, "_make_backbone", lambda: _ColourBackbone())
    return model


def trained(monkeypatch, *args, **kwargs):
    model = build(monkeypatch, *args, **kwargs)
    arrays, facts = model.train("cpu")
    model.use_heads(arrays, {**facts, "file": "stored.npz"})
    model.load("cpu")
    return model


# -- the copies ------------------------------------------------------------- #
def _colour_at(crop, share):
    size = crop.shape[0]
    x, y = np.round(np.asarray(share) * size).astype(int)
    patch = crop[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].reshape(-1, 3)
    return int(((patch.mean(0) - PALETTE) ** 2).sum(-1).argmin())


@pytest.mark.parametrize("mirror", [False, True])
def test_a_mirrored_copy_swaps_the_paired_points(mirror):
    """The ears are different colours. As drawn, each name sits on its own; mirrored, the
    left ear's name must sit on what was the right ear, and an unpaired point on itself.
    """
    points = np.array(POSITIONS[0], float)
    frame, _body = _frame(POSITIONS[0])
    view = make_view(BBOX, (640, 480), 448, 16)
    partners = copies.partner_index(list(PAIR.names), PAIR.pairs)
    assert partners == [0, 2, 1]
    crop, targets = copies.render_copy(
        frame, view, points, copies.Change(angle=35.0, mirror=mirror, dx=0.03), partners
    )
    seen = [_colour_at(crop, t) for t in targets]
    assert seen == ([1, 3, 2] if mirror else [1, 2, 3])


def test_the_skeletons_pairs_reach_the_training_targets(monkeypatch):
    """The swap above, through the method's own training data: with ``left_ear`` and
    ``right_ear`` a pair, every mirrored copy's targets are swapped and no other's."""
    pytest.importorskip("torch")
    model = build(
        monkeypatch,
        examples=example_set(skeleton=PAIR),
        example_images=[_frame(p)[0] for p in POSITIONS],
    )
    grids, targets = model._training_data("cpu", None)
    changes = copies.draw_changes(3, model.head.recipe["copies"])
    mirrored = {c.mirror for row in changes for c in row}
    assert mirrored == {
        True,
        False,
    }, "the recipe must draw both for this to test anything"
    g = grids.shape[-1]
    for v, row in enumerate(changes):
        for i, change in enumerate(row):
            for point, own in enumerate((1, 2, 3)):
                x, y = (targets[v, i, point].numpy() * g).astype(int)
                expected = {2: 3, 3: 2}.get(own, own) if change.mirror else own
                around = grids[v, i, 1:4, max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
                assert int(around.float().sum((1, 2)).argmax()) + 1 == expected


def test_the_same_recipe_draws_the_same_copies():
    recipe = conv_head.RECIPE["copies"]
    first = copies.draw_changes(3, recipe)
    assert first == copies.draw_changes(3, recipe) and len(first) == recipe["count"]
    assert first[0] == [copies.Change()] * 3, "the first copy is the example itself"


# -- reading a map ----------------------------------------------------------- #
def test_a_place_is_the_center_of_the_probability_near_the_peak():
    torch = pytest.importorskip("torch")
    p = torch.zeros(1, 2, 20, 20)
    p[0, 0, 4, 5], p[0, 0, 4, 6] = 0.4, 0.2  # y, x: a little to the right of cell 5
    p[0, 0, 15, 12] = 0.4 - 1e-7
    p[0, 1, 0, 0] = 1.0  # a peak in the corner: the window is cut, not wrapped
    places, scores = training.read_points(p, radius=3, n_candidates=3)
    np.testing.assert_allclose(
        places[0, 0, 0], [(5.5 + 1 / 3) / 20, 4.5 / 20], atol=1e-6
    )
    np.testing.assert_allclose(scores[0, 0, :2], [0.6, 0.4], atol=1e-6)
    np.testing.assert_allclose(places[0, 0, 1], [12.5 / 20, 15.5 / 20], atol=1e-6)
    np.testing.assert_allclose(places[0, 1, 0], [0.5 / 20, 0.5 / 20], atol=1e-6)
    # nothing left to place is NaN in both, never a place at score 0
    assert np.isnan(places[0, 1, 1]).all() and np.isnan(scores[0, 1, 1])
    assert np.isnan(places[0, 0, 2]).all() and places.dtype == np.float32


# -- the convolutional head itself ------------------------------------------- #
def test_the_convolutional_head_maps_at_twice_the_grid_and_round_trips():
    torch = pytest.importorskip("torch")
    before = torch.random.get_rng_state()
    head = conv_head.build(8, 3).eval()
    maps = head(torch.zeros(2, 8, 14, 14))
    assert maps.shape == (2, 3, 28, 28)
    arrays = training.to_arrays([head])
    torch.random.set_rng_state(before)
    [again] = training.from_arrays(conv_head.CONV_HEAD, arrays, 8, 3, "cpu")
    assert torch.equal(torch.random.get_rng_state(), before), "loading draws no numbers"
    x = torch.randn(1, 8, 14, 14)
    assert torch.equal(again(x), head(x))


def test_the_recipe_is_version_1_and_names_its_head():
    """A changed recipe is version 2 (§26 *Keypoint heads*): change this with it."""
    recipe = conv_head.RECIPE
    assert (recipe["head"], recipe["version"]) == ("conv", 1)
    assert {k: v for k, v in recipe.items() if k not in ("head", "version")} == {
        "copies": {
            "count": 8,
            "seed": 8,
            "angle": [0, 360],
            "scale": [0.85, 1.15],
            "mirror": True,
            "shift": 0.06,
            "brightness": 18,
            "contrast": [0.8, 1.2],
        },
        "seeds": [0, 1, 2],
        "steps": 700,
        "batch": 24,
        "width": 192,
        "dropout": 0.2,
        "learning_rate": 2e-3,
        "weight_decay": 0.05,
        "warmup": 0.1,
        "target_sigma": 0.022,
        "readout_radius": 3,
    }


# -- the method --------------------------------------------------------------- #
def test_it_places_the_marked_dots_on_a_new_frame(monkeypatch):
    pytest.importorskip("torch")
    model = trained(monkeypatch)
    new_pts = [(230, 250), (330, 230), (420, 236)]
    frame, _body = _frame(new_pts)
    [result, none] = model.predict_batch(
        [
            InstanceFrame(3, 30, frame, {12: BBOX, 7: BBOX}, None),
            InstanceFrame(4, 40, frame, {}, None),
        ]
    )
    assert (result.frame_idx, result.t_ns, result.n) == (3, 30, 2)
    assert result.detection_row.tolist() == [7, 12] and result.track_id is None
    assert np.isnan(result.confidence).all()
    got = result.points[0] * np.array([640, 480])
    assert np.abs(got - np.array(new_pts)).max() < 16  # within one patch of each dot
    assert ((result.point_scores >= 0) & (result.point_scores <= 1)).all()
    assert result.candidates.shape == (2, 3, 5, 2)
    np.testing.assert_array_equal(result.candidates[:, :, 0], result.points)
    assert result.points.dtype == np.float32
    # a frame with no detection: zero rows, every column still shaped
    assert none.n == 0 and none.points.shape == (0, 3, 2)
    assert none.candidates.shape == (0, 3, 5, 2) and none.bbox.shape == (0, 4)


def test_one_example_and_a_single_point_are_enough_to_run(monkeypatch):
    pytest.importorskip("torch")
    one = Skeleton(names=("nose",))
    model = trained(
        monkeypatch,
        examples=example_set(POSITIONS[:1], skeleton=one),
        example_images=[_frame(POSITIONS[0])[0]],
    )
    [result] = model.predict_batch(
        [InstanceFrame(0, 0, _frame(POSITIONS[1])[0], {0: BBOX}, None)]
    )
    assert result.points.shape == (1, 1, 2) and np.isfinite(result.points).all()
    assert model.held_out_rows("cpu") == [], "nothing to hold out"


def test_a_point_no_example_shows_in_its_crop_is_never_placed(monkeypatch):
    """The set marks it, so the run's own check passes, but outside the animal's crop: no copy
    teaches it, and an untaught map's peak is noise that a cut-off would still have to stop.
    """
    pytest.importorskip("torch")
    far = [[p[0], p[1], (639, 2)] for p in POSITIONS]
    model = trained(
        monkeypatch,
        spec=small_spec(copies={**conv_head.RECIPE["copies"], "count": 1}),
        examples=example_set(far),
        example_images=[_frame(p)[0] for p in POSITIONS],
    )
    [result] = model.predict_batch(
        [InstanceFrame(0, 0, _frame(POSITIONS[1])[0], {0: BBOX}, None)]
    )
    assert np.isfinite(result.points[0, :2]).all()
    assert np.isnan(result.points[0, 2]).all() and np.isnan(result.point_scores[0, 2])
    assert np.isnan(result.candidates[0, 2]).all()


def test_an_example_set_with_no_point_in_any_crop_says_so(monkeypatch):
    pytest.importorskip("torch")
    far = [[(639, 2), (635, 2), (630, 2)]]
    model = build(
        monkeypatch,
        spec=small_spec(copies={**conv_head.RECIPE["copies"], "count": 1}),
        examples=example_set(far),
        example_images=[_frame(POSITIONS[0])[0]],
    )
    with pytest.raises(ValueError, match="nothing to train on"):
        model.train("cpu")


def test_load_never_trains(monkeypatch):
    model = build(monkeypatch)
    monkeypatch.setattr(model, "train", lambda *a: pytest.fail("load() trained"))
    with pytest.raises(RuntimeError, match="no trained heads for ex_01.*load_method"):
        model.load("cpu")
    with pytest.raises(ValueError, match="needs an example set"):
        DINOv3ConvHead().load("cpu")


def test_the_same_training_gives_the_same_heads(monkeypatch):
    """On one CPU, bit for bit; and nothing it draws leaks into the caller's generator."""
    torch = pytest.importorskip("torch")
    model = build(monkeypatch)
    state = torch.random.get_rng_state()
    first, facts = model.train("cpu")
    assert torch.equal(torch.random.get_rng_state(), state)
    torch.manual_seed(99)
    second, _facts = model.train("cpu")
    assert set(first) == set(second)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert facts["examples"] == 3 and facts["device"] == "cpu"
    assert (facts["head"], facts["recipe_version"]) == ("linear_for_tests", 1)


def test_the_key_moves_with_everything_the_heads_learn_from(monkeypatch):
    images = [_frame(p)[0] for p in POSITIONS]

    def key(**over):
        spec = over.pop("spec", None)
        over.setdefault("examples", example_set())
        over.setdefault("example_images", images)
        return build(monkeypatch, spec=spec, **over).training_key()

    same = key()
    assert key() == same
    assert key(examples=example_set(set_id="ex_09")) == same, "content, not its name"
    moved = [[(201, 240), *POSITIONS[0][1:]], *POSITIONS[1:]]
    other = images[:2] + [images[2].copy()]
    other[2][0, 0] = 255
    changed = {
        "a click": key(examples=example_set(moved)),
        "a pixel": key(example_images=other),
        "a point hidden": key(examples=example_set(hide={(1, "nose")})),
        "the pairs": key(examples=example_set(skeleton=PAIR)),
        "the version": key(spec=small_spec(version=2)),
        "the steps": key(spec=small_spec(steps=61)),
        "the size": key(variant="vit_base"),
    }
    assert same not in changed.values()
    assert len(set(changed.values())) == len(changed), changed


def test_training_reports_moving_progress_and_stops_when_told(monkeypatch):
    pytest.importorskip("torch")
    model = build(monkeypatch, spec=small_spec(steps=200))
    heard = []
    model.train("cpu", lambda *a: heard.append(a))
    stages = [stage for stage, _f, _d in heard]
    assert stages[0] == "reading the example frames"
    assert stages[-1] == "training the keypoint heads: head 2 of 2"
    fractions = [f for s, f, _d in heard if s.startswith("training")]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert len(set(fractions)) > 10, "a bar that jumps once a head reads as a hang"
    assert any("left" in detail for _s, _f, detail in heard)

    def stop(stage, _fraction, _detail):
        if stage.startswith("training"):
            raise OperationCancelled(stage)

    with pytest.raises(OperationCancelled):
        model.train("cpu", stop)


def test_held_out_examples_are_scored_by_heads_that_never_saw_them(monkeypatch):
    """Every visible click once, placed within a patch; and for a frame's fold, training is
    handed the other frames only."""
    pytest.importorskip("torch")
    model = build(monkeypatch)
    real, seen = training.fit, []

    def spy(spec, grids, points, **kwargs):
        seen.append(points[0].clone())
        return real(spec, grids, points, **kwargs)

    monkeypatch.setattr(training, "fit", spy)
    rows = model.held_out_rows("cpu")
    assert [(r["frame"], r["point"]) for r in rows] == [
        (i, n) for i in range(3) for n in DOTS.names
    ]
    assert max(r["error_px"] for r in rows) < 16
    assert all(0 <= r["score"] <= 1 and r["body_px"] > 0 for r in rows)
    every = model._training_data("cpu", None)[1][0]
    assert len(seen) == 3
    for fold, points in enumerate(seen):
        rest = [i for i in range(3) if i != fold]
        np.testing.assert_array_equal(points.numpy(), every[rest].numpy())


def test_what_the_method_declares():
    cls = KEYPOINT_MODELS["dinov3_conv_head"]
    assert cls is DINOv3ConvHead and cls.display_name == "DINOv3 convolutional head"
    assert cls.needs_examples and cls.per_detection and not cls.needs_mask
    assert cls.shares_weights_with == "dinov3_vit" and cls.n_candidates == 5
    spec = cls.score_spec
    assert (spec.low, spec.high, spec.default_cutoff) == (0.0, 1.0, 0.5)
    assert cls.matching == conv_head.RECIPE
    with pytest.raises(ValueError, match="multiple of 16"):
        cls(crop_px=450)
