"""Training a keypoint head and reading points out of its maps, for any head's layers.

A head is a ``HeadSpec``: a function that builds the network and the recipe it is trained
with. It is trained with softmax cross-entropy against a small Gaussian on the marked place,
on examples where the point is marked visible only. ``torch`` is imported inside functions
(Tenet 13).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

#: Placements stored per point, best first (``temporal_decode`` chooses among them).
N_CANDIDATES = 5
#: Less probability than this left on the whole map is no candidate at all.
_MIN_MASS = 1e-6
#: How often a training step reports: reading the loss waits for the device, so the count a
#: person sees is work done, not work queued.
_REPORT_EVERY = 10


@dataclass(frozen=True)
class HeadSpec:
    """One kind of head: ``build(channels, n_points)`` gives its untrained network (one map
    per point, any size), ``recipe`` what it is trained with (``conv_head.RECIPE``)."""

    recipe: dict
    build: Callable[[int, int], object]


@contextlib.contextmanager
def _seeded(seed: int, device):
    """Torch's generators seeded for the block and put back afterwards."""
    import torch

    cuda = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(seed)
        yield


def fit(
    spec: HeadSpec,
    grids,
    points,
    *,
    seed: int,
    device: str,
    steps: int | None = None,
    on_step: Callable[[int, int], None] | None = None,
):
    """One trained head, in eval mode on ``device``.

    Args:
        grids: ``(copies, examples, C, g, g)`` patch features, on the CPU.
        points: ``(copies, examples, K, 2)`` targets as shares of the crop; NaN, or off the
            crop, teaches nothing.
        seed: Draws the first weights, the batches and the dropout.
        steps: Training steps; the recipe's when None.
        on_step: Hears ``(done, steps)`` as steps finish. May raise to stop the training.

    Raises:
        RuntimeError: The loss stopped being a number.
    """
    import torch

    recipe = spec.recipe
    where = torch.device(device)
    steps = int(recipe["steps"] if steps is None else steps)
    n_copies, n = grids.shape[:2]
    points = points.float()
    sigma = recipe["target_sigma"]
    with torch.inference_mode(False), torch.enable_grad(), _seeded(seed, where):
        head = spec.build(grids.shape[2], points.shape[2]).to(where)
        optimizer = torch.optim.AdamW(
            head.parameters(),
            lr=recipe["learning_rate"],
            weight_decay=recipe["weight_decay"],
        )
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            recipe["learning_rate"],
            total_steps=steps,
            pct_start=recipe["warmup"],
        )
        for step in range(steps):
            i = torch.randint(n, (recipe["batch"],))
            v = torch.randint(n_copies, (recipe["batch"],))
            x = grids[v, i].to(where).float()
            p = points[v, i].to(where)
            teaches = (
                torch.isfinite(p[..., 0]) & (p > 0).all(-1) & (p < 1).all(-1)
            )  # NaN compares False
            p = p.nan_to_num(0)
            maps = head(x)
            cells = maps.shape[-1]
            centers = (torch.arange(cells, device=where) + 0.5) / cells
            across = (centers[None, None, None] - p[..., :1, None]) ** 2
            down = (centers[None, None, :, None] - p[..., 1:, None]) ** 2
            target = torch.exp(-(across + down) / (2 * sigma**2))
            target = target / target.sum((2, 3), keepdim=True).clamp(min=1e-6)
            log_p = maps.flatten(2).log_softmax(-1).view_as(maps)
            loss = -(target * log_p).sum((2, 3))
            # A batch can hold no visible point at all (few examples, few marks).
            loss = (loss * teaches).sum() / teaches.sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            done = step + 1
            if done % _REPORT_EVERY == 0 or done == steps:
                if not math.isfinite(loss.item()):
                    raise RuntimeError(
                        f"training the keypoint head failed: the loss is not a number at "
                        f"step {done} of {steps} (seed {seed}, {device})"
                    )
                if on_step is not None:
                    on_step(done, steps)
    return head.eval()


def probability(heads: Sequence, grids):
    """The heads' averaged probability over each point's map: ``(N, K, G, G)``, sums to 1."""
    import torch

    x = grids.float()
    with torch.inference_mode():
        total = None
        for head in heads:
            maps = head(x)
            p = maps.flatten(2).softmax(-1).view_as(maps)
            total = p if total is None else total + p
        p = (total / len(heads)).clamp(min=1e-9)
        return p / p.sum((2, 3), keepdim=True)


def read_points(
    p, radius: int, n_candidates: int = N_CANDIDATES
) -> tuple[np.ndarray, np.ndarray]:
    """Places and scores from ``(N, K, G, G)`` probabilities, best first.

    A place is the average position of the probability within ``radius`` cells of the
    map's peak, as a share of the crop; its score is the probability found there. The next
    candidate is read the same way once that probability is taken out of the map. Returns
    ``(N, K, n, 2)`` and ``(N, K, n)`` float32 arrays, NaN where nothing is left to place.
    """
    import torch

    with torch.inference_mode():
        p = p.clone()
        n, k, g, _ = p.shape
        cells = torch.arange(g, device=p.device)
        places, scores = [], []
        for _rank in range(n_candidates):
            peak = p.flatten(2).argmax(-1)
            y, x = peak // g, peak % g
            near_y = (cells - y[..., None]).abs() <= radius
            near_x = (cells - x[..., None]).abs() <= radius
            near = p * near_y[..., :, None] * near_x[..., None, :]
            mass = near.sum((2, 3))
            safe = mass.clamp(min=1e-9)
            px = (near.sum(2) * (cells + 0.5)).sum(-1) / safe / g
            py = (near.sum(3) * (cells + 0.5)).sum(-1) / safe / g
            place = torch.stack([px, py], -1)
            empty = mass < _MIN_MASS
            place[empty] = float("nan")
            scores.append(mass.masked_fill(empty, float("nan")))
            places.append(place)
            p = p - near
        out = torch.stack(places, 2).float().cpu().numpy()
        return out, torch.stack(scores, 2).float().cpu().numpy()


def to_arrays(heads: Sequence) -> dict[str, np.ndarray]:
    """The heads' weights as named numpy arrays (``head_0/0.weight`` …)."""
    return {
        f"head_{i}/{name}": tensor.detach().cpu().numpy()
        for i, head in enumerate(heads)
        for name, tensor in head.state_dict().items()
    }


def from_arrays(
    spec: HeadSpec,
    arrays: dict[str, np.ndarray],
    channels: int,
    n_points: int,
    device: str,
) -> list:
    """The heads :func:`to_arrays` wrote, in eval mode on ``device``."""
    import torch

    by_head: dict[int, dict] = {}
    for key, value in arrays.items():
        which, name = key.split("/", 1)
        by_head.setdefault(int(which.removeprefix("head_")), {})[name] = (
            torch.from_numpy(np.array(value))
        )
    heads = []
    for _i, state in sorted(by_head.items()):
        # Its first weights are replaced at once, so leave the global generator alone.
        with torch.random.fork_rng(devices=[]):
            head = spec.build(channels, n_points)
        head.load_state_dict(state)
        heads.append(head.to(torch.device(device)).eval())
    return heads
