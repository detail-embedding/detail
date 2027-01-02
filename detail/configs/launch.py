"""The one check that a launch names only settings its run type has (issue #301).

A run is launched from a plain dict, and a pydantic model ignores a key it does not declare, so
a misspelled or misplaced setting used to be dropped and the default used, with nothing said.
Worse, the run record of a batch stored the dict as it was passed, so it listed a setting that
never ran.

**One complete list per run type.** Each registered module names its ``launch_model``: its
``config_model`` (what the forms, the CLI help and the parameter pages read) plus every other
key its code uses. Some of those are a person's to pass (a prompt, a compute target); the ones
built with :func:`filled_in` are written by Detail itself, over whatever was passed. So passing
one is refused too: accepted, it would be one more setting that did nothing. The exception is a
key a saved run's settings carry (``relaunched=True``), which is accepted so that those settings
can be launched again as they are, and resolved again. None is offered in a message.

**Checked where a launch starts, never where a saved run is read.** ``Experiment.run_processing``,
``Experiment.run_analysis``, ``Recording.run``, a comparison, an export, a quick tool and a
stream import each call this before anything is written. A retry, *Start from* and the
coordinator read stored settings, which may hold a key from another version of Detail, and read
past it (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*). :func:`known_settings` is
that second reading of the same list.

**Names only.** Types, bounds and everything that needs the recording stay in ``validate()``.

The guard that the lists are complete is ``tests/configs/test_launch_settings.py``: it reads
the source of every run type and fails when the code uses a key its list does not have.
"""

import typing
from collections.abc import Collection
from collections.abc import Iterator
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel
from pydantic import Field

from detail.core.errors import UnknownSettingError
from detail.core.names import closest

#: ``{slot: {owner id: its model}}``: the settings a run type carries for something chosen from
#: a registry (a tracker's ``hyperparams``, a method's ``method_params``). Their owner checks
#: them; here they only say where a setting passed at the wrong level belongs.
OwnedSettings = Mapping[str, Mapping[str, type[BaseModel]]]


_FILLED_IN = "filled_in"
_REFUSED = "refused"
_RELAUNCHED = "relaunched"


def filled_in(description: str, *, relaunched: bool = False) -> Any:
    """A launch-model field Detail writes itself, never one a person is told to pass.

    Args:
        description: what it holds.
        relaunched: the settings a saved run stores carry it, so a launch accepts it.
    """
    kind = _RELAUNCHED if relaunched else _REFUSED
    return Field(None, description=description, json_schema_extra={_FILLED_IN: kind})


def _filled_in(field) -> str | None:
    """How a launch treats a field Detail writes itself; ``None`` for a person's."""
    return (field.json_schema_extra or {}).get(_FILLED_IN)


def offered(model: type[BaseModel]) -> list[str]:
    """The settings of ``model`` a person may pass, in the order it declares them."""
    return [n for n, f in model.model_fields.items() if _filled_in(f) is None]


def _nested_model(annotation: Any) -> type[BaseModel] | None:
    """The model inside ``Model``, ``Model | None`` or ``list[Model]``, else ``None``."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in typing.get_args(annotation):
        found = _nested_model(arg)
        if found is not None:
            return found
    return None


def _mappings(value: Any, path: str) -> Iterator[tuple[str, Mapping]]:
    """Each mapping ``value`` holds, with the path a message names it by."""
    if isinstance(value, Mapping):
        yield path, value
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            if isinstance(item, Mapping):
                yield f"{path}[{index}]", item


def _unknown(
    model: type[BaseModel], values: Mapping, also: Collection[str], path: str = ""
) -> Iterator[tuple[str, str, type[BaseModel]]]:
    """``(path, key, model)`` for every key the model at its level does not take."""
    for key, value in values.items():
        field = model.model_fields.get(key)
        if field is None or _filled_in(field) == _REFUSED:
            if key not in also:
                yield path, str(key), model
            continue
        nested = _nested_model(field.annotation)
        if nested is not None:
            where = f"{path}.{key}" if path else key
            for item_path, item in _mappings(value, where):
                yield from _unknown(nested, item, (), item_path)


def _places(
    model: type[BaseModel], owned: OwnedSettings, prefix: str = ""
) -> Iterator[tuple[str, type[BaseModel]]]:
    """Every level a setting can sit at: ``""`` for the top, else the key it sits inside."""
    yield prefix, model
    for name, field in model.model_fields.items():
        nested = _nested_model(field.annotation)
        if nested is not None:
            yield from _places(nested, {}, f"{prefix}.{name}" if prefix else name)
    for slot, owners in owned.items():
        for owner in owners.values():
            yield slot, owner


def _hint(
    key: str, here: type[BaseModel], root: type[BaseModel], owned: OwnedSettings
) -> str:
    """What to do about ``key``: where it went, the spelling meant, or what is taken."""
    retired = getattr(here, "retired_settings", {}).get(key)
    if retired is not None:
        return retired
    if key in here.model_fields:
        return "Detail fills it in itself. Leave it out."
    others = [(at, m) for at, m in _places(root, owned) if m is not here]
    for at, model in others:
        if key in offered(model):
            return (
                f"It belongs inside {at!r}." if at else "It belongs at the top level."
            )
    near = closest(key, offered(here))
    if near is not None:
        return f"Did you mean {near!r}?"
    for at, model in others:
        near = closest(key, offered(model))
        if near is not None:
            where = f"inside {at!r}" if at else "at the top level"
            return f"Did you mean {near!r}, {where}?"
    return f"It takes: {', '.join(offered(here)) or 'none'}."


def hints_for(model: type[BaseModel], unknown: Collection[str]) -> list[str]:
    """What to do about each name ``model`` does not have, for a caller whose message
    already lists what it takes: a retired setting's replacement, or the spelling meant.
    """
    retired = getattr(model, "retired_settings", {})
    hints = []
    for key in unknown:
        near = closest(key, offered(model))
        if key in retired:
            hints.append(retired[key])
        elif near is not None:
            hints.append(f"Did you mean {near!r}?")
    return hints


def refuse_unknown_settings(
    what: str,
    model: type[BaseModel],
    values: Mapping,
    *,
    also: Collection[str] = (),
    owned: OwnedSettings | None = None,
) -> None:
    """Refuse a setting ``model`` does not have, at any level, naming every one of them.

    Args:
        what: what is being launched, as the message names it (``"detection"``).
        model: the complete list of settings.
        values: the settings as passed.
        also: further top-level keys this launch takes that no model declares.
        owned: the settings of whatever the run type picks from a registry, so that one
            passed at the wrong level is told where it goes.

    Raises:
        UnknownSettingError: naming each unknown setting, where it is, and what was meant.
    """
    problems = [
        f"{what} has no setting {key!r}"
        + (f" in {path}" if path else "")
        + f". {_hint(key, here, model, owned or {})}"
        for path, key, here in _unknown(model, values, also)
    ]
    if problems:
        raise UnknownSettingError(" ".join(problems))


def known_settings(model: type[BaseModel], values: Mapping) -> dict:
    """``values`` without the keys a launch would refuse, at any level: how stored settings,
    which another version of Detail may have written, are read."""
    kept = {}
    for key, value in values.items():
        field = model.model_fields.get(key)
        if field is None or _filled_in(field) == _REFUSED:
            continue
        nested = _nested_model(field.annotation)
        if nested is not None and isinstance(value, Mapping):
            value = known_settings(nested, value)
        elif nested is not None and isinstance(value, (list, tuple)):
            value = [
                known_settings(nested, v) if isinstance(v, Mapping) else v
                for v in value
            ]
        kept[key] = value
    return kept
