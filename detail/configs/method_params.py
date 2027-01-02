"""Resolving a registry method's parameters against the model the method declares.

§20's query methods carry an opaque ``method_params`` dict (as §22's pose-clustering methods did
until they were removed) that the module never looks inside — the method's own ``config_model``
is what gives it types, bounds and defaults. Turning the raw dict into the resolved one is
therefore the same job for every method, and it is the place Tenet 9's rule applies: *the record
carries the value that was used, not the request that asked for one.*

**Unknown keys are refused, and that is the whole reason this is a function.** Pydantic
ignores extras by default, so ``model_validate({"durationmin": 2})`` returns a valid config
with the typo silently dropped — the parameter reads as accepted and the run uses the default.
That is indistinguishable from the defect this module exists to close (a knob a surface offers
and the run never receives), and it is exactly what a hand-typed
``--method-param name=value`` invites. The error names the method and lists what it does take.

**A ``True`` / ``False`` for a number is refused** for the same reason. Pydantic reads ``True``
as ``1`` in a number field, so a flag set on the wrong name runs at 1.0 with nothing said.

Trackers resolve their ``hyperparams`` here too (``core/protocols.Tracker``), naming themselves by
``tracker_id``: one door for every registry member's own settings.
"""

from typing import Any

from pydantic import BaseModel, ValidationError

from detail.configs.launch import hints_for
from detail.core.errors import UnknownSettingError


def resolve_method_params(
    method: Any, raw: dict | None, *, owner_id: str | None = None
) -> dict:
    """``raw`` validated against ``method.config_model``, with every default filled in.

    Args:
        method: the registered method (an instance or the class) declaring ``config_model``.
        raw: what a surface collected, or ``None`` for "nothing was set".
        owner_id: the name an error message gives the owner; its ``method_id`` when
            omitted (a tracker passes its ``tracker_id``).

    Returns:
        The resolved parameters, ready to be written into the run record.

    Raises:
        ValueError: if a key is not one of the method's parameters, a ``True`` /
            ``False`` is given for a number, or a value is out of the bounds the model
            declares. Each names the method, because a user picking a method from a
            registry has no other way to know whose parameter list they got wrong.
    """
    model_cls: type[BaseModel] = method.config_model
    method_id = owner_id or getattr(method, "method_id", model_cls.__name__)
    values = dict(raw or {})
    unknown = sorted(set(values) - set(model_cls.model_fields))
    if unknown:
        raise UnknownSettingError(
            f"{method_id} has no parameter(s) {unknown}; it takes "
            f"{sorted(model_cls.model_fields)}. "
            + " ".join(hints_for(model_cls, unknown))
        )
    flags = sorted(
        key
        for key, value in values.items()
        if isinstance(value, bool)
        and model_cls.model_fields[key].annotation is not bool
    )
    if flags:
        raise ValueError(
            f"{method_id} parameter(s) {flags} take a number, not true/false; "
            f"got {', '.join(f'{k}={values[k]}' for k in flags)}"
        )
    try:
        return model_cls.model_validate(values).model_dump()
    except ValidationError as exc:
        raise ValueError(f"{method_id} parameters are invalid: {exc}") from exc
