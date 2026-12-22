"""Every private JAX function, class and registry that jaxodide uses (ADR 0001, decision 2).

jaxodide reaches JAX's internals only through `get`, by the names in `INTERNALS`, so that moving to a new JAX
release is a list to work through: `install()` calls `check`, which raises one error naming every internal that is
missing or no longer the kind of object expected. It does not test behaviour; the tests do.
"""
from __future__ import annotations

import dataclasses
import importlib
from typing import Any, Literal

# "function" is anything callable that is not a class: JAX wraps many functions in caches (`util.cache`). "option" is
# one of JAX's configuration options, whose `value` is the setting in effect (`jax.enable_x64` contexts included).
Kind = Literal["function", "class", "dict", "option"]


@dataclasses.dataclass(frozen=True)
class Internal:
    """A private JAX object: where it is, what kind of object it must be, and what jaxodide uses it for."""

    module: str
    attribute: str
    kind: Kind
    use: str

    @property
    def path(self) -> str:
        return f"{self.module}.{self.attribute}"


INTERNALS: dict[str, Internal] = {
    "check_pspec": Internal("jax._src.named_sharding", "check_pspec", "function",
                            "NamedSharding's constructor checks its partition spec with it, as jaxlib's does"),
    "enable_x64": Internal("jax._src.config", "enable_x64", "option",
                           "batched_device_put narrows 64-bit values unless it is on, as jaxlib's does"),
}


def _is_kind(value: Any, kind: Kind) -> bool:
    if kind == "function":
        return callable(value) and not isinstance(value, type)
    if kind == "class":
        return isinstance(value, type)
    if kind == "option":
        return hasattr(value, "value") and not isinstance(value, type)
    return isinstance(value, dict)


def _find(internal: Internal) -> tuple[Any, str | None]:
    """The object and None, or None and what is wrong with it."""
    try:
        module = importlib.import_module(internal.module)
    except ImportError as error:
        return None, f"module {internal.module} cannot be imported ({error})"
    if not hasattr(module, internal.attribute):
        return None, "missing"
    value = getattr(module, internal.attribute)
    if not _is_kind(value, internal.kind):
        return None, f"expected a {internal.kind}, got {type(value).__name__}"
    return value, None


def problems(internals: dict[str, Internal] = INTERNALS) -> list[str]:
    """One line for each internal that is missing or not of its kind; empty when all fit."""
    lines = []
    for internal in internals.values():
        _, problem = _find(internal)
        if problem is not None:
            lines.append(f"{internal.path}: {problem} (used because {internal.use})")
    return lines


def check(jax_version: str) -> None:
    """Raise one ImportError that lists every internal that does not fit `jax_version`."""
    lines = problems()
    if lines:
        listing = "\n".join(f"- {line}" for line in lines)
        raise ImportError(f"jaxodide does not fit the internals of jax {jax_version}; these are missing or "
                          f"changed:\n{listing}")


_found: dict[str, Any] = {}


def get(name: str) -> Any:
    """The internal `name` of `INTERNALS`. Any: these are JAX's private objects, without types for ty."""
    if name not in _found:
        value, problem = _find(INTERNALS[name])
        if problem is not None:
            raise ImportError(f"{INTERNALS[name].path}: {problem}")
        _found[name] = value
    return _found[name]
