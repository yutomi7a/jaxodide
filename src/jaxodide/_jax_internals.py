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
    "explicit_x64_dtypes": Internal("jax._src.config", "explicit_x64_dtypes", "option",
                                    "decompositions are traced with it set to allow, so that the float64 values of a "
                                    "jaxpr (lgamma's, with x64 off) stay float64, as JAX's own lgamma sets it"),
    "pjit_call_impl_python": Internal("jax._src.pjit", "_pjit_call_impl_python", "function",
                                      "every jitted computation ends there, to be lowered to StableHLO and compiled; "
                                      "jaxodide replaces it with its own lowering to ONNX"),
    "finalize_lojax": Internal("jax._src.pjit", "_finalize_lojax", "function",
                               "it resolves a jitted call's shardings (with JAX's errors) and prunes unused inputs, "
                               "as before lowering"),
    "convert_to_metaty": Internal("jax._src.pjit", "convert_to_metaty", "function",
                                  "it gives the argument types that _finalize_lojax takes"),
    "UnspecifiedValue": Internal("jax._src.sharding_impls", "UnspecifiedValue", "class",
                                 "a jitted call's outputs are committed unless every sharding is unspecified"),
    "check_special": Internal("jax._src.dispatch", "check_special", "function",
                              "it checks results for NaN and inf under jax_debug_nans / jax_debug_infs"),
    "Literal": Internal("jax._src.core", "Literal", "class", "the literals of a jaxpr become constants of the model"),
    "xla_primitive_callable": Internal("jax._src.dispatch", "xla_primitive_callable", "function",
                                       "eager primitives are evaluated by the jitted function it gives; jaxodide "
                                       "puts its NumPy path in front of it"),
    "needs_check_special": Internal("jax._src.dispatch", "needs_check_special", "function",
                                    "under jax_debug_nans / jax_debug_infs, eager primitives go to JAX's dispatch"),
    "integer_pow": Internal("jax._src.lax.lax", "_integer_pow", "function",
                            "JAX lowers integer_pow to it (mlir.lower_fun) for exponents other than -1, 1, 2 and 3"),
    "gather_fill": Internal("jax._src.lax.slicing", "_gather_fill", "function",
                            "JAX lowers gather in FILL_OR_DROP mode to it (mlir.lower_fun): a clamped gather, masked "
                            "with the fill value"),
    "polynomial_lower": Internal("jax._src.lax.lax", "polynomial_lower", "function",
                                 "JAX lowers polynomial to it (mlir.lower_fun): Horner's rule with fmuladd for floats, "
                                 "a scan for more than 8 coefficients"),
    "logistic_impl": Internal("jax._src.lax.lax", "logistic_impl", "function",
                              "JAX lowers logistic to it (mlir.lower_fun) on the CPU: 1 / (1 + exp(-x)), or in "
                              "float16 a form that keeps exp from overflowing"),
    "lgamma_impl": Internal("jax._src.lax.lgamma", "lgamma_impl", "function",
                            "JAX's lgamma algorithm; jaxlib's cpu_lgamma_ffi gives the same bits as it gives with "
                            "use_f64_for_f32=True, JAX's fallback lowering for the CPU"),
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


def replace(name: str, value: Any) -> None:
    """Put `value` in place of the internal `name` of `INTERNALS`, in its module; `get(name)` still gives JAX's."""
    get(name)  # raises if it is missing or changed, and keeps JAX's own
    internal = INTERNALS[name]
    setattr(importlib.import_module(internal.module), internal.attribute, value)


def get(name: str) -> Any:
    """The internal `name` of `INTERNALS`. Any: these are JAX's private objects, without types for ty."""
    if name not in _found:
        value, problem = _find(INTERNALS[name])
        if problem is not None:
            raise ImportError(f"{INTERNALS[name].path}: {problem}")
        _found[name] = value
    return _found[name]
