"""Running jitted computations as ONNX models (ADR 0001, decision 5).

Every computation JAX dispatches, eager primitives included, ends in `pjit._pjit_call_impl_python`, which would lower
the jaxpr to StableHLO and compile it with XLA. `install()` puts `call_impl` in its place: JAX's own
`_finalize_lojax` resolves the shardings (with JAX's errors) and prunes unused inputs as before lowering, the pruned
jaxpr is lowered to one ONNX model (`_lowering.py`), cached while JAX keeps the jaxpr, and run on onnxruntime
(onnxruntime-web in Pyodide). The results are JAX's own `ArrayImpl`s on the one CPU device.
"""
from __future__ import annotations

import weakref
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import _jax_internals, _lowering, _runtime
from ._array import ArrayImpl
from ._sharding import SingleDeviceSharding

STATS = {"lowerings": 0, "runs": 0}


class Model:
    """A closed jaxpr as an ONNX model, with the constants it passes on every call."""

    def __init__(self, jaxpr: Any) -> None:
        lowered = _lowering.lower(jaxpr)
        STATS["lowerings"] += 1
        self._session = _runtime.build_and_load(lowered.nodes, lowered.initializers, lowered.inputs,
                                                lowered.outputs)
        self._input_names = [name for name, _, _ in lowered.inputs]
        self._input_dtypes = [np.dtype(variable.aval.dtype) for variable in jaxpr.invars]
        self._consts = [np.asarray(const) for const in lowered.const_inputs]
        self._out_dtypes = lowered.out_dtypes

    def run(self, args: Sequence[Any]) -> list[np.ndarray]:
        values = list(self._consts)
        for arg, dtype in zip(args, self._input_dtypes, strict=True):
            values.append(_host_value(arg, dtype))
        feeds = {}
        for name, value in zip(self._input_names, values, strict=True):
            feeds[name] = value if value.dtype in _runtime.FEED_DTYPES else value.view(f"uint{8 * value.itemsize}")
        STATS["runs"] += 1
        outputs = self._session.run(feeds)
        results = []
        for output, dtype in zip(outputs, self._out_dtypes, strict=True):
            result = output if output.dtype == dtype else output.view(dtype)  # bfloat16 comes back as its bits
            result.flags.writeable = False
            results.append(result)
        return results


def _host_value(arg: Any, dtype: np.dtype) -> np.ndarray:
    if isinstance(arg, ArrayImpl):
        return arg._live_buffer("Array has been deleted.")
    return np.asarray(arg, dtype=dtype)


# id(jaxpr) -> (weak reference to the jaxpr, model). An entry goes when JAX drops its jaxpr (with the function it was
# traced from, or in `jax.clear_caches()`), so that the model and the constants the jaxpr holds go too. Sessions are
# bounded separately, by the runtime (`_runtime._SessionCache.MAX_SESSIONS`).
_models: dict[int, tuple[weakref.ref[Any], Model]] = {}


def model(jaxpr: Any) -> Model:
    key = id(jaxpr)
    entry = _models.get(key)
    if entry is not None and entry[0]() is jaxpr:
        return entry[1]
    built = Model(jaxpr)

    def forget(reference: weakref.ref[Any]) -> None:
        if key in _models and _models[key][0] is reference:  # not a newer entry under a reused id
            del _models[key]

    _models[key] = (weakref.ref(jaxpr, forget), built)
    return built


def call_impl(*args: Any, jaxpr: Any, in_shardings: Any, out_shardings: Any, in_layouts: Any, out_layouts: Any,
              donated_invars: Any, ctx_mesh: Any, name: str, keep_unused: bool, inline: bool,
              compiler_options_kvs: Any) -> tuple[list[Any], None, None, list[Any]]:
    """In place of `pjit._pjit_call_impl_python`: returns (outputs, executable, profiler, const args), with no XLA
    executable, so that JAX takes no C++ fast path."""
    convert_to_metaty = _jax_internals.get("convert_to_metaty")
    finalized = _jax_internals.get("finalize_lojax")(
        [convert_to_metaty(arg) for arg in args], jaxpr, in_shardings, out_shardings, in_layouts, out_layouts,
        donated_invars, keep_unused)
    if finalized.mut is not None:
        raise NotImplementedError("jaxodide cannot run jitted functions with mutable arrays (jax.new_ref) yet")
    kept = sorted(finalized.kept_var_idx)
    outputs = model(finalized.jaxpr).run([args[index] for index in kept])
    # As pxla decides it: outputs are committed when any sharding is specified, or inside a mesh.
    unspecified = _jax_internals.get("UnspecifiedValue")
    committed = not ctx_mesh.empty or any(not isinstance(sharding, unspecified) for sharding in
                                          (*finalized.in_shardings, *finalized.out_shardings))
    arrays = []
    for output, variable, sharding in zip(outputs, finalized.jaxpr.outvars, finalized.out_shardings, strict=True):
        if isinstance(sharding, unspecified):
            sharding = SingleDeviceSharding(_device())
        arrays.append(ArrayImpl._over(variable.aval, sharding, output, committed))
    _jax_internals.get("check_special")(f"jit({name})", arrays)
    return arrays, None, None, []


def _device() -> Any:
    import jax  # noqa: PLC0415  (installed by then)

    return jax.devices()[0]


def install() -> None:
    _jax_internals.replace("pjit_call_impl_python", call_impl)
