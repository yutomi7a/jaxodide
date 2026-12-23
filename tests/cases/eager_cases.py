"""Eager primitives with Python scalars, and under jax_debug_nans; prints the results as JSON (last line of stdout).

Run with real JAX, or after `jaxodide.install()`; tests/test_compute.py compares the two.
"""
import json

import jax
import numpy as np
from jax import lax


def encode(value: object) -> object:
    array = np.asarray(value)
    return [str(array.dtype), list(array.shape), array.tobytes().hex(), str(jax.typeof(value))]


def attempt(function) -> object:
    try:
        return encode(function())
    except Exception as error:  # noqa: BLE001  (the error is the result)
        # JAX lists accepted dtypes from a set, in an order that varies between processes.
        return f"{type(error).__name__}: {str(error).splitlines()[0].split(' Accepted dtypes')[0]}"


values = jax.device_put(np.array([1.5, -0.0, 3.0], np.float32))
committed = jax.device_put(np.array([1, 2], np.int32), jax.devices()[0])
cases = {
    "array plus python float": lambda: lax.add(values, 2.5),
    "python floats": lambda: lax.mul(1.5, 2.0),
    "python ints": lambda: lax.div(7, -2),
    "python int and bool": lambda: lax.convert_element_type(True, np.int32),
    "numpy scalar": lambda: lax.sub(np.float32(1), values),
    "numpy int64 array": lambda: lax.neg(np.array([2**40, -3])),
    "committed stays committed": lambda: lax.add(committed, committed).committed,
    "uncommitted stays uncommitted": lambda: lax.add(values, values).committed,
    "empty": lambda: lax.max(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)),
    "abs of unsigned": lambda: lax.abs(np.array([1], np.uint8)),
}
results = {name: attempt(function) for name, function in cases.items()}
jax.config.update("jax_debug_nans", True)
results["debug_nans eager"] = attempt(lambda: lax.div(values * 0, values * 0))
results["debug_nans ok"] = attempt(lambda: lax.div(values, values + 1))
print(json.dumps(results))
