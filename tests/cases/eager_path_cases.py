"""Which way jaxodide computes: print as JSON (last line of stdout) how many eager primitives NumPy evaluated and how
many ONNX models ran, for eager primitives, a jitted function, and eager primitives that go to JAX's dispatch.

Run after `jaxodide.install()` only (tests/test_compute.py).
"""
import json

import jax
import numpy as np
from jax import lax

from jaxodide import _eager, _execute

values = jax.device_put(np.array([1.0, 2.0], np.float32))


def counted(function) -> dict:
    numpy_before, runs_before = _eager.STATS["numpy"], _execute.STATS["runs"]
    function()
    return {"numpy": _eager.STATS["numpy"] - numpy_before, "onnx runs": _execute.STATS["runs"] - runs_before}


def under_debug_nans() -> None:
    with jax.debug_nans(True):
        lax.add(values, values)


results = {
    "eager": counted(lambda: lax.mul(lax.add(values, 1.0), values)),
    "jit": counted(lambda: jax.jit(lambda x: lax.mul(lax.add(x, 1.0), x))(values)),
    "debug_nans": counted(under_debug_nans),
}
print(json.dumps(results))
