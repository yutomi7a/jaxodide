"""Compute dot_general (jnp.dot, matmul, einsum, lax.dot_general) in several dtypes and layouts, jitted and eager,
and print the results as JSON (last line of stdout).

Run with real JAX, or after `jaxodide.install()`: tests/test_compute.py compares the values. Integer results must be
equal (including products that wrap around); float results may differ in the order of summation.
"""
import json

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import numpy.typing
from jax import lax

random = np.random.default_rng(0)


def array(shape: tuple[int, ...], dtype_like: numpy.typing.DTypeLike) -> jax.Array:
    dtype = np.dtype(dtype_like)
    if dtype == np.bool_:
        values = random.integers(0, 2, shape).astype(bool)
    elif np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype.name)  # by name, which ty can match to an overload
        values = random.integers(max(info.min, -100), min(info.max, 100) + 1, shape).astype(dtype)  # products wrap
    else:
        values = random.standard_normal(shape).astype(dtype)
    return jax.device_put(values)


def encode(value: object) -> object:
    result = np.asarray(value)
    return [str(result.dtype), list(result.shape), result.tobytes().hex()]


def run(function, numpy_function, *args) -> dict:
    """The results, jitted and eager, and for float results the scale of their rounding errors: `numpy_function`,
    the same contraction in NumPy, in float64 on the magnitudes of the arguments (the sum of the products'
    magnitudes)."""
    results = {}
    if np.dtype(args[0].dtype).kind in "fV":
        magnitudes = [np.abs(np.asarray(arg).astype(np.float64)) for arg in args]
        results["scale"] = encode(np.asarray(numpy_function(*magnitudes), np.float64))
    for mode, callable_ in (("jit", jax.jit(function)), ("eager", function)):
        try:
            results[mode] = encode(callable_(*args))
        except Exception as error:  # noqa: BLE001  (the error is the result)
            results[mode] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"
    return results


def cases(dtypes: list[numpy.typing.DTypeLike]) -> dict:
    results = {}
    for dtype in dtypes:
        name = np.dtype(dtype).name
        results[f"matrix matrix {name}"] = run(jnp.dot, np.dot, array((4, 5), dtype), array((5, 3), dtype))
        results[f"matrix vector {name}"] = run(jnp.dot, np.dot, array((4, 5), dtype), array((5,), dtype))
        results[f"vector vector {name}"] = run(jnp.dot, np.dot, array((7,), dtype), array((7,), dtype))
        results[f"batched matmul {name}"] = run(jnp.matmul, np.matmul, array((2, 4, 5), dtype), array((2, 5, 3), dtype))
        results[f"broadcast matmul {name}"] = run(jnp.matmul, np.matmul, array((2, 1, 4, 5), dtype), array((3, 5, 2), dtype))
        results[f"einsum {name}"] = run(lambda x, y: jnp.einsum("ibjk,jkbl->bil", x, y),
                                        lambda x, y: np.einsum("ibjk,jkbl->bil", x, y), array((3, 2, 4, 5), dtype), array((4, 5, 2, 6), dtype))
        results[f"outer {name}"] = run(lambda x, y: lax.dot_general(x, y, (((), ()), ((), ()))),
                                       np.multiply.outer, array((3,), dtype), array((2, 2), dtype))
        results[f"empty contraction {name}"] = run(jnp.dot, np.dot, array((3, 0), dtype), array((0, 2), dtype))
        results[f"empty rows {name}"] = run(jnp.dot, np.dot, array((0, 4), dtype), array((4, 2), dtype))
    return results


results = cases([np.float32, np.float16, ml_dtypes.bfloat16, np.int8, np.int16, np.uint8, np.int32, np.uint32,
                 np.bool_])
results["bfloat16 to float32"] = run(lambda x, y: lax.dot(x, y, preferred_element_type=np.float32),
                                     np.dot, array((4, 5), ml_dtypes.bfloat16), array((5, 3), ml_dtypes.bfloat16))
results["int8 to int32"] = run(lambda x, y: lax.dot(x, y, preferred_element_type=np.int32),
                               np.dot, array((4, 5), np.int8), array((5, 3), np.int8))
results["large"] = run(jnp.dot, np.dot, array((64, 300), np.float32), array((300, 32), np.float32))
jax.config.update("jax_enable_x64", True)
results.update({f"x64 {name}": value for name, value in cases([np.float64, np.int64, np.uint64]).items()})
print(json.dumps(results))
