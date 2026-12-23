"""Move data with JAX's data movement primitives in every dtype, jitted and eager, and print the results as JSON (last
line of stdout).

Run with real JAX, or after `jaxodide.install()`: tests/test_compute.py compares the bytes, which must be equal (data
movement keeps the bits of -0.0 and NaN). The cases include empty arrays, start indices that XLA clamps (negative
and too large), and negative and interior padding.
"""
import json

import jax
import ml_dtypes
import numpy as np
from jax import lax

DTYPES_32 = ["float32", "bfloat16", "float16", "bool", "int8", "int16", "uint16", "int32", "uint32"]
DTYPES_64 = ["float64", "int64", "uint64"]


def dtype_of(name: str) -> np.dtype:
    return np.dtype(ml_dtypes.bfloat16) if name == "bfloat16" else np.dtype(name)


def values(name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Distinct values, with -0.0 and NaN among the floats."""
    dtype = dtype_of(name)
    count = int(np.prod(shape))
    if dtype == np.bool_:
        return (np.arange(count) % 3 == 0).reshape(shape)
    result = (np.arange(count) + 1).astype(dtype)
    if dtype.kind in "fV" and count > 2:
        result[1], result[2] = -0.0, np.nan
    return result.reshape(shape)


def encode(value: object) -> object:
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    array = np.asarray(value)
    return [str(array.dtype), list(array.shape), array.tobytes().hex()]


def run(function, *args) -> dict:
    results = {}
    for mode, callable_ in (("jit", jax.jit(function)), ("eager", function)):
        try:
            results[mode] = encode(callable_(*args))
        except Exception as error:  # noqa: BLE001  (the error is the result)
            results[mode] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"
    return results


def cases(dtype_names: list[str]) -> dict:
    results = {}
    for name in dtype_names:
        dtype = dtype_of(name)
        cube, empty, column = (jax.device_put(values(name, shape)) for shape in ((2, 3, 4), (0, 3), (3, 1)))
        vector, single = jax.device_put(values(name, (3,))), jax.device_put(values(name, (1, 3, 1)))
        pad_value = jax.device_put(np.array(values(name, (5,))[-1]))
        update = jax.device_put(values(name, (1, 2, 2))[::-1].copy())
        index = jax.device_put(np.int32(1))
        add = results.__setitem__
        if name != "bool":  # JAX rejects iota of bool
            add(f"iota {name}", run(lambda: lax.iota(dtype, 5)))
            add(f"broadcasted_iota {name}", run(lambda: lax.broadcasted_iota(dtype, (2, 3), 0)))
            add(f"broadcasted_iota 1 {name}", run(lambda: lax.broadcasted_iota(dtype, (2, 3), 1)))
        add(f"broadcast_in_dim {name}", run(lambda x: lax.broadcast_in_dim(x, (2, 3), (1,)), vector))
        add(f"broadcast_in_dim column {name}", run(lambda x: lax.broadcast_in_dim(x, (3, 4), (0, 1)), column))
        add(f"broadcast_in_dim scalar {name}", run(lambda x: lax.broadcast_in_dim(x, (2, 2), ()), pad_value))
        add(f"reshape {name}", run(lambda x: lax.reshape(x, (4, 6)), cube))
        add(f"reshape flat {name}", run(lambda x: lax.reshape(x, (24,)), cube))
        add(f"reshape empty {name}", run(lambda x: lax.reshape(x, (3, 0)), empty))
        add(f"squeeze {name}", run(lambda x: lax.squeeze(x, (0, 2)), single))
        add(f"transpose {name}", run(lambda x: lax.transpose(x, (2, 0, 1)), cube))
        add(f"transpose empty {name}", run(lambda x: lax.transpose(x, (1, 0)), empty))
        add(f"concatenate {name}", run(lambda x: lax.concatenate([x, x[::-1]], 1), cube))
        add(f"concatenate empty {name}", run(lambda x, y: lax.concatenate([x, y, x], 0), empty,
                                             jax.device_put(values(name, (2, 3)))))
        add(f"slice {name}", run(lambda x: lax.slice(x, (0, 1, 0), (2, 3, 4), (1, 1, 3)), cube))
        add(f"index {name}", run(lambda x: x[1, :, 2], cube))
        add(f"reversed index {name}", run(lambda x: x[:, ::-1], cube))
        add(f"rev {name}", run(lambda x: lax.rev(x, (0, 2)), cube))
        add(f"split {name}", run(lambda x: lax.split(x, (1, 0, 3), 2), cube))
        add(f"pad {name}", run(lambda x, v: lax.pad(x, v, [(1, 2, 0), (0, 0, 1), (-1, 1, 2)]), cube, pad_value))
        add(f"pad crop {name}", run(lambda x, v: lax.pad(x, v, [(-1, 0, 0), (-1, -1, 0), (0, -3, 0)]), cube,
                                    pad_value))
        add(f"pad empty {name}", run(lambda x, v: lax.pad(x, v, [(1, 1, 2), (0, 1, 1)]), empty, pad_value))
        for start in (1, -1, 5):
            add(f"dynamic_slice {start} {name}",
                run(lambda x, s=start: lax.dynamic_slice(x, (s, 0, 2), (1, 2, 2)), cube))
            add(f"dynamic_update_slice {start} {name}",
                run(lambda x, u, s=start: lax.dynamic_update_slice(x, u, (s, 1, s)), cube, update))
        add(f"dynamic_slice traced index {name}",
            run(lambda x, i: lax.dynamic_slice(x, (i, i, i), (1, 2, 3)), cube, index))
        add(f"dynamic_index {name}", run(lambda x, i: x[i], cube, index))
    return results


results = cases(DTYPES_32)
jax.config.update("jax_enable_x64", True)
results.update({f"x64 {name}": value for name, value in cases(DTYPES_64).items()})
results["x64 dynamic_slice int64 index"] = run(
    lambda x, i: lax.dynamic_slice(x, (i,), (2,)), jax.device_put(np.arange(5.0)), jax.device_put(np.int64(4)))
print(json.dumps(results))
