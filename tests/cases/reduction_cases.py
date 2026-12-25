"""Compute JAX's reductions (sum, product, max, min, and, or, xor, argmax, argmin) and cumulative sums in every
dtype, jitted and eager, and print the results as JSON (last line of stdout).

Run with real JAX, or after `jaxodide.install()`: tests/test_compute.py compares the values. Maxima, minima, the
bitwise reductions and the indices must be equal, -0.0 and NaN included; integer sums and products too (they wrap).
Float sums and products may differ in the order of their operations, within a bound given by "scale": the same
reduction in float64 NumPy on the magnitudes (for products, times the number of factors). Cumulative sums must be
equal: jaxodide adds in XLA's order, which differs from a running sum along axes longer than 16.
"""
import json

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax import lax

DTYPES_32 = ["float32", "bfloat16", "float16", "bool", "int8", "int16", "uint8", "uint16", "int32", "uint32"]
DTYPES_64 = ["float64", "int64", "uint64"]
random = np.random.default_rng(0)


def dtype_of(name: str) -> np.dtype:
    return np.dtype(ml_dtypes.bfloat16) if name == "bfloat16" else np.dtype(name)


def values(name: str, shape: tuple[int, ...], *, near_one: bool = False) -> np.ndarray:
    """Random values: floats around 0 (or around 1 in magnitude, for products), integers wide enough to wrap."""
    dtype = dtype_of(name)
    if dtype == np.bool_:
        return random.integers(0, 2, shape).astype(bool)
    if dtype.kind in "fV":
        if near_one:
            return (random.uniform(0.5, 2.0, shape) * random.choice([-1, 1], shape)).astype(dtype)
        return random.standard_normal(shape).astype(dtype)
    info = np.iinfo(dtype.name)  # by name, which ty can match to an overload
    return random.integers(max(info.min, -100), min(info.max, 100) + 1, shape).astype(dtype)


def edges(name: str) -> np.ndarray:
    """Rows with -0.0 and +0.0 in both orders, NaN, inf and ties (for integers and bool, ties)."""
    dtype = dtype_of(name)
    if dtype.kind in "fV":
        rows = [[-0.0, 0.0, -0.0, -0.0], [0.0, -0.0, -0.0, 0.0], [-0.0, -0.0, -0.0, -0.0], [1.0, np.nan, 3.0, np.nan],
                [np.inf, 2.0, np.nan, -np.inf], [-np.inf, -np.inf, 5.0, 5.0], [-1.0, 1.0, -1.0, 1.0],
                [np.inf, -np.inf, 1.0, 1.0]]
    elif dtype == np.bool_:
        rows = [[False, True, True, False], [False, False, False, False], [True, True, True, True]]
    else:
        info = np.iinfo(dtype.name)
        rows = [[2, 5, 5, 1], [info.min, info.max, info.min, 0], [info.max, info.max, 1, 1]]
    return np.array(rows, dtype)


def encode(value: object) -> object:
    array = np.asarray(value)
    return [str(array.dtype), list(array.shape), array.tobytes().hex()]


def run(function, *args, scale=None) -> dict:
    results = {}
    if scale is not None and np.dtype(args[0].dtype).kind in "fV":
        results["scale"] = encode(np.asarray(scale(np.abs(np.asarray(args[0]).astype(np.float64))), np.float64))
    for mode, callable_ in (("jit", jax.jit(function)), ("eager", function)):
        try:
            results[mode] = encode(callable_(*args))
        except Exception as error:  # noqa: BLE001  (the error is the result)
            results[mode] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"
    return results


def sum_scale(axes):
    return lambda magnitudes: magnitudes.sum(axis=axes)


def product_scale(axes):
    return lambda magnitudes: magnitudes.prod(axis=axes) * np.prod([magnitudes.shape[axis] for axis in axes])


def cases(names: list[str]) -> dict:
    results = {}
    add = results.__setitem__
    for name in names:
        dtype = dtype_of(name)
        is_bool = dtype == np.bool_
        cube = jax.device_put(values(name, (3, 40, 5)))
        factors = jax.device_put(values(name, (4, 6), near_one=True))
        edge = jax.device_put(edges(name))
        empty = jax.device_put(values(name, (0, 3)))
        for axes in ((1,), (0, 2), (0, 1, 2), ()):
            if not is_bool:
                add(f"reduce_sum {axes} {name}", run(lambda x, a=axes: lax.reduce_sum(x, a), cube, scale=sum_scale(axes)))
            add(f"reduce_max {axes} {name}", run(lambda x, a=axes: lax.reduce_max(x, a), cube))
            add(f"reduce_min {axes} {name}", run(lambda x, a=axes: lax.reduce_min(x, a), cube))
        if not is_bool:
            add(f"reduce_prod {name}", run(lambda x: lax.reduce_prod(x, (1,)), factors, scale=product_scale((1,))))
            add(f"reduce_sum edges {name}", run(lambda x: lax.reduce_sum(x, (1,)), edge, scale=sum_scale((1,))))
        add(f"reduce_max edges {name}", run(lambda x: lax.reduce_max(x, (1,)), edge))
        add(f"reduce_min edges {name}", run(lambda x: lax.reduce_min(x, (1,)), edge))
        for axis in (0, 1):
            add(f"argmax {axis} {name}", run(lambda x, a=axis: lax.argmax(x, a, np.int32), edge))
            add(f"argmin {axis} {name}", run(lambda x, a=axis: lax.argmin(x, a, np.int32), edge))
        add(f"argmax 3-d {name}", run(lambda x: lax.argmax(x, 1, np.int32), cube))
        for primitive in ("reduce_sum", "reduce_max", "reduce_min", "reduce_prod"):
            if is_bool and primitive in ("reduce_sum", "reduce_prod"):
                continue
            add(f"{primitive} empty {name}", run(lambda x, p=primitive: getattr(lax, p)(x, (0,)), empty))
            add(f"{primitive} empty rows {name}", run(lambda x, p=primitive: getattr(lax, p)(x, (1,)), empty))
        if dtype.kind in "biu":
            for primitive in ("reduce_and", "reduce_or", "reduce_xor"):
                add(f"{primitive} {name}", run(lambda x, p=primitive: getattr(lax, p)(x, (1,)), cube))
                add(f"{primitive} two axes {name}", run(lambda x, p=primitive: getattr(lax, p)(x, (0, 2)), cube))
                add(f"{primitive} edges {name}", run(lambda x, p=primitive: getattr(lax, p)(x, (1,)), edge))
                add(f"{primitive} empty {name}", run(lambda x, p=primitive: getattr(lax, p)(x, (0,)), empty))
        if not is_bool:  # cumsum takes numbers only
            long = jax.device_put(values(name, (2, 300)))  # 19 blocks of 16, so the blocks' sums are in blocks too
            for reverse in (False, True):
                direction = " reverse" if reverse else ""
                for axis in (0, 1, 2):
                    add(f"cumsum {axis}{direction} {name}",
                        run(lambda x, a=axis, r=reverse: lax.cumsum(x, a, reverse=r), cube))
                add(f"cumsum long{direction} {name}", run(lambda x, r=reverse: lax.cumsum(x, 1, reverse=r), long))
                for axis in (0, 1):
                    add(f"cumsum edges {axis}{direction} {name}",
                        run(lambda x, a=axis, r=reverse: lax.cumsum(x, a, reverse=r), edge))
                add(f"cumsum length 1{direction} {name}",
                    run(lambda x, r=reverse: lax.cumsum(x, 1, reverse=r), jax.device_put(edges(name)[:, :1])))
            add(f"cumsum empty {name}", run(lambda x: lax.cumsum(x, 0), empty))
            add(f"cumsum empty rows {name}", run(lambda x: lax.cumsum(x, 1), empty))
    return results


results = cases(DTYPES_32)
matrix = jax.device_put(values("float32", (6, 7)))
results["jnp.sum"] = run(jnp.sum, matrix, scale=sum_scale((0, 1)))
results["jnp.mean"] = run(lambda x: jnp.mean(x, axis=0), matrix, scale=lambda m: m.sum(axis=0) / 6)
results["jnp.max"] = run(lambda x: jnp.max(x, axis=1), matrix)
results["jnp.argmax"] = run(jnp.argmax, matrix)
results["jnp.all"] = run(lambda x: jnp.all(x > 0, axis=1), matrix)
results["jnp.any"] = run(lambda x: jnp.any(x > 1), matrix)
results["jnp.sum float16"] = run(jnp.sum, jax.device_put(values("float16", (300,))), scale=sum_scale((0,)))
results["jnp.cumsum"] = run(jnp.cumsum, matrix)
results["cumsum 5000"] = run(lambda x: lax.cumsum(x, 0), jax.device_put(values("float32", (5000,))))  # 3 levels
results["grad of a cumsum"] = run(jax.grad(lambda x: jnp.sum(jnp.cumsum(x, axis=1) * jnp.arange(7.0))), matrix)
results["grad of a sum"] = run(jax.grad(lambda x: jnp.sum(x ** 2 * jnp.arange(7.0))), matrix)
jax.config.update("jax_enable_x64", True)
results.update({f"x64 {name}": value for name, value in cases(DTYPES_64).items()})
results["x64 argmax int64"] = run(lambda x: lax.argmax(x, 1, np.int64), jax.device_put(edges("float64")))
print(json.dumps(results))
