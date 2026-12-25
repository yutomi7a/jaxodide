"""Compute JAX's elementwise primitives on edge values in every dtype, jitted and eager, and print the results as JSON
(last line of stdout).

Run with real JAX, or after `jaxodide.install()`: tests/test_compute.py compares the bytes, which must be equal apart
from the documented differences. Binary primitives take every pair of edge values (0, -0, inf, nan, the integer
limits, so also x / 0 and INT_MIN / -1); shifts take amounts up to twice the width, and negative ones; bitcasts go to
every dtype of the same width and to and from bytes. Subnormals are left out here: XLA's CPU backend flushes them to
zero.
"""
import json

import jax
import ml_dtypes
import numpy as np
from jax import lax

FLOATS = [0.0, -0.0, 1.0, -1.0, 0.5, -1.5, 2.5, 7.0, -7.0, 1e-30, 3e38, -3e38, np.inf, -np.inf, np.nan]
SMALL = ["int8", "int16", "uint8", "uint16", "float16", "bfloat16"]
DTYPES_32 = ["float32", "int32", "uint32", *SMALL]
DTYPES_64 = ["float64", "int64", "uint64"]


def edge_values(dtype_name: str) -> np.ndarray:
    dtype = np.dtype(ml_dtypes.bfloat16 if dtype_name == "bfloat16" else dtype_name)
    if dtype == np.bool_:
        return np.array([False, True])
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype_name)  # by name, which ty can match to an overload
        values = [0, 1, 2, 7, 100, info.max, info.max - 1]
        if info.min < 0:
            values += [-1, -7, info.min, info.min + 1]
        return np.array(values, dtype)
    with np.errstate(over="ignore"):
        return np.array(FLOATS, dtype)


def is_float(dtype_name: str) -> bool:
    return dtype_name.startswith(("float", "bfloat"))


def encode(value: object) -> object:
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


UNARY = {"neg": lax.neg, "abs": lax.abs, "sign": lax.sign, "square": lax.square,
         "one_minus_square": lax.one_minus_square}
SHIFTS = {"shift_left": lax.shift_left, "shift_right_logical": lax.shift_right_logical,
          "shift_right_arithmetic": lax.shift_right_arithmetic}
FLOAT_UNARY = {"floor": lax.floor, "ceil": lax.ceil, "is_finite": lax.is_finite, "exp": lax.exp, "log": lax.log,
               "sin": lax.sin, "cos": lax.cos, "tanh": lax.tanh, "sqrt": lax.sqrt}
BINARY = {"add": lax.add, "sub": lax.sub, "mul": lax.mul, "div": lax.div, "rem": lax.rem, "max": lax.max,
          "min": lax.min, "eq": lax.eq, "ne": lax.ne, "lt": lax.lt, "le": lax.le, "gt": lax.gt, "ge": lax.ge,
          "eq_to": lax.eq_to_p.bind, "le_to": lax.le_to_p.bind, "lt_to": lax.lt_to_p.bind}
LOGICAL = {"and": lax.bitwise_and, "or": lax.bitwise_or, "xor": lax.bitwise_xor}
POWERS = [2, 3, -1, 5, -3, 0]


def cases(dtype_names: list[str]) -> dict:
    results = {}
    for name in dtype_names:
        host = edge_values(name)  # the arrays are made in NumPy: indexing would need more primitives
        values, left, right = (jax.device_put(array) for array in (host, host[:, None], host[None, :]))
        for primitive, function in UNARY.items():
            if primitive != "abs" or not name.startswith("uint"):  # JAX rejects abs of unsigned integers
                results[f"{primitive} {name}"] = run(function, values)
        if is_float(name):
            for primitive, function in FLOAT_UNARY.items():
                results[f"{primitive} {name}"] = run(function, values)
            results[f"pow {name}"] = run(lax.pow, left, right)
            results[f"round {name}"] = run(lax.round, values)
            if name != "float64":  # onnxruntime has no float64 Erf
                results[f"erf {name}"] = run(lax.erf, values)
                # Where erf is neither about x * 2 / sqrt(pi) nor about 1.
                sweep = jax.device_put(np.linspace(-4.5, 4.5, 1801).astype(host.dtype))
                results[f"erf sweep {name}"] = run(lax.erf, sweep)
            results[f"round_even {name}"] = run(lambda x: lax.round(x, lax.RoundingMethod.TO_NEAREST_EVEN), values)
        else:
            for primitive, function in LOGICAL.items():
                results[f"{primitive} {name}"] = run(function, left, right)
            results[f"not {name}"] = run(lax.bitwise_not, values)
            results[f"population_count {name}"] = run(lax.population_count, values)
            results[f"clz {name}"] = run(lax.clz, values)
            width = 8 * values.dtype.itemsize
            amounts = jax.device_put(np.array([0, 1, 3, width - 1, width, width + 1, 2 * width], host.dtype))
            if host.dtype.kind == "i":
                amounts = jax.device_put(np.append(np.asarray(amounts), np.array([-1, -width], host.dtype)))
            for primitive, function in SHIFTS.items():
                results[f"{primitive} {name}"] = run(function, left, amounts[None, :])
        for exponent in POWERS if is_float(name) else [exponent for exponent in POWERS if exponent >= 0]:
            results[f"integer_pow {exponent} {name}"] = run(lambda x, y=exponent: lax.integer_pow(x, y), values)
        for primitive, function in BINARY.items():
            results[f"{primitive} {name}"] = run(function, left, right)
        reversed_values = jax.device_put(host[::-1].copy())
        # Horner's rule: fmuladd for floats, mul and add for integers (which wrap).
        results[f"polynomial {name}"] = run(lambda x: lax.polynomial(x, [3, -1, 2, 7] if host.dtype.kind == "i"
                                                                        else [3, 1, 2, 7]), values)
        results[f"polynomial array coefficients {name}"] = run(
            lambda x, y: lax.polynomial(x, [y, x, y]), values, reversed_values)
        if is_float(name):
            grid = [jax.device_put(array.copy()) for array in np.broadcast_arrays(
                host[:, None, None], host[None, :, None], host[None, None, :])]
            results[f"fmuladd {name}"] = run(lax.fmuladd, *grid)
            if name == "float32":  # XLA's CPU backend has no fma of float16 or bfloat16; float64 is not done yet
                results[f"fma {name}"] = run(lax.fma, *grid)
            # Operations in a row, each rounded to the dtype: (1 + 2**-11) + 2**-11 is 1 in float16. No multiply is
            # followed by an add, which XLA's jit fuses into one rounding in float32 and float64.
            results[f"chain {name}"] = run(lambda x, y: ((x + y) - x) / y * y, left, right)
            if host.dtype.itemsize == 2:  # exp is exact there, as logistic's float16 form uses it
                results[f"chain with exp {name}"] = run(lambda x, y: y / (1 + lax.exp(-abs(x))), left, right)
            small = np.finfo(host.dtype).eps / 2
            results[f"chain of adds {name}"] = run(lambda x, y: (x + y) + y, jax.device_put(np.ones(3, host.dtype)),
                                                   jax.device_put(np.array([small, -small / 2, small], host.dtype)))
            results[f"log1p {name}"] = run(lax.log1p, values)
            # Near -1, around 0 where 1 + x rounds, and up to 1.
            near_zero = np.geomspace(1e-8, 1e-2, 200)
            sweep = jax.device_put(np.concatenate([np.linspace(-0.999, 1, 1000), near_zero, -near_zero])
                                   .astype(host.dtype))
            results[f"log1p sweep {name}"] = run(lax.log1p, sweep)
            results[f"logistic {name}"] = run(lax.logistic, values)
            results[f"logistic sweep {name}"] = run(lax.logistic, jax.device_put(np.linspace(-40, 40, 1601)
                                                                                 .astype(host.dtype)))
            results[f"lgamma {name}"] = run(lax.lgamma, values)
            # Around the zeros at 1 and 2 and the poles at 0, -1, -2 ..., with x = n + 1/2 among them.
            sweep = jax.device_put(np.linspace(-6, 6, 1201).astype(host.dtype))
            results[f"lgamma sweep {name}"] = run(lax.lgamma, sweep)
        # Every operand between every pair of bounds, NaN and both zeros included, and bounds the wrong way round.
        grid = (jax.device_put(array.copy()) for array in np.broadcast_arrays(
            host[:, None, None], host[None, :, None], host[None, None, :]))
        results[f"clamp {name}"] = run(lax.clamp, *grid)
        results[f"clamp scalar bounds {name}"] = run(lax.clamp, jax.device_put(host[3]), values,
                                                     jax.device_put(host[2]))
        which = jax.device_put(np.arange(len(values)) % 2 == 0)
        zeros = jax.device_put(np.zeros_like(host))
        results[f"select_n bool {name}"] = run(lax.select_n, which, values, reversed_values)
        index = jax.device_put((np.arange(len(values)) % 3).astype(np.int32))
        results[f"select_n int32 {name}"] = run(lax.select_n, index, values, reversed_values, zeros)
        for target in [*dtype_names, "uint8"]:
            target_dtype = ml_dtypes.bfloat16 if target == "bfloat16" else np.dtype(target)
            if values.dtype.itemsize == target_dtype.itemsize or target == "uint8":
                results[f"bitcast {name} {target}"] = run(
                    lambda x, t=target_dtype: lax.bitcast_convert_type(x, t), values)
        width = values.dtype.itemsize
        if width > 1:
            data = jax.device_put(np.arange(3 * width, dtype=np.uint8).reshape(3, width) * 37)
            results[f"bitcast uint8 {name}"] = run(lambda x, t=values.dtype: lax.bitcast_convert_type(x, t), data)
        if is_float(name):
            results[f"add_any {name}"] = run(jax.grad(lambda x: (x * x).sum()), values)
        for target in [*dtype_names, "bool"]:
            target_dtype = ml_dtypes.bfloat16 if target == "bfloat16" else np.dtype(target)
            results[f"convert {name} {target}"] = run(lambda x, t=target_dtype: lax.convert_element_type(x, t),
                                                      values)
    host = np.array([False, True])
    booleans, left, right = (jax.device_put(array) for array in (host, host[:, None], host[None, :]))
    for primitive, function in {**LOGICAL, "eq": lax.eq, "ne": lax.ne, "eq_to": lax.eq_to_p.bind,
                                "le_to": lax.le_to_p.bind, "lt_to": lax.lt_to_p.bind}.items():
        results[f"{primitive} bool"] = run(function, left, right)
    results["not bool"] = run(lax.bitwise_not, booleans)
    for target in dtype_names:
        target_dtype = ml_dtypes.bfloat16 if target == "bfloat16" else np.dtype(target)
        results[f"convert bool {target}"] = run(lambda x, t=target_dtype: lax.convert_element_type(x, t), booleans)
    return results




def fma_cases() -> dict:
    """float32 fma where rounding twice (in float64, then to float32) would be wrong: products that are float32
    midpoints with a tiny addend, and random products with an addend that cancels them or not."""
    midpoint = np.float32(1 + 2**-12)  # its square is 1 + 2**-11 + 2**-24, halfway between two float32s
    tiny = np.float32(2**-60)
    rng = np.random.default_rng(0)
    count = 30_000
    a, b = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-12, 13, count) * rng.choice([-1, 1], count)
            for _ in range(2))
    a, b = a.astype(np.float32), b.astype(np.float32)
    product = (a * b).astype(np.float32)
    c = np.concatenate([-product, rng.standard_normal(count).astype(np.float32) * product, product * tiny])
    a, b = np.tile(a, 3), np.tile(b, 3)
    return {
        "fma midpoints": run(lax.fma, *(jax.device_put(np.array(values, np.float32)) for values in (
            [midpoint, midpoint, -midpoint, midpoint], [midpoint, -midpoint, midpoint, midpoint],
            [tiny, -tiny, -tiny, 0.0]))),
        "fma random": run(lax.fma, *(jax.device_put(values) for values in (a, b, c.astype(np.float32)))),
        "fmuladd random": run(lax.fmuladd, *(jax.device_put(values) for values in (a, b, c.astype(np.float32)))),
    }


def total_order_cases(dtype_names: list[str]) -> dict:
    """eq_to, le_to and lt_to of every pair of floats that only totalOrder tells apart: both zeros, subnormals, NaNs
    of either sign, with a payload and signaling, as bits."""
    results = {}
    for name in dtype_names:
        dtype = np.dtype(ml_dtypes.bfloat16 if name == "bfloat16" else name)
        bits = np.dtype(f"uint{8 * dtype.itemsize}")
        sign, infinity, quiet = (int(np.array(value, dtype).view(bits)) for value in (-0.0, np.inf, np.nan))
        patterns = [0, sign, 1, sign | 1, infinity, sign | infinity, quiet, quiet | 1, sign | quiet,
                    sign | quiet | 1, infinity | 1, int(np.array(1.0, dtype).view(bits))]
        host = np.array(patterns, bits).view(dtype)
        left, right = (jax.device_put(array) for array in (host[:, None], host[None, :]))
        for primitive in ("eq_to", "le_to", "lt_to"):
            results[f"{primitive} total order {name}"] = run(getattr(lax, f"{primitive}_p").bind, left, right)
    return results


results = cases(DTYPES_32)
results.update(fma_cases())
results.update(total_order_cases(["float32", "float16", "bfloat16"]))
jax.config.update("jax_enable_x64", True)
results.update({f"x64 {name}": value for name, value in cases(DTYPES_64).items()})
results.update({f"x64 {name}": value for name, value in total_order_cases(["float64"]).items()})
print(json.dumps(results))
