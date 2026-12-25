"""Eager primitives evaluated with NumPy (ADR 0001, decision 5).

JAX evaluates an eager primitive by jitting it: `dispatch.apply_primitive` asks `dispatch.xla_primitive_callable` for
a jitted function of the one primitive, which jaxodide would lower to an ONNX model (`_execute.py`). `install()` puts
`primitive_callable` in its place: where `RULES` has a NumPy rule for the primitive and the arguments are plain
arrays on the one device, the primitive is computed with NumPy, its result's aval given by the primitive's own
abstract evaluation; anything else goes to JAX's own function, and so to ONNX.

Each rule follows XLA's semantics, as the lowering rules do (`_lowering.py`), so that eager and jitted results have
the same bits for data movement, integer and bit operations, comparisons, select, and the operations IEEE 754 rounds
correctly. NumPy's transcendental functions (exp, log, sin, tanh, pow ...) differ from XLA's and onnxruntime's by a
few ulp, and float sums and products differ in the order of their operations. Like onnxruntime, NumPy keeps
subnormals where XLA's CPU backend flushes them to zero.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ml_dtypes
import numpy as np

from . import _jax_internals, _lowering
from ._array import ArrayImpl
from ._sharding import SingleDeviceSharding

STATS = {"numpy": 0, "fallbacks": 0}

type Rule = Callable[..., Any]
RULES: dict[str, Rule] = {}


def rule(*names: str) -> Callable[[Rule], Rule]:
    def register(function: Rule) -> Rule:
        for name in names:
            RULES[name] = function
        return function
    return register


_BITS = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def _is_float(dtype: np.dtype) -> bool:
    return dtype in _lowering.FLOAT_DTYPES


def _is_signed(dtype: np.dtype) -> bool:
    return np.issubdtype(dtype, np.signedinteger)


# ---------------------------------------------------------------- elementwise


for _name, _function in (("add", np.add), ("sub", np.subtract), ("mul", np.multiply), ("exp", np.exp),
                         ("log", np.log), ("sin", np.sin), ("cos", np.cos), ("tanh", np.tanh), ("sqrt", np.sqrt),
                         ("floor", np.floor), ("ceil", np.ceil), ("abs", np.abs), ("neg", np.negative),
                         ("eq", np.equal), ("ne", np.not_equal), ("lt", np.less), ("le", np.less_equal),
                         ("gt", np.greater), ("ge", np.greater_equal), ("and", np.bitwise_and),
                         ("or", np.bitwise_or), ("xor", np.bitwise_xor), ("not", np.invert),
                         ("is_finite", np.isfinite)):
    RULES[_name] = lambda *operands, _function=_function, **params: _function(*operands)


RULES["add_any"] = lambda left, right: np.add(left, right)
RULES["square"] = lambda operand: np.multiply(operand, operand)


@rule("one_minus_square")
def _one_minus_square(operand: np.ndarray) -> np.ndarray:
    """(1 + x) * (1 - x), as JAX lowers it."""
    one = np.ones_like(operand)
    return np.multiply(np.add(one, operand), np.subtract(one, operand))


def _shift(value: np.ndarray, amount: np.ndarray, kind: str) -> np.ndarray:
    """XLA's shifts on the bits as unsigned integers: an amount at or above the width (negative ones too) gives 0,
    and for shift_right_arithmetic the sign bit everywhere."""
    dtype = value.dtype
    unsigned = np.dtype(_BITS[dtype.itemsize])
    width = 8 * dtype.itemsize
    bits, amounts = value.view(unsigned), amount.view(unsigned)
    too_far = amounts >= width
    safe = np.where(too_far, np.zeros_like(amounts), amounts)
    if kind == "arithmetic":
        signed = np.dtype(f"int{width}")
        shifted = value.view(signed) >> np.where(too_far, np.full_like(amounts, width - 1), amounts).astype(signed)
        return shifted.view(dtype)
    shifted = (bits << safe) if kind == "left" else (bits >> safe)
    return np.where(too_far, np.zeros_like(bits), shifted).view(dtype)


RULES["shift_left"] = lambda value, amount: _shift(value, amount, "left")
RULES["shift_right_logical"] = lambda value, amount: _shift(value, amount, "logical")
RULES["shift_right_arithmetic"] = lambda value, amount: _shift(value, amount, "arithmetic")
# NumPy counts the bits of a negative integer's magnitude: the bits of two's complement are the unsigned view's.
RULES["population_count"] = lambda operand: np.bitwise_count(
    operand.view(_BITS[operand.dtype.itemsize])).astype(operand.dtype)


@rule("clz")
def _clz(operand: np.ndarray) -> np.ndarray:
    """The width less the number of bits of x | x >> 1 | x >> 2 ..., which sets every bit below the highest one."""
    unsigned = np.dtype(_BITS[operand.dtype.itemsize])
    width = 8 * operand.dtype.itemsize
    bits = operand.view(unsigned).copy()
    step = 1
    while step < width:
        bits |= bits >> unsigned.type(step)
        step *= 2
    return (width - np.bitwise_count(bits).astype(np.int64)).astype(operand.dtype)


@rule("bitcast_convert_type")
def _bitcast_convert_type(operand: np.ndarray, *, new_dtype: Any) -> np.ndarray:
    """The same bits; between widths, the narrower elements along the last axis, little-endian as on XLA's CPU."""
    target = np.dtype(new_dtype)
    source = np.ascontiguousarray(operand)
    if source.dtype.itemsize > target.itemsize:
        return source.reshape((*source.shape, 1)).view(target)
    result = source.view(target)
    return result.reshape(source.shape[:-1]) if source.dtype.itemsize < target.itemsize else result


@rule("sign")
def _sign(operand: np.ndarray) -> np.ndarray:
    if not _is_float(operand.dtype):
        return np.sign(operand)
    # XLA's sign keeps -0.0 and NaN, which NumPy's turns into 0.0 and keeps.
    return np.where((operand == 0) | np.isnan(operand), operand, np.sign(operand))


@rule("div")
def _div(dividend: np.ndarray, divisor: np.ndarray) -> np.ndarray:
    """XLA's divide: integers truncate, x / 0 is -1 (all bits set) and INT_MIN / -1 is INT_MIN."""
    dtype = dividend.dtype
    if _is_float(dtype):
        return np.divide(dividend, divisor)
    zero = divisor == 0
    unsafe = zero
    if _is_signed(dtype):
        unsafe = zero | ((dividend == np.iinfo(dtype).min) & (divisor == -1))
    safe_divisor = np.where(unsafe, np.ones_like(divisor), divisor)
    quotient = np.floor_divide(dividend, safe_divisor)
    if _is_signed(dtype):  # floor to truncation: one more where the signs differ and there is a remainder
        inexact = (np.fmod(dividend, safe_divisor) != 0) & ((dividend < 0) != (safe_divisor < 0))
        quotient = quotient + inexact.astype(dtype)
    return np.where(zero, np.array(-1 if _is_signed(dtype) else np.iinfo(dtype).max, dtype), quotient)


@rule("rem")
def _rem(dividend: np.ndarray, divisor: np.ndarray) -> np.ndarray:
    """XLA's remainder, with the sign of the dividend: x % 0 is x and INT_MIN % -1 is 0."""
    dtype = dividend.dtype
    if _is_float(dtype):
        return np.fmod(dividend, divisor)
    unsafe = divisor == 0
    if _is_signed(dtype):
        unsafe = unsafe | (divisor == -1)  # x % -1 is 0, which x % 1 gives too
    remainder = np.fmod(dividend, np.where(unsafe, np.ones_like(divisor), divisor))
    return np.where(divisor == 0, dividend, remainder)


def _max_min(left: np.ndarray, right: np.ndarray, *, maximum: bool) -> np.ndarray:
    """NaN propagates, and -0.0 is below +0.0: for equal operands, the AND of their bits is the maximum, the OR the
    minimum (NumPy gives either zero)."""
    result = np.maximum(left, right) if maximum else np.minimum(left, right)
    if not _is_float(left.dtype):
        return result
    bits = _BITS[left.dtype.itemsize]
    left_bits, right_bits = np.broadcast_arrays(left.view(bits), right.view(bits))
    combined = (left_bits & right_bits) if maximum else (left_bits | right_bits)
    return np.where(left == right, combined.view(left.dtype), result)


RULES["max"] = lambda left, right: _max_min(left, right, maximum=True)
RULES["min"] = lambda left, right: _max_min(left, right, maximum=False)
RULES["clamp"] = lambda low, operand, high: _max_min(_max_min(operand, low, maximum=True), high, maximum=False)


def _total_order_keys(operand: np.ndarray) -> np.ndarray:
    """Floats as integers in IEEE 754's totalOrder (negative floats, as integers, order the other way: flipping every
    bit but the sign reverses them); other dtypes as they are."""
    if not _is_float(operand.dtype):
        return operand
    signed = operand.view(f"int{8 * operand.dtype.itemsize}")
    return np.where(signed < 0, signed ^ np.iinfo(signed.dtype).max, signed)


for _name, _function in (("eq_to", np.equal), ("le_to", np.less_equal), ("lt_to", np.less)):
    RULES[_name] = lambda left, right, _function=_function: _function(_total_order_keys(left),
                                                                       _total_order_keys(right))


@rule("pow")
def _pow(base: np.ndarray, exponent: np.ndarray) -> np.ndarray:
    return np.power(base, exponent.astype(base.dtype))


@rule("integer_pow")
def _integer_pow(operand: np.ndarray, *, y: int) -> np.ndarray:
    """JAX's `_integer_pow`, which XLA computes: the same multiplications in the same order."""
    if y == 0:
        return np.ones_like(operand)
    exponent = abs(y)
    accumulated = None
    power = operand
    while exponent > 0:
        if exponent & 1:
            accumulated = power if accumulated is None else np.multiply(accumulated, power)
        exponent >>= 1
        if exponent > 0:
            power = np.multiply(power, power)
    assert accumulated is not None
    return np.divide(np.ones_like(accumulated), accumulated) if y < 0 else accumulated


@rule("round")
def _round(operand: np.ndarray, *, rounding_method: Any) -> np.ndarray:
    if rounding_method == 1:  # TO_NEAREST_EVEN
        return np.rint(operand)
    # AWAY_FROM_ZERO: the fraction |x| - floor(|x|) is exact, where floor(|x| + 0.5) would round 0.49999997 up.
    magnitude = np.abs(operand)
    whole = np.floor(magnitude)
    rounded = whole + (magnitude - whole >= 0.5).astype(operand.dtype)
    return np.where(operand == 0, operand, np.where(operand < 0, -rounded, rounded))


@rule("select_n")
def _select_n(which: np.ndarray, *cases: np.ndarray) -> np.ndarray:
    if which.dtype == np.bool_:
        return np.where(which, cases[1], cases[0]) if len(cases) == 2 else cases[0]
    result = cases[-1]
    for index in range(len(cases) - 2, -1, -1):
        result = np.where(which == index, cases[index], result)
    return result


@rule("convert_element_type")
def _convert_element_type(operand: np.ndarray, *, new_dtype: Any, **params: Any) -> np.ndarray:
    source, target = operand.dtype, np.dtype(new_dtype)
    if target == np.bool_:
        return operand != 0
    if _is_float(source) and not _is_float(target):
        # Towards zero, saturating at the target's limits, NaN to 0 (NumPy's cast of such values is undefined).
        info = np.iinfo(target.name)  # by name, which ty can match to an overload
        wide = operand.astype(np.float64) if source.itemsize < 8 else operand
        too_high, too_low = wide >= np.array(info.max, wide.dtype), wide <= np.array(info.min, wide.dtype)
        safe = np.where(too_high | too_low | np.isnan(wide), np.zeros_like(wide), wide)
        result = np.trunc(safe).astype(target)
        return np.where(too_high, np.array(info.max, target), np.where(too_low, np.array(info.min, target), result))
    return operand.astype(target)


@rule("copy", "copy_p")
def _copy(operand: np.ndarray) -> np.ndarray:
    return operand


@rule("broadcast_in_dim")
def _broadcast_in_dim(operand: np.ndarray, *, shape: tuple[int, ...], broadcast_dimensions: tuple[int, ...],
                      **params: Any) -> np.ndarray:
    placed = [1] * len(shape)
    for index, dimension in enumerate(broadcast_dimensions):
        placed[dimension] = operand.shape[index]
    return np.broadcast_to(operand.reshape(placed), shape)


def _clamped_starts(operand: np.ndarray, indices: tuple[np.ndarray, ...], sizes: tuple[int, ...]) -> list[int]:
    """XLA clamps each start index into [0, dimension - size], so that the slice fits."""
    return [min(max(int(index), 0), dimension - size)
            for index, dimension, size in zip(indices, operand.shape, sizes, strict=True)]


@rule("iota")
def _iota(*, dtype: Any, shape: tuple[int, ...], dimension: int, **params: Any) -> np.ndarray:
    placed = [1] * len(shape)
    placed[dimension] = shape[dimension]
    values = np.arange(shape[dimension], dtype=np.int64).astype(dtype)
    return np.broadcast_to(values.reshape(placed), shape)


@rule("reshape")
def _reshape(operand: np.ndarray, *, new_sizes: tuple[int, ...], dimensions: Any, **params: Any) -> np.ndarray:
    if dimensions is not None:
        raise NotImplementedError("reshape with dimensions")
    return operand.reshape(new_sizes)


@rule("squeeze")
def _squeeze(operand: np.ndarray, *, dimensions: tuple[int, ...]) -> np.ndarray:
    return np.squeeze(operand, axis=dimensions)


@rule("transpose")
def _transpose(operand: np.ndarray, *, permutation: tuple[int, ...]) -> np.ndarray:
    return np.transpose(operand, permutation)


@rule("concatenate")
def _concatenate(*operands: np.ndarray, dimension: int) -> np.ndarray:
    return np.concatenate(operands, axis=dimension)


@rule("slice")
def _slice(operand: np.ndarray, *, start_indices: tuple[int, ...], limit_indices: tuple[int, ...],
           strides: tuple[int, ...] | None) -> np.ndarray:
    steps = strides or (1,) * operand.ndim
    return operand[tuple(slice(start, limit, step)
                         for start, limit, step in zip(start_indices, limit_indices, steps, strict=True))]


@rule("rev")
def _rev(operand: np.ndarray, *, dimensions: tuple[int, ...]) -> np.ndarray:
    return np.flip(operand, dimensions) if dimensions else operand


@rule("split")
def _split(operand: np.ndarray, *, sizes: tuple[int, ...], axis: int) -> list[np.ndarray]:
    return np.split(operand, np.cumsum(sizes)[:-1], axis=axis)


@rule("unstack")
def _unstack(operand: np.ndarray, *, axis: int) -> list[np.ndarray]:
    return list(np.moveaxis(operand, axis, 0))


@rule("pad")
def _pad(operand: np.ndarray, padding_value: np.ndarray, *,
         padding_config: tuple[tuple[int, int, int], ...]) -> np.ndarray:
    """`interior` padding values between neighbours, then `low` and `high` at the ends (negative ones remove)."""
    shape = [size + max(size - 1, 0) * interior + max(low, 0) + max(high, 0)
             for size, (low, high, interior) in zip(operand.shape, padding_config, strict=True)]
    result = np.full(shape, padding_value, operand.dtype)
    result[tuple(slice(max(low, 0), max(low, 0) + max(size - 1, 0) * (interior + 1) + 1 if size else max(low, 0),
                       interior + 1)
                 for size, (low, _, interior) in zip(operand.shape, padding_config, strict=True))] = operand
    return result[tuple(slice(max(-low, 0), size - max(-high, 0))
                        for size, (low, high, _) in zip(shape, padding_config, strict=True))]


@rule("dynamic_slice")
def _dynamic_slice(operand: np.ndarray, *indices: np.ndarray, slice_sizes: tuple[int, ...]) -> np.ndarray:
    starts = _clamped_starts(operand, indices, slice_sizes)
    return operand[tuple(slice(start, start + size) for start, size in zip(starts, slice_sizes, strict=True))]


@rule("dynamic_update_slice")
def _dynamic_update_slice(operand: np.ndarray, update: np.ndarray, *indices: np.ndarray) -> np.ndarray:
    starts = _clamped_starts(operand, indices, update.shape)
    result = operand.copy()
    result[tuple(slice(start, start + size) for start, size in zip(starts, update.shape, strict=True))] = update
    return result


# ---------------------------------------------------------------- reductions


_HALF_FLOATS = frozenset({np.dtype("float16"), np.dtype(ml_dtypes.bfloat16)})


def _sum_or_product(function: Callable[..., Any]) -> Rule:
    """Integers wrap in their own dtype; float16 and bfloat16 are accumulated in float32, as the lowering does."""
    def evaluate(operand: np.ndarray, *, axes: tuple[int, ...], **params: Any) -> np.ndarray:
        if operand.dtype in _HALF_FLOATS:
            return function(operand.astype(np.float32), axis=axes).astype(operand.dtype)
        return function(operand, axis=axes, dtype=operand.dtype)
    return evaluate


RULES["reduce_sum"] = _sum_or_product(np.sum)
RULES["reduce_prod"] = _sum_or_product(np.prod)


def _max_min_reduction(operand: np.ndarray, axes: tuple[int, ...], *, maximum: bool) -> np.ndarray:
    """NaN propagates and -0.0 is below +0.0: floats are compared as integers in IEEE 754's totalOrder, every NaN
    the largest (smallest) one. A reduction of nothing gives -inf (+inf), the lowest (highest) integer, False (True)."""
    reduce = np.max if maximum else np.min
    dtype = operand.dtype
    if dtype == np.bool_:
        return reduce(operand, axis=axes, initial=not maximum)
    if not _is_float(dtype):
        info = np.iinfo(dtype.name)
        return reduce(operand, axis=axes, initial=info.min if maximum else info.max)
    bits = np.dtype(f"int{8 * dtype.itemsize}")
    info = np.iinfo(bits.name)
    signed = operand.view(bits)
    keys = np.where(signed < 0, signed ^ info.max, signed)
    keys = np.where(np.isnan(operand), info.max if maximum else info.min, keys).astype(bits)
    infinity = int(np.array(-np.inf if maximum else np.inf, dtype).view(bits))
    reduced = reduce(keys, axis=axes, initial=infinity ^ info.max if infinity < 0 else infinity)
    return np.asarray(np.where(reduced < 0, reduced ^ info.max, reduced), bits).view(dtype)


RULES["reduce_max"] = lambda operand, *, axes, **params: _max_min_reduction(operand, axes, maximum=True)
RULES["reduce_min"] = lambda operand, *, axes, **params: _max_min_reduction(operand, axes, maximum=False)


def _bitwise_reduction(logical: Any, bitwise: Any, identity: int) -> Rule:
    def evaluate(operand: np.ndarray, *, axes: tuple[int, ...]) -> np.ndarray:
        if operand.dtype == np.bool_:
            return logical.reduce(operand, axis=axes)
        return bitwise.reduce(operand, axis=axes, initial=np.array(identity).astype(operand.dtype))
    return evaluate


RULES["reduce_and"] = _bitwise_reduction(np.logical_and, np.bitwise_and, -1)
RULES["reduce_or"] = _bitwise_reduction(np.logical_or, np.bitwise_or, 0)
RULES["reduce_xor"] = _bitwise_reduction(np.logical_xor, np.bitwise_xor, 0)


def _arg_max_min(operand: np.ndarray, axes: tuple[int, ...], index_dtype: Any, *, maximum: bool) -> np.ndarray:
    """The first maximum (minimum), or the first NaN, as NumPy's argmax and argmin give; -0.0 equals +0.0."""
    if operand.dtype == np.dtype(ml_dtypes.bfloat16):
        operand = operand.astype(np.float32)
    (axis,) = axes
    return (np.argmax if maximum else np.argmin)(operand, axis=axis).astype(index_dtype)


RULES["argmax"] = lambda operand, *, axes, index_dtype: _arg_max_min(operand, axes, index_dtype, maximum=True)
RULES["argmin"] = lambda operand, *, axes, index_dtype: _arg_max_min(operand, axes, index_dtype, maximum=False)


# ---------------------------------------------------------------- dispatch


# The types of arguments the NumPy path takes; others (PRNG keys, tracers ...) go to JAX's own dispatch.
_SCALARS = (bool, int, float, np.ndarray, np.generic)


def _evaluate(primitive: Any, rule_function: Rule, params: dict[str, Any], args: tuple[Any, ...]) -> Any:
    """The primitive on `args` with NumPy, as JAX's arrays; None where the NumPy path does not apply."""
    import jax  # noqa: PLC0415  (installed by then)

    avals = []
    values = []
    committed = False
    for arg in args:
        if isinstance(arg, ArrayImpl):
            if not isinstance(arg._sharding, SingleDeviceSharding):
                return None
            avals.append(arg.aval)
            values.append(arg._live_buffer("Array has been deleted."))
            committed = committed or arg._committed
        elif isinstance(arg, _SCALARS):
            aval = jax.typeof(arg)
            avals.append(aval)
            values.append(np.asarray(arg, dtype=aval.dtype))
        else:
            return None
    if any(np.dtype(aval.dtype) not in _DTYPES for aval in avals):
        return None
    out_avals, _ = primitive.abstract_eval(*avals, **params)
    with np.errstate(all="ignore"):  # integers wrap and floats overflow as in XLA
        results = rule_function(*values, **params)
    if not primitive.multiple_results:
        out_avals, results = [out_avals], [results]
    device = jax.devices()[0]
    arrays = []
    for out_aval, result in zip(out_avals, results, strict=True):
        buffer = np.array(result, dtype=out_aval.dtype, copy=True)  # also contiguous, where broadcast_to was not
        buffer.flags.writeable = False
        arrays.append(ArrayImpl._over(out_aval, SingleDeviceSharding(device), buffer, committed))
    STATS["numpy"] += 1
    return arrays if primitive.multiple_results else arrays[0]


# The dtypes the NumPy rules compute in (complex and the 8-bit and 4-bit floats go to JAX's dispatch).
_DTYPES = frozenset(np.dtype(name) for name in (
    "float32", "float64", "float16", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    "bool")) | {np.dtype(ml_dtypes.bfloat16)}


def primitive_callable(prim: Any, **params: Any) -> Callable[..., Any]:
    """In place of `dispatch.xla_primitive_callable`: a function evaluating `prim` with NumPy where `RULES` has a rule
    for it, falling back to JAX's jitted function (and so ONNX) for anything the NumPy path does not take."""
    jax_callable = _jax_internals.get("xla_primitive_callable")
    rule_function = RULES.get(prim.name)
    if rule_function is None or _jax_internals.get("needs_check_special")():
        STATS["fallbacks"] += 1
        return jax_callable(prim, **params)

    def evaluate(*args: Any) -> Any:
        import jax  # noqa: PLC0415  (installed by then)

        if not jax.sharding.get_abstract_mesh().empty:
            result = None
        else:
            result = _evaluate(prim, rule_function, params, args)
        if result is None:
            STATS["fallbacks"] += 1
            return jax_callable(prim, **params)(*args)
        return result

    return evaluate


def install() -> None:
    jax_callable = _jax_internals.get("xla_primitive_callable")
    # JAX's tests count compilations through the cache of JAX's function (test_util.count_primitive_compiles).
    primitive_callable.cache_clear = jax_callable.cache_clear  # ty: ignore[missing-attribute]
    primitive_callable.cache_info = jax_callable.cache_info  # ty: ignore[missing-attribute]
    _jax_internals.replace("xla_primitive_callable", primitive_callable)
