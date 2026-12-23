"""Comparing jaxodide's computed results with real JAX's, with the differences ADR 0001 documents and no others."""
from __future__ import annotations

import ml_dtypes
import numpy as np

FLOAT_DTYPES = {"float16", "bfloat16", "float32", "float64"}


def decode(result: list) -> np.ndarray:
    """A result as tests/cases scripts encode it: [dtype, shape, hex bytes]."""
    dtype_name, shape, data = result
    dtype = np.dtype(ml_dtypes.bfloat16) if dtype_name == "bfloat16" else np.dtype(dtype_name)
    return np.frombuffer(bytes.fromhex(data), dtype).reshape(shape)


def ulps(expected: np.ndarray, got: np.ndarray) -> np.ndarray:
    """How many representable values apart two arrays of finite floats are, elementwise (-0.0 is 1 below +0.0)."""
    bits = np.dtype(f"int{8 * expected.dtype.itemsize}")

    # Map the bits onto a line on which neighbouring floats are neighbouring integers, -0.0 one below +0.0. The
    # integers are Python's: for float64, the distance between two values of opposite signs overflows int64.
    def line(values: np.ndarray) -> np.ndarray:
        integers = values.view(bits).astype(object)
        return np.where(integers < 0, int(np.iinfo(bits).min) - integers - 1, integers)
    return np.abs(line(expected) - line(got))


def _accepted(expected: np.ndarray, got: np.ndarray, max_ulps: int) -> np.ndarray:
    """Where two float arrays are the same but for what `differences` allows."""
    wide_expected, wide_got = expected.astype(np.float64), got.astype(np.float64)
    same_bits = expected.view(f"uint{8 * expected.itemsize}") == got.view(f"uint{8 * got.itemsize}")
    both_nan = np.isnan(wide_expected) & np.isnan(wide_got)
    smallest_normal = float(ml_dtypes.finfo(expected.dtype).smallest_normal)
    flushed = ((wide_expected == 0) & (np.abs(wide_got) < smallest_normal) & (np.signbit(wide_expected)
                                                                               == np.signbit(wide_got)))
    close = np.isfinite(wide_expected) & np.isfinite(wide_got) & (ulps(expected, got) <= max_ulps)
    return same_bits | both_nan | flushed | close


def differences(expected_result: list | str, got_result: list | str, max_ulps: int = 0) -> list[str]:
    """What differs, apart from: the sign and payload of NaNs (StableHLO does not specify them), subnormal results
    that XLA's CPU backend flushes to zero, and, up to `max_ulps`, rounding (for transcendental functions)."""
    if isinstance(expected_result, str) or isinstance(got_result, str):
        return [] if expected_result == got_result else [f"{expected_result!r} != {got_result!r}"]
    expected, got = decode(expected_result), decode(got_result)
    if (expected.dtype, expected.shape) != (got.dtype, got.shape):
        return [f"{expected.dtype}{list(expected.shape)} != {got.dtype}{list(got.shape)}"]
    if expected.tobytes() == got.tobytes():
        return []
    if str(expected.dtype) not in FLOAT_DTYPES:
        return [f"{int((expected != got).sum())} values differ, such as {expected[expected != got][:4]} != "
                f"{got[expected != got][:4]}"]
    wrong = ~_accepted(expected, got, max_ulps)
    if not wrong.any():
        return []
    return [f"{int(wrong.sum())} values differ, such as {expected[wrong][:4]} != {got[wrong][:4]}"]


def contraction_differences(expected_result: list | str, got_result: list | str, scale_result: list | None,
                            factor: float) -> list[str]:
    """What differs in a contraction's or a reduction's result: integers must be equal, and floats within `factor` *
    eps * scale, where `scale` is the sum of the magnitudes of the terms (the standard bound of a sum's rounding error;
    XLA and onnxruntime sum in different orders), or the same as `differences` allows (NaN, inf, flushed subnormals)."""
    if isinstance(expected_result, str) or isinstance(got_result, str) or scale_result is None:
        return differences(expected_result, got_result)
    expected, got = decode(expected_result), decode(got_result)
    if (expected.dtype, expected.shape) != (got.dtype, got.shape):
        return [f"{expected.dtype}{list(expected.shape)} != {got.dtype}{list(got.shape)}"]
    scale = decode(scale_result)
    bound = factor * float(ml_dtypes.finfo(expected.dtype).eps) * scale
    wide_expected, wide_got = expected.astype(np.float64), got.astype(np.float64)
    with np.errstate(invalid="ignore"):  # inf - inf
        within = np.isfinite(wide_expected) & np.isfinite(wide_got) & (np.abs(wide_expected - wide_got) <= bound)
    wrong = ~(within | _accepted(expected, got, 0))
    if not wrong.any():
        return []
    return [f"{int(wrong.sum())} values differ beyond the bound, such as {expected[wrong][:4]} != {got[wrong][:4]}"]
