"""Computing on jaxodide, compared value by value with real JAX in CPython (tests/test_pyodide.py: in Pyodide).

The results must have JAX's bytes, apart from what ADR 0001 documents and tests/compare.py allows: subnormal results
that XLA's CPU backend flushes to zero, the sign and payload of NaNs, and for transcendental functions a few ulp.
"""
import numpy as np
import pytest
from compare import contraction_differences, differences, ulps
from test_jaxodide import _run

# The most ulp each transcendental primitive is off on the edge values of tests/cases/elementwise_cases.py (measured
# on 2026-12-23: 1 ulp in float32 and up to 4 in float64, cos; erf, log1p and logistic on 2026-12-24, on their
# sweeps), jitted with onnxruntime 1.31.1's implementations and eager with NumPy's (erf, log1p and logistic:
# onnxruntime's), against XLA's. Every other primitive must be exact.
TRANSCENDENTAL_ULPS = {"exp": 1, "log": 1, "sin": 2, "cos": 4, "tanh": 2, "pow": 1, "erf": 3, "log1p": 3,
                       "logistic": 2}
# In float64 only (measured on 2026-12-24): fmuladd is a multiply and an add, each rounded, where XLA fuses them
# (2 ulp on the edge values), and lgamma, JAX's own algorithm, evaluates its polynomials with it (1 ulp on its sweep);
# in float32 and narrower both are exact.
FLOAT64_ULPS = {"fmuladd": 2, "lgamma": 1}


def max_ulps(case: str) -> int:
    primitive = case.removeprefix("x64 ").split()[0]
    if case.startswith("x64 ") and primitive in FLOAT64_ULPS:
        return FLOAT64_ULPS[primitive]
    return TRANSCENDENTAL_ULPS.get(primitive, 0)


@pytest.fixture(scope="module")
def elementwise():
    return _run("elementwise_cases.py", stand_in=False), _run("elementwise_cases.py", stand_in=True)


def check_matches_jax(expected: dict, got: dict) -> None:
    assert got.keys() == expected.keys()
    wrong = {}
    for case in expected:
        for mode in ("jit", "eager"):
            found = differences(expected[case][mode], got[case][mode], max_ulps(case))
            if found:
                wrong[f"{case} ({mode})"] = found[0]
    assert wrong == {}


def test_elementwise_primitives_match_jax(elementwise):
    expected, got = elementwise
    assert len(expected) == 746
    check_matches_jax(expected, got)


def test_elementwise_cases_compute(elementwise):
    # The cases are results on real JAX, since an error on both sides would compare equal.
    expected, _ = elementwise
    assert [case for case, results in expected.items() if isinstance(results["jit"], str)] == []


def test_eager_cases_match_jax():
    # Python scalars (weakly typed), NumPy inputs, commitment, empty arrays, JAX's errors and jax_debug_nans.
    assert _run("eager_cases.py", stand_in=True) == _run("eager_cases.py", stand_in=False)


def test_eager_primitives_are_computed_with_numpy():
    # Eager primitives with a NumPy rule run no model; jitted functions and, under jax_debug_nans, eager primitives
    # (which then go to JAX's dispatch) run ONNX models.
    assert _run("eager_path_cases.py", stand_in=True) == {
        "eager": {"numpy": 2, "onnx runs": 0}, "jit": {"numpy": 0, "onnx runs": 1},
        "debug_nans": {"numpy": 0, "onnx runs": 1}}


@pytest.fixture(scope="module")
def movement():
    return _run("movement_cases.py", stand_in=False), _run("movement_cases.py", stand_in=True)


def test_data_movement_matches_jax_bit_for_bit(movement):
    # Exactly, NaNs and -0.0 included: data movement copies bits.
    expected, got = movement
    assert len(expected) == 762
    assert [case for case, results in expected.items() if isinstance(results["jit"], str)] == []
    assert {case: results for case, results in got.items() if results != expected[case]} == {}


def _encoded(*values: float) -> list:
    array = np.array(values, np.float32)
    return [str(array.dtype), list(array.shape), array.tobytes().hex()]


def test_ulps_of_opposite_large_float64_values_do_not_overflow():
    largest = np.finfo(np.float64).max
    distance = ulps(np.array([largest]), np.array([-largest]))[0]
    assert distance == 2 * int(np.array(largest).view(np.int64)) + 1  # in int64 it came out as 2**53 + 1


def test_comparison_tells_negative_from_positive_zero():
    assert ulps(np.array([-0.0, -1e-45], np.float32), np.array([0.0, 1e-45], np.float32)).tolist() == [1, 3]
    assert differences(_encoded(-0.0), _encoded(0.0)) != []
    assert differences(_encoded(-0.0), _encoded(0.0), max_ulps=1) == []
    assert differences(_encoded(np.nan), _encoded(-np.nan)) == []  # NaN signs are not compared
    assert differences(_encoded(0.0), _encoded(1e-45)) == []  # a subnormal XLA flushes to zero
    assert differences(_encoded(-0.0), _encoded(1e-45)) != []  # but not one of the other sign


# dot_general's float results may differ from XLA's by this many eps times the sum of the products' magnitudes:
# measured on tests/cases/dot_cases.py on 2026-12-23, at most 1.47 (float32, a sum of 300 products) and 0.64 (float64);
# float16 and bfloat16, accumulated in float32 by both, were equal.
DOT_ERROR_FACTOR = 2.0


def check_contractions_match_jax(expected: dict, got: dict, factor: float = DOT_ERROR_FACTOR) -> None:
    assert got.keys() == expected.keys()
    wrong = {}
    for case in expected:
        for mode in ("jit", "eager"):
            found = contraction_differences(expected[case][mode], got[case][mode], expected[case].get("scale"),
                                            factor)
            if found:
                wrong[f"{case} ({mode})"] = found[0]
    assert wrong == {}


def test_dot_general_matches_jax():
    expected, got = _run("dot_cases.py", stand_in=False), _run("dot_cases.py", stand_in=True)
    assert len(expected) == 111
    assert [case for case, results in expected.items() if isinstance(results["jit"], str)] == []
    check_contractions_match_jax(expected, got)


def test_contraction_bound():
    def encoded(*values: float, dtype: np.typing.DTypeLike = np.float32) -> list:
        array = np.array(values, dtype)
        return [str(array.dtype), list(array.shape), array.tobytes().hex()]
    eps = float(np.finfo(np.float32).eps)
    scale = encoded(10.0, dtype=np.float64)
    assert contraction_differences(encoded(1.0), encoded(1.0 + 15 * eps), scale, 2.0) == []
    assert contraction_differences(encoded(1.0), encoded(1.0 + 25 * eps), scale, 2.0) != []
    assert contraction_differences(encoded(3, dtype=np.int32), encoded(4, dtype=np.int32), None, 2.0) != []
    # NaN, inf and subnormals that XLA flushes are compared as by `differences`.
    assert contraction_differences(encoded(np.nan, np.inf), encoded(-np.nan, np.inf), encoded(1.0, np.inf), 2.0) == []
    assert contraction_differences(encoded(0.0), encoded(1e-40), encoded(1e-40), 2.0) == []
    assert contraction_differences(encoded(np.inf), encoded(-np.inf), encoded(np.inf), 2.0) != []


# Float sums and products may differ from XLA's by this many eps times the sum of the terms' magnitudes (for products,
# the product's magnitude times the number of factors): measured on tests/cases/reduction_cases.py on 2026-12-23, at
# most 0.92 (float32), 0.90 (float64), 0.73 (bfloat16) and 0.55 (float16), all in sums of 600 terms. jaxodide adds
# float16 and bfloat16 in float32 where XLA's CPU backend adds them in their own precision, which for long sums
# exceeds this bound: 4096 times float16 0.1 is 408.2 on XLA and 409.5 on jaxodide (exactly, 409.6).
REDUCTION_ERROR_FACTOR = 2.0


def test_reductions_match_jax():
    # Maxima, minima and indices with -0.0, NaN and ties; sums that wrap; reductions of nothing.
    expected, got = _run("reduction_cases.py", stand_in=False), _run("reduction_cases.py", stand_in=True)
    assert len(expected) == 679
    assert [case for case, results in expected.items() if isinstance(results["jit"], str)] == []
    check_contractions_match_jax(expected, got, REDUCTION_ERROR_FACTOR)
