"""Computing on jaxodide, compared value by value with real JAX in CPython (tests/test_pyodide.py: in Pyodide).

The results must have JAX's bytes, apart from what ADR 0001 documents and tests/compare.py allows: subnormal results
that XLA's CPU backend flushes to zero, the sign and payload of NaNs, and for transcendental functions a few ulp.
"""
import pytest
from compare import differences
from test_jaxodide import _run

# The most ulp each transcendental primitive is off on the edge values of tests/cases/elementwise_cases.py (measured
# on 2026-12-23: 1 ulp in float32 and up to 4 in float64, cos), jitted with onnxruntime 1.31.1's implementations and
# eager with NumPy's, against XLA's. Every other primitive must be exact.
TRANSCENDENTAL_ULPS = {"exp": 1, "log": 1, "sin": 2, "cos": 4, "tanh": 2, "pow": 1}


def max_ulps(case: str) -> int:
    primitive = case.removeprefix("x64 ").split()[0]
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
    assert len(expected) == 474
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
    assert len(expected) == 358
    assert [case for case, results in expected.items() if isinstance(results["jit"], str)] == []
    assert {case: results for case, results in got.items() if results != expected[case]} == {}
