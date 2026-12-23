"""jaxodide's lowering: the kernels onnxruntime has, on which `_lowering.KERNELS` relies."""
from test_jaxodide import _run


def check_kernels(measured: dict) -> None:
    """Each operator runs in exactly the dtypes of `_lowering.KERNELS` and `AVOIDED_KERNELS`, and the avoided float
    kernels of Where still lose the sign of -0.0."""
    from jaxodide import _lowering  # noqa: PLC0415  (the test process runs real JAX; this module needs none)

    expected = {op_type: sorted(dtype.name for dtype in dtypes | _lowering.AVOIDED_KERNELS.get(op_type, frozenset()))
                for op_type, dtypes in _lowering.KERNELS.items()}
    assert measured == {**expected, "Where keeps -0.0": False}


def test_kernels_are_those_of_onnxruntime() -> None:
    check_kernels(_run("kernel_cases.py", stand_in=True))
