"""jaxodide's lowering: the kernels onnxruntime has, on which `_lowering.KERNELS` relies."""
from test_jaxodide import _run


def check_kernels(measured: dict, *, int64_maxima_are_right: bool = False) -> None:
    """Each operator runs in exactly the dtypes of `_lowering.KERNELS` and `AVOIDED_KERNELS`, and the avoided kernels
    still give wrong results: Where's float kernels lose the sign of -0.0, the integer ReduceSum does not wrap and
    int64's ReduceMax gives a wrong maximum (in onnxruntime; onnxruntime-web's is right, `int64_maxima_are_right`);
    and float16 chains still round only at their end, why `Graph.compute` computes float16 in float32."""
    from jaxodide import _lowering  # noqa: PLC0415  (the test process runs real JAX; this module needs none)

    expected = {op_type: sorted(dtype.name for dtype in dtypes | _lowering.AVOIDED_KERNELS.get(op_type, frozenset()))
                for op_type, dtypes in _lowering.KERNELS.items()}
    assert measured == {**expected, "Where keeps -0.0": False, "integer ReduceSum wraps": False,
                        "int64 ReduceMax is right": int64_maxima_are_right, "float16 chains round once": True}


def test_kernels_are_those_of_onnxruntime() -> None:
    check_kernels(_run("kernel_cases.py", stand_in=True))
