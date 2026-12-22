"""jaxodide's ONNX writer and runtime (copied from jaxort), on onnxruntime in CPython; tests/test_pyodide.py runs the
same cases on onnxruntime-web."""
from test_jaxodide import _run

DTYPES = {"float32", "float64", "float16", "bfloat16", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
          "uint64", "bool"}


def check_round_trips(results: dict) -> None:
    """Every dtype comes back with its dtype (bfloat16 as uint16 bits), shape and bytes; a bfloat16 input raises."""
    assert set(results) == DTYPES | {"bfloat16 input"}
    for dtype in DTYPES:
        result = results[dtype]
        assert "error" not in result, (dtype, result)
        (same_dtype, shape, same), (kept_dtype, kept_shape, kept) = result["outputs"]
        assert same == kept == result["sent"], dtype
        assert shape == kept_shape
        assert same_dtype == kept_dtype == ("uint16" if dtype == "bfloat16" else dtype)
    assert results["bfloat16 input"].startswith("input of dtype bfloat16 cannot be an input or output of a model: "
                                                "onnxruntime 1.31.1 and onnxruntime-web take only ['bool', 'float16', ")


def test_every_dtype_round_trips_on_onnxruntime() -> None:
    check_round_trips(_run("runtime_cases.py", stand_in=True))
