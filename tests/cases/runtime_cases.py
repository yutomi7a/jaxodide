"""Send values of every dtype through an ONNX model and back, and print what returns as JSON (last line of stdout).

Each dtype gets a model with one input and one constant (an initializer), both returned by Identity. bfloat16, which
cannot be an input or output (`_runtime.FEED_DTYPES`), crosses as its uint16 bits, with BitCast inside the model. Run
on jaxodide's runtime: onnxruntime in CPython, onnxruntime-web in Pyodide. The values are given as bytes, so that -0.0,
NaN payloads and subnormals are compared exactly.
"""
import json

import ml_dtypes
import numpy as np

from jaxodide import _onnx, _runtime

FLOATS = [0.0, -0.0, 1.5, -2.25, np.inf, -np.inf, np.nan]


def values(dtype: np.dtype) -> np.ndarray:
    if dtype == np.bool_:
        return np.array([[True, False, True]])
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.array([[info.min, 0, 1], [info.max, info.max - 1, info.min + 1]], dtype)
    smallest_subnormal = ml_dtypes.finfo(dtype).smallest_subnormal
    return np.array([*FLOATS, smallest_subnormal], dtype).reshape(2, 4)


def round_trip(dtype: np.dtype) -> dict:
    data = values(dtype)
    element_type = _onnx.DTYPE_TO_ONNX[dtype]
    dims = list(data.shape)
    nodes = [("Identity", ["input"], ["same"], {}), ("Identity", ["constant"], ["kept"], {})]
    feed, feed_type, names = data, element_type, ["input", "same", "kept"]
    if dtype not in _runtime.FEED_DTYPES:  # bfloat16: in and out as its bits
        feed, feed_type, names = data.view(np.uint16), _onnx.UINT16, ["input_bits", "same_bits", "kept_bits"]
        nodes = [("BitCast", ["input_bits"], ["input"], {"to": element_type}), *nodes,
                 ("BitCast", ["same"], ["same_bits"], {"to": feed_type}),
                 ("BitCast", ["kept"], ["kept_bits"], {"to": feed_type})]
    input_name, *output_names = names
    try:
        session = _runtime.build_and_load(nodes, [("constant", data)], [(input_name, feed_type, dims)],
                                          [(name, feed_type, dims) for name in output_names])
        outputs = session.run({input_name: feed})
    except Exception as error:  # noqa: BLE001  (reported as the result)
        return {"error": f"{type(error).__name__}: {error}"}
    return {"sent": feed.tobytes().hex(), "outputs": [(str(output.dtype), list(output.shape), output.tobytes().hex())
                                                     for output in outputs]}


def bfloat16_input() -> str:
    """The error a bfloat16 input gives, which must be jaxodide's own on both runtimes."""
    try:
        _runtime.build_and_load([("Identity", ["input"], ["output"], {})], [], [("input", _onnx.BFLOAT16, [1])],
                                [("output", _onnx.BFLOAT16, [1])])
    except TypeError as error:
        return str(error)
    return "no error"


results: dict[str, dict | str] = {str(dtype): round_trip(dtype) for dtype in _onnx.DTYPE_TO_ONNX}
results["bfloat16 input"] = bfloat16_input()
print(json.dumps(results))
