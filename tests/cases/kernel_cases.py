"""Find the dtypes in which onnxruntime runs each operator of `_lowering.KERNELS`, and print them as JSON (last line of
stdout): {operator: [dtype names]}, and whether the kernels of `_lowering.AVOIDED_KERNELS` still give wrong results:
"Where keeps -0.0" (Where's float32 kernel selecting -0.0), "integer ReduceSum wraps", "int64 ReduceMax is right",
and whether a chain of float16 Adds rounds only at its end ("float16 chains round once").

Each operator runs on inputs fed at run time (bfloat16 as its bits), so that onnxruntime cannot fold it away. Run on
jaxodide's runtime: onnxruntime in CPython, onnxruntime-web in Pyodide.
"""
import json

import numpy as np

from jaxodide import _lowering, _onnx, _runtime

REDUCTIONS = {"ReduceSum", "ReduceProd", "ReduceMax", "ReduceMin"}
BOOL_RESULT = {"Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "IsNaN", "IsInf"}


def nodes_for(op_type: str, element_type: int) -> tuple[list, list, int, int]:
    """The nodes computing `z` from inputs `x` and `y`, the initializers, and the type and rank of `z`."""
    initializers: list = []
    attributes: dict = {}
    if op_type == "Mod":
        attributes = {"fmod": 1}
    if op_type == "BitShift":
        attributes = {"direction": "LEFT"}
    if op_type in ("Cast", "BitCast"):
        attributes = {"to": element_type}
    rank = 2
    if op_type == "Where":
        initializers.append(("condition", np.array([[True, False, True], [False, True, False]])))
        nodes = [("Where", ["condition", "x", "y"], ["z"], {})]
    elif op_type == "Reshape":
        initializers.append(("shape", np.array([3, 2], np.int64)))
        nodes = [("Reshape", ["x", "shape"], ["z"], {})]
    elif op_type == "Expand":
        initializers.append(("shape", np.array([2, 2, 3], np.int64)))
        nodes = [("Expand", ["x", "shape"], ["z"], {})]
        rank = 3
    elif op_type == "Transpose":
        nodes = [("Transpose", ["x"], ["z"], {"perm": [1, 0]})]
    elif op_type == "Concat":
        nodes = [("Concat", ["x", "y"], ["z"], {"axis": 0})]
    elif op_type == "Slice":
        initializers += [("starts", np.array([0, 1], np.int64)), ("ends", np.array([1, 3], np.int64))]
        nodes = [("Slice", ["x", "starts", "ends"], ["z"], {})]
    elif op_type == "Pad":
        initializers.append(("pads", np.array([1, 0, 0, 1], np.int64)))
        nodes = [("Slice", ["y", "first", "first_end"], ["value_row"], {}),
                 ("Reshape", ["value_row", "scalar"], ["value"], {}), ("Pad", ["x", "pads", "value"], ["z"], {})]
        initializers += [("first", np.array([0, 0], np.int64)), ("first_end", np.array([1, 1], np.int64)),
                         ("scalar", np.zeros(0, np.int64))]
    elif op_type == "MatMul":
        nodes = [("Transpose", ["y"], ["y_transposed"], {"perm": [1, 0]}),
                 ("MatMul", ["x", "y_transposed"], ["z"], {})]
    elif op_type == "ScatterND":
        initializers.append(("indices", np.array([[1], [0]], np.int64)))
        nodes = [("ScatterND", ["x", "indices", "y"], ["z"], {})]
    elif op_type == "ScatterND add":
        initializers.append(("indices", np.array([[1], [1]], np.int64)))
        nodes = [("ScatterND", ["x", "indices", "y"], ["z"], {"reduction": "add"})]
    elif op_type == "GatherND":
        initializers.append(("indices", np.array([[1, 2], [0, 0]], np.int64)))
        nodes = [("GatherND", ["x", "indices"], ["z"], {})]
        rank = 1
    elif op_type == "GatherElements":
        initializers.append(("indices", np.array([[2, 0, 1], [1, 1, 0]], np.int64)))
        nodes = [("GatherElements", ["x", "indices"], ["z"], {"axis": 1})]
    elif op_type == "TopK":
        initializers.append(("count", np.array([3], np.int64)))
        nodes = [("TopK", ["x", "count"], ["z", "indices"], {"axis": 1, "largest": 0, "sorted": 1})]
    elif op_type in REDUCTIONS:  # over every axis
        nodes = [(op_type, ["x"], ["z"], {"keepdims": 0})]
        rank = 0
    elif op_type in ("ArgMax", "ArgMin"):
        nodes = [(op_type, ["x"], ["z"], {"axis": 1, "keepdims": 0})]
        rank = 1
    elif op_type in ("Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Mod", "Equal", "Less", "LessOrEqual",
                     "Greater", "GreaterOrEqual", "And", "Or", "Xor", "BitwiseAnd", "BitwiseOr", "BitwiseXor",
                     "BitShift"):
        nodes = [(op_type, ["x", "y"], ["z"], attributes)]
    else:
        nodes = [(op_type, ["x"], ["z"], attributes)]
    result_type = _onnx.BOOL if op_type in BOOL_RESULT else element_type
    if op_type in ("ArgMax", "ArgMin"):
        result_type = _onnx.INT64
    return nodes, initializers, result_type, rank


def runs(op_type: str, dtype: np.dtype) -> bool:
    element_type = _onnx.DTYPE_TO_ONNX[dtype]
    values = np.ones((2, 3), dtype)
    nodes, initializers, result_type, rank = nodes_for(op_type, element_type)
    inputs: list[_onnx.ValueInfo]
    if dtype in _runtime.FEED_DTYPES:
        inputs = [("x", element_type, [2, 3]), ("y", element_type, [2, 3])]
        feeds = {"x": values, "y": values}
    else:  # bfloat16: in as its bits
        inputs = [("x_bits", _onnx.UINT16, [2, 3]), ("y_bits", _onnx.UINT16, [2, 3])]
        nodes = [("BitCast", ["x_bits"], ["x"], {"to": element_type}),
                 ("BitCast", ["y_bits"], ["y"], {"to": element_type}), *nodes]
        feeds = {"x_bits": values.view(np.uint16), "y_bits": values.view(np.uint16)}
    output, output_type = "z", result_type
    if _onnx.ONNX_TO_DTYPE[result_type] not in _runtime.FEED_DTYPES:
        nodes.append(("BitCast", ["z"], ["z_bits"], {"to": _onnx.UINT16}))
        output, output_type = "z_bits", _onnx.UINT16
    try:
        session = _runtime.build_and_load(nodes, initializers, inputs,
                                          [(output, output_type, [f"d{index}" for index in range(rank)])])
        session.run(feeds)
    except Exception:  # noqa: BLE001  (no kernel, or none that runs)
        return False
    return True


def where_keeps_negative_zero() -> bool:
    session = _runtime.build_and_load([("Where", ["condition", "x", "y"], ["z"], {})],
                                      [("condition", np.array([True, False]))],
                                      [("x", _onnx.FLOAT, [2]), ("y", _onnx.FLOAT, [2])], [("z", _onnx.FLOAT, [2])])
    (result,) = session.run({"x": np.array([-0.0, 1.0], np.float32), "y": np.array([2.0, -0.0], np.float32)})
    return result.tobytes() == np.array([-0.0, -0.0], np.float32).tobytes()


def reduction(op_type: str, values: np.ndarray) -> np.ndarray:
    element_type = _onnx.DTYPE_TO_ONNX[values.dtype]
    session = _runtime.build_and_load([(op_type, ["x", "axes"], ["z"], {"keepdims": 0})],
                                      [("axes", np.array([1], np.int64))], [("x", element_type, list(values.shape))],
                                      [("z", element_type, [values.shape[0]])])
    return session.run({"x": values})[0]


def integer_sums_wrap() -> bool:
    """Whether ReduceSum wraps around as XLA's sum does, in int32."""
    values = np.array([[np.iinfo(np.int32).min, np.iinfo(np.int32).max, np.iinfo(np.int32).min]], np.int32)
    with np.errstate(over="ignore"):
        return bool(reduction("ReduceSum", values)[0] == values.sum(dtype=np.int32))


def int64_maxima_are_right() -> bool:
    """Whether int64's ReduceMax gives the maximum of a row of 4 elements with one in [2**31, 2**32)."""
    return bool(reduction("ReduceMax", np.array([[0, 2**31, 0, 0]], np.int64))[0] == 2**31)


def float16_chains_round_once() -> bool:
    """Whether (1 + 2**-11) + 2**-11 in float16 Adds gives 1.0009766 (rounded once) rather than 1.0 (each Add)."""
    session = _runtime.build_and_load([("Add", ["x", "y"], ["t"], {}), ("Add", ["t", "y"], ["z"], {})], [],
                                      [("x", _onnx.FLOAT16, [1]), ("y", _onnx.FLOAT16, [1])],
                                      [("z", _onnx.FLOAT16, [1])])
    (result,) = session.run({"x": np.array([1.0], np.float16), "y": np.array([2**-11], np.float16)})
    return bool(result[0] != np.float16(1.0))


dtypes = list(_onnx.DTYPE_TO_ONNX)
results: dict[str, object] = {op_type: sorted(dtype.name for dtype in dtypes if runs(op_type, dtype))
                              for op_type in _lowering.KERNELS}
results["Where keeps -0.0"] = where_keeps_negative_zero()
results["integer ReduceSum wraps"] = integer_sums_wrap()
results["int64 ReduceMax is right"] = int64_maxima_are_right()
results["float16 chains round once"] = float16_chains_round_once()
print(json.dumps(results))
