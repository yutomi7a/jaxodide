"""Lowering of jaxprs to ONNX graphs (ADR 0001, decision 3).

A table from primitive name to a rule that emits ONNX nodes for one equation, with no array API in between. The
specification is XLA's: StableHLO's semantics, and JAX's own lowering rule for each primitive. Where JAX lowers a
primitive by tracing a Python function of simpler primitives (`mlir.lower_fun`), the rule traces the same function,
reached through `_jax_internals`, and lowers its jaxpr (`decomposition`), so that the results follow JAX's own
algorithm. `jit` and the custom derivative calls are inlined.

onnxruntime has kernels for only some dtypes of each operator (`KERNELS`, measured on onnxruntime 1.31.1 and the same
on onnxruntime-web 1.31.1; tests/test_lowering.py checks it). An operation in a dtype without a kernel is computed in
a wider dtype that gives the same result and cast back (`Graph.compute`), as XLA's CPU backend itself computes
bfloat16 and float16 arithmetic in float32; data movement goes through the unsigned integers of the same width.

Results differ from XLA's where onnxruntime computes differently: subnormals are kept where XLA's CPU backend flushes
them to zero, transcendental functions (exp, log, sin, tanh, erf ...) may differ by a few ulp, and float sums
(reductions, dot_general) by their order of summation; float16 and bfloat16 are summed in float32 (scatter-add too).
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import ml_dtypes
import numpy as np

from . import _jax_internals, _onnx, _runtime


class LoweringError(NotImplementedError):
    """A primitive, or a dtype of one, that jaxodide cannot lower to ONNX yet."""


@dataclasses.dataclass(frozen=True)
class Equation:
    """What a rule gets of a jaxpr equation: the avals of its inputs and outputs, and its parameters."""

    primitive: str
    in_avals: Sequence[Any]
    out_avals: Sequence[Any]
    params: dict[str, Any]


def _names(*groups: str) -> frozenset[np.dtype]:
    return frozenset(np.dtype(ml_dtypes.bfloat16 if name == "bfloat16" else name)
                     for group in groups for name in group.split())


_FLOAT = "float32 float64 float16"
_SIGNED = "int8 int16 int32 int64"
_UNSIGNED = "uint8 uint16 uint32 uint64"
_ALL = f"{_FLOAT} bfloat16 {_SIGNED} {_UNSIGNED} bool"

# The dtypes in which onnxruntime 1.31.1's CPU kernels exist for each operator (opset 26). Measured by
# tests/cases/kernel_cases.py, which tests/test_lowering.py runs on onnxruntime and tests/test_pyodide.py on
# onnxruntime-web; both have the same kernels.
KERNELS: dict[str, frozenset[np.dtype]] = {
    "Identity": _names(_ALL), "Cast": _names(_ALL), "BitCast": _names(_ALL.replace(" bool", "")),
    "Neg": _names(_FLOAT, _SIGNED), "Abs": _names(_FLOAT, _SIGNED, _UNSIGNED),
    "Sign": _names(_FLOAT, "bfloat16", _SIGNED, _UNSIGNED),
    **{op: _names(_FLOAT) for op in ("Exp", "Log", "Sin", "Cos", "Tanh", "Sqrt", "Floor", "Ceil", "Round",
                                     "Reciprocal", "Sigmoid")},
    **{op: _names("float32 float16") for op in ("Tan", "Erf", "Sinh", "Cosh", "Asin", "Acos", "Atan", "Asinh",
                                                "Acosh", "Atanh")},
    "IsNaN": _names(_FLOAT, "bfloat16"), "IsInf": _names(_FLOAT, "bfloat16"),
    **{op: _names("bool") for op in ("Not", "And", "Or", "Xor")},
    **{op: _names(_SIGNED, _UNSIGNED) for op in ("BitwiseNot", "BitwiseAnd", "BitwiseOr", "BitwiseXor")},
    **{op: _names(_FLOAT, _SIGNED, _UNSIGNED) for op in ("Add", "Sub", "Mul", "Div", "Less", "LessOrEqual",
                                                         "Greater", "GreaterOrEqual")},
    "Equal": _names(_FLOAT, _SIGNED, _UNSIGNED, "bool"),
    "Pow": _names(_FLOAT, "int32 int64"),
    **{op: _names(_FLOAT, "int8 int32 int64 uint8 uint32 uint64") for op in ("Max", "Min")},
    "Mod": _names(_FLOAT, _SIGNED, _UNSIGNED),  # with fmod=1, which floats need
    "Where": _names("int8 int32 int64 uint8 uint32"),
    "Reshape": _names(_ALL), "Expand": _names(_ALL.replace(" bfloat16", "")),
    "Transpose": _names(_ALL), "Concat": _names(_ALL), "Slice": _names(_ALL),
    "Pad": _names(_FLOAT, "int8 int32 int64 uint8 uint32 uint64 bool"),
    "ScatterND": _names(_ALL),  # without a reduction
    "ScatterND add": _names(_FLOAT.replace(" float16", ""), _SIGNED, _UNSIGNED, "bool"),  # reduction="add"; it wraps
    "GatherND": _names(_ALL), "GatherElements": _names(_ALL),
    "TopK": _names(_FLOAT, _SIGNED, "uint8"),  # with sorted=1; equal values keep their order
    "MatMul": _names(_FLOAT, "int32 int64 uint32 uint64"),
    "BitShift": _names("uint8 uint32 uint64"),
    "ReduceSum": _names(_FLOAT), "ReduceProd": _names(_FLOAT),
    **{op: _names(_FLOAT, "int8 int32 uint8 bool") for op in ("ReduceMax", "ReduceMin")},
    **{op: _names(_FLOAT, "int8 int32 int64 uint8") for op in ("ArgMax", "ArgMin")},
}

# Kernels that onnxruntime has but jaxodide does not use, because they give wrong results (tests/cases/kernel_cases.py
# checks that they still do). Where's float kernels give +0.0 where they select -0.0, so floats are selected by their
# bits. The integer ReduceSum and ReduceProd saturate where XLA's wrap (int32: INT_MIN + INT_MAX + INT_MIN gives
# INT_MIN), and int64's go through double; in onnxruntime (not onnxruntime-web), int64's ReduceMax and ReduceMin are
# wrong for rows of 4 elements with values in [2**31, 2**32) (the maximum of [0, 2**31, 0, 0] is 0). Those reductions
# are folds of elementwise operators.
AVOIDED_KERNELS: dict[str, frozenset[np.dtype]] = {
    "Where": _names(_FLOAT), "ReduceSum": _names("int32 int64"), "ReduceProd": _names("int32 int64"),
    "ReduceMax": _names("int64"), "ReduceMin": _names("int64")}

# Where an operator has no kernel for a dtype, the wider dtype to compute in. For arithmetic each step keeps every
# value exactly, and casting back gives XLA's result: integers wrap the same way, and float32 holds the exact result
# of a float16 or bfloat16 operation closely enough that rounding it again gives the correctly rounded one.
_WIDER: dict[np.dtype, np.dtype] = {np.dtype(narrow): np.dtype(wide) for narrow, wide in (
    ("int8", "int32"), ("int16", "int32"), ("int32", "int64"), ("uint8", "uint32"), ("uint16", "uint32"),
    ("uint32", "int64"), ("float16", "float32"), (ml_dtypes.bfloat16, "float32"), ("bool", "uint8"))}
# For data movement, the unsigned integers of the same width carry the bits of any dtype, and where an operator has
# no kernel for them, these integers carry their values.
_BITS: dict[int, np.dtype] = {1: np.dtype("uint8"), 2: np.dtype("uint16"), 4: np.dtype("uint32"), 8: np.dtype("uint64")}
_BITS_WIDER: dict[np.dtype, np.dtype] = {np.dtype("uint8"): np.dtype("uint32"), np.dtype("uint16"): np.dtype("uint32"),
               np.dtype("uint32"): np.dtype("int64"), np.dtype("uint64"): np.dtype("int64")}
# The floating point dtypes; ml_dtypes' bfloat16 is not a subtype of np.floating for NumPy.
FLOAT_DTYPES = _names(_FLOAT, "bfloat16")


def onnx_type(dtype: np.dtype) -> int:
    try:
        return _onnx.DTYPE_TO_ONNX[np.dtype(dtype)]
    except (KeyError, TypeError):
        raise LoweringError(f"jaxodide cannot lower values of dtype {dtype} to ONNX yet") from None


def kernel_dtype(op_type: str, dtype: np.dtype) -> np.dtype:
    """`dtype`, or the dtype of `_WIDER` to compute `op_type` in where onnxruntime has no kernel for it."""
    compute_dtype = dtype
    while compute_dtype not in KERNELS[op_type]:
        if compute_dtype not in _WIDER:
            raise LoweringError(f"onnxruntime has no {op_type} for {dtype}")
        compute_dtype = _WIDER[compute_dtype]
    return compute_dtype


class Graph:
    """An ONNX graph being built: nodes, constants and inputs, with fresh names for values."""

    def __init__(self) -> None:
        self.nodes: list[_onnx.Node] = []
        self.initializers: list[tuple[str, np.ndarray]] = []
        self.inputs: list[_onnx.ValueInfo] = []
        # The constants of the jaxprs (their `consts`), which become inputs passed on every call (ADR 0001).
        self.const_inputs: list[Any] = []
        self._count = 0

    def name(self, hint: str = "v") -> str:
        self._count += 1
        return f"{hint}{self._count}"

    def op(self, op_type: str, inputs: Sequence[str], attributes: dict[str, Any] | None = None) -> str:
        """Add a node with one output and return the output's name."""
        output = self.name()
        self.nodes.append((op_type, list(inputs), [output], dict(attributes or {})))
        return output

    def constant(self, value: Any, dtype: Any) -> str:
        """A constant of `dtype` in the graph (an initializer)."""
        array = np.asarray(value, dtype=dtype)
        onnx_type(array.dtype)
        name = self.name("c")
        self.initializers.append((name, array))
        return name

    def input(self, dtype: np.dtype, shape: Sequence[int]) -> str:
        """A new input of the model. bfloat16 comes in as its bits (`_runtime.FEED_DTYPES`)."""
        name = self.name("input")
        if dtype in _runtime.FEED_DTYPES:
            self.inputs.append((name, onnx_type(dtype), list(shape)))
            return name
        self.inputs.append((name, onnx_type(_BITS[dtype.itemsize]), list(shape)))
        return self.op("BitCast", [name], {"to": onnx_type(dtype)})

    def cast(self, value: str, source: np.dtype, target: np.dtype) -> str:
        return value if source == target else self.op("Cast", [value], {"to": onnx_type(target)})

    def compute(self, op_type: str, inputs: Sequence[str], dtype: np.dtype, attributes: dict[str, Any] | None = None,
                gives_bool: bool = False) -> str:
        """`op_type` on inputs of `dtype`, in a wider dtype where onnxruntime has no kernel for `dtype`.

        The result is cast back to `dtype`, unless the operator gives bool (`gives_bool`, comparisons). float16 is
        always computed in float32, as bfloat16 is: many of onnxruntime's float16 kernels are its float32 ones
        behind casts, which it leaves out between two such nodes, so that a chain of them rounds to float16 only at
        its end, where XLA rounds each operation ((1 + 2**-11) + 2**-11 would be 1.0009766, not 1.0).
        """
        compute_dtype = kernel_dtype(op_type, np.dtype(np.float32) if dtype == np.float16 else dtype)
        widened = [self.cast(value, dtype, compute_dtype) for value in inputs]
        result = self.op(op_type, widened, attributes)
        return result if gives_bool else self.cast(result, compute_dtype, dtype)

    def move(self, op_type: str, data: Sequence[str], dtype: np.dtype, others: Sequence[str] = (),
             attributes: dict[str, Any] | None = None, *, data_last: bool = True,
             build: Callable[[list[str]], list[str]] | None = None) -> str:
        """`op_type`, which only moves the values of `data`, on their bits where it has no kernel for `dtype`.

        `others` are inputs that are not data (a condition, indices), placed before the data unless `data_last` is
        false; `build`, if given, makes the inputs from the data instead (for data on both sides of other inputs).
        """
        if dtype in KERNELS[op_type]:
            moved = list(data)
            back: Callable[[str], str] = lambda value: value
        elif dtype == np.bool_:
            moved = [self.cast(value, dtype, np.dtype(np.uint8)) for value in data]
            back = lambda value: self.cast(value, np.dtype(np.uint8), dtype)
        else:
            bits = _BITS[dtype.itemsize]
            wide = bits
            while wide not in KERNELS[op_type]:
                wide = _BITS_WIDER[wide]
            moved = [self.cast(value if dtype == bits else self.op("BitCast", [value], {"to": onnx_type(bits)}),
                               bits, wide) for value in data]

            def back(value: str) -> str:
                narrowed = self.cast(value, wide, bits)
                return narrowed if dtype == bits else self.op("BitCast", [narrowed], {"to": onnx_type(dtype)})
        if build is not None:
            inputs = build(moved)
        else:
            inputs = [*others, *moved] if data_last else [*moved, *others]
        return back(self.op(op_type, inputs, attributes))


type Rule = Callable[[Graph, Equation, list[str]], list[str]]
RULES: dict[str, Rule] = {}


def rule(*names: str) -> Callable[[Rule], Rule]:
    def register(function: Rule) -> Rule:
        for name in names:
            RULES[name] = function
        return function
    return register


def lower_jaxpr(graph: Graph, jaxpr: Any, inputs: Sequence[str]) -> list[str]:
    """Emit the nodes of a closed jaxpr (JAX 0.12's `core.Jaxpr`, with its consts) applied to `inputs`, and return
    the names of its outputs. Its consts become inputs of the model."""
    literal_class = _jax_internals.get("Literal")
    values: dict[Any, str] = {}
    for variable, const in zip(jaxpr.constvars, jaxpr.consts, strict=True):
        values[variable] = graph.input(np.dtype(variable.aval.dtype), variable.aval.shape)
        graph.const_inputs.append(const)
    for variable, name in zip(jaxpr.invars, inputs, strict=True):
        values[variable] = name

    def read(atom: Any) -> str:
        if isinstance(atom, literal_class):
            return graph.constant(atom.val, atom.aval.dtype)
        return values[atom]

    for equation in jaxpr.eqns:
        name = equation.primitive.name
        lowering = RULES.get(name)
        if lowering is None:
            raise LoweringError(f"jaxodide cannot lower the primitive {name} to ONNX yet")
        rule_equation = Equation(name, [atom.aval for atom in equation.invars],
                                 [variable.aval for variable in equation.outvars], equation.params)
        outputs = lowering(graph, rule_equation, [read(atom) for atom in equation.invars])
        for variable, output in zip(equation.outvars, outputs, strict=True):
            values[variable] = output
    return [read(atom) for atom in jaxpr.outvars]


def decomposition(function: Callable[..., Any], graph: Graph, equation: Equation, inputs: list[str],
                  **params: Any) -> list[str]:
    """Lower `function(*inputs, **params)`, traced on the equation's input avals: how JAX lowers primitives with
    `mlir.lower_fun`, so that jaxodide follows JAX's own algorithm."""
    import jax  # noqa: PLC0415  (jax is imported once jaxodide is installed)

    # The avals come from a jaxpr, and may be float64 with x64 off (as in JAX's lgamma): they are kept.
    with _jax_internals.get("explicit_x64_dtypes")("allow"):
        shapes = [jax.ShapeDtypeStruct(aval.shape, aval.dtype, weak_type=aval.weak_type) for aval in equation.in_avals]
        closed_jaxpr = jax.make_jaxpr(lambda *args: function(*args, **params))(*shapes)
    outputs = lower_jaxpr(graph, closed_jaxpr, inputs)
    return outputs


# ---------------------------------------------------------------- calls, inlined


@rule("jit")
def _jit(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    return lower_jaxpr(graph, equation.params["jaxpr"], inputs)


@rule("custom_jvp_call", "custom_vjp_call")
def _custom_call(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    # Evaluated as the primal function; the derivative rules are for JAX's transformations, which ran already.
    return lower_jaxpr(graph, equation.params["call_jaxpr"], inputs)


# ---------------------------------------------------------------- elementwise


def _dtype(equation: Equation, index: int = 0) -> np.dtype:
    return np.dtype(equation.in_avals[index].dtype)


def _is_float(dtype: np.dtype) -> bool:
    return dtype in FLOAT_DTYPES


def _unary(op_type: str) -> Rule:
    def lower(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        return [graph.compute(op_type, inputs, _dtype(equation))]
    return lower


def _binary(op_type: str, attributes: dict[str, Any] | None = None) -> Rule:
    def lower(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        return [graph.compute(op_type, inputs, _dtype(equation), attributes)]
    return lower


for _primitive, _op_type in (("add", "Add"), ("add_any", "Add"), ("sub", "Sub"), ("mul", "Mul")):
    RULES[_primitive] = _binary(_op_type)
for _primitive, _op_type in (("exp", "Exp"), ("log", "Log"), ("sin", "Sin"), ("cos", "Cos"), ("tanh", "Tanh"),
                             ("sqrt", "Sqrt"), ("floor", "Floor"), ("ceil", "Ceil"), ("abs", "Abs")):
    RULES[_primitive] = _unary(_op_type)
# onnxruntime's Erf has no float64 kernel, so float64 raises LoweringError; bfloat16 is computed in float32.
RULES["erf"] = _unary("Erf")


@rule("neg")
def _neg(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    dtype = _dtype(equation)
    if np.issubdtype(dtype, np.unsignedinteger):  # no Neg for unsigned integers: 0 - x wraps as XLA's negate does
        return [graph.compute("Sub", [graph.constant(0, dtype), inputs[0]], dtype)]
    return [graph.compute("Neg", inputs, dtype)]


@rule("sign")
def _sign(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    dtype = _dtype(equation)
    (operand,) = inputs
    if not _is_float(dtype):
        return [graph.compute("Sign", inputs, dtype)]
    # XLA's sign keeps -0.0 and NaN: x itself where x is zero or NaN.
    keep = graph.op("Or", [graph.compute("Equal", [operand, graph.constant(0, dtype)], dtype, gives_bool=True),
                           graph.compute("IsNaN", [operand], dtype, gives_bool=True)])
    return [graph.move("Where", [operand, graph.compute("Sign", inputs, dtype)], dtype, [keep])]


@rule("round")
def _round(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    dtype = _dtype(equation)
    (operand,) = inputs
    if equation.params["rounding_method"] == 1:  # TO_NEAREST_EVEN, which ONNX's Round does
        return [graph.compute("Round", inputs, dtype)]
    # AWAY_FROM_ZERO. floor(|x| + 0.5) would round 0.49999997 up, since the sum rounds to 1.0: the fraction |x| - floor(|x|)
    # is exact. inf gives a NaN fraction, so it stays inf; NaN stays NaN; zeros keep their sign.
    if dtype.itemsize < 4:
        operand = graph.cast(operand, dtype, np.dtype(np.float32))
    compute_dtype = dtype if dtype.itemsize >= 4 else np.dtype(np.float32)
    magnitude = graph.op("Abs", [operand])
    whole = graph.op("Floor", [magnitude])
    fraction = graph.op("Sub", [magnitude, whole])
    half = graph.op("GreaterOrEqual", [fraction, graph.constant(0.5, compute_dtype)])
    rounded = graph.op("Add", [whole, graph.op("Cast", [half], {"to": onnx_type(compute_dtype)})])
    negative = graph.op("Less", [operand, graph.constant(0, compute_dtype)])
    zero = graph.op("Equal", [operand, graph.constant(0, compute_dtype)])
    result = graph.move("Where", [graph.op("Neg", [rounded]), rounded], compute_dtype, [negative])
    result = graph.move("Where", [operand, result], compute_dtype, [zero])
    return [graph.cast(result, compute_dtype, dtype)]


@rule("integer_pow")
def _integer_pow(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    # As JAX's lowering: multiplications for 2 and 3, a division for -1, JAX's own `_integer_pow` otherwise.
    dtype = _dtype(equation)
    (operand,) = inputs
    exponent = equation.params["y"]
    if exponent == 1:
        return [operand]
    if exponent == 2:
        return [graph.compute("Mul", [operand, operand], dtype)]
    if exponent == 3:
        return [graph.compute("Mul", [graph.compute("Mul", [operand, operand], dtype), operand], dtype)]
    if exponent == -1:
        return [_divide(graph, graph.constant(1, dtype), operand, dtype)]
    return decomposition(_jax_internals.get("integer_pow"), graph, equation, inputs, y=exponent)


def _divide(graph: Graph, dividend: str, divisor: str, dtype: np.dtype) -> str:
    """XLA's divide. For integers, it truncates, x / 0 is -1 (all bits set) and INT_MIN / -1 is INT_MIN, where
    onnxruntime's Div raises on the first and traps with SIGFPE on the second, killing the process."""
    if _is_float(dtype):
        return graph.compute("Div", [dividend, divisor], dtype)
    zero = graph.compute("Equal", [divisor, graph.constant(0, dtype)], dtype, gives_bool=True)
    unsafe = zero
    if np.issubdtype(dtype, np.signedinteger):
        overflow = graph.op("And", [
            graph.compute("Equal", [dividend, graph.constant(np.iinfo(dtype).min, dtype)], dtype,
                          gives_bool=True),
            graph.compute("Equal", [divisor, graph.constant(-1, dtype)], dtype, gives_bool=True)])
        unsafe = graph.op("Or", [zero, overflow])
    safe_divisor = graph.move("Where", [graph.constant(1, dtype), divisor], dtype, [unsafe])
    quotient = graph.compute("Div", [dividend, safe_divisor], dtype)  # INT_MIN / 1 is INT_MIN, as XLA gives
    return graph.move("Where", [graph.constant(-1 if np.issubdtype(dtype, np.signedinteger) else np.iinfo(dtype).max,
                                               dtype), quotient], dtype, [zero])


@rule("div")
def _div(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    return [_divide(graph, *inputs, _dtype(equation))]


@rule("rem")
def _rem(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """XLA's remainder: the sign of the dividend (C's fmod). For integers, x % 0 is x and INT_MIN % -1 is 0.

    Integers are computed as x - (x / y) * y with a safe divisor: onnxruntime's integer Mod with fmod=1 goes through
    double, which is inexact for 64-bit values beyond 2**53.
    """
    dtype = _dtype(equation)
    dividend, divisor = inputs
    if _is_float(dtype):
        return [graph.compute("Mod", inputs, dtype, {"fmod": 1})]
    zero = graph.compute("Equal", [divisor, graph.constant(0, dtype)], dtype, gives_bool=True)
    unsafe = zero
    if np.issubdtype(dtype, np.signedinteger):
        unsafe = graph.op("Or", [zero, graph.compute("Equal", [divisor, graph.constant(-1, dtype)], dtype,
                                                     gives_bool=True)])
    # x % -1 is 0 for every x, and with a divisor of 1 the formula gives 0 without overflowing.
    safe_divisor = graph.move("Where", [graph.constant(1, dtype), divisor], dtype, [unsafe])
    quotient = graph.compute("Div", [dividend, safe_divisor], dtype)
    remainder = graph.compute("Sub", [dividend, graph.compute("Mul", [quotient, safe_divisor], dtype)], dtype)
    return [graph.move("Where", [dividend, remainder], dtype, [zero])]


def _maximum_or_minimum(graph: Graph, left: str, right: str, dtype: np.dtype, maximum: bool) -> str:
    """XLA's max and min propagate NaN and order -0.0 below +0.0 (IEEE 754-2019's maximum and minimum)."""
    result = graph.compute("Max" if maximum else "Min", [left, right], dtype)
    if not _is_float(dtype):
        return result
    # onnxruntime gives either zero for max(-0.0, 0.0) and min(-0.0, 0.0). Where the operands are equal, the AND of
    # their bits is the maximum (+0.0 unless both are -0.0), the OR the minimum; for other equal values both are x.
    bits = _BITS[dtype.itemsize]
    left_bits, right_bits = (graph.op("BitCast", [value], {"to": onnx_type(bits)}) for value in (left, right))
    combined = graph.op("BitCast", [graph.op("BitwiseAnd" if maximum else "BitwiseOr", [left_bits, right_bits])],
                        {"to": onnx_type(dtype)})
    equal = graph.compute("Equal", [left, right], dtype, gives_bool=True)
    return graph.move("Where", [combined, result], dtype, [equal])


@rule("max", "min")
def _max_min(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    return [_maximum_or_minimum(graph, *inputs, _dtype(equation), equation.primitive == "max")]


@rule("clamp")
def _clamp(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """`clamp(low, operand, high)`: XLA's min(max(operand, low), high), so a NaN bound gives NaN and a low bound above
    the high one gives the high one. The bounds are scalars or of the operand's shape."""
    low, operand, high = inputs
    dtype = _dtype(equation, 1)
    return [_maximum_or_minimum(graph, _maximum_or_minimum(graph, operand, low, dtype, True), high, dtype, False)]


@rule("pow")
def _pow(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    base_dtype, exponent_dtype = _dtype(equation, 0), _dtype(equation, 1)
    base, exponent = inputs
    if exponent_dtype != base_dtype:  # an integer exponent of a float base
        exponent = graph.cast(exponent, exponent_dtype, base_dtype)
    return [graph.compute("Pow", [base, exponent], base_dtype)]


def _fused_multiply_add(graph: Graph, a: str, b: str, c: str) -> str:
    """float32 `a * b + c` rounded once, computed in float64. The product is exact there (48 bits), and the sum's
    rounding error is TwoSum's exact one; where it is not 0 and the sum's last bit is even, the sum moves one ulp
    towards the error, which rounds it to odd. Rounding to odd in float64 and then to nearest in float32 gives the
    correctly rounded float32 result, since float64 has more than 24 + 2 bits (Boldo and Melquiond, 2008)."""
    float32, float64, int64 = np.dtype(np.float32), np.dtype(np.float64), np.dtype(np.int64)
    a, b, c = (graph.cast(value, float32, float64) for value in (a, b, c))
    product = graph.op("Mul", [a, b])
    total = graph.op("Add", [product, c])
    part = graph.op("Sub", [total, product])
    error = graph.op("Add", [graph.op("Sub", [product, graph.op("Sub", [total, part])]), graph.op("Sub", [c, part])])
    zero = graph.constant(0, float64)
    # An infinite or NaN sum has a NaN error, and no rounding to fix.
    inexact = graph.op("Not", [graph.op("Or", [graph.op("Equal", [error, zero]), graph.op("IsNaN", [error])])])
    bits = graph.op("BitCast", [total], {"to": onnx_type(int64)})
    even = graph.op("Equal", [graph.op("BitwiseAnd", [bits, graph.constant(1, int64)]), graph.constant(0, int64)])
    # The bits order the magnitude: + 1 moves away from zero, which is towards the error where both have its sign.
    away = graph.op("Equal", [graph.op("Less", [error, zero]), graph.op("Less", [total, zero])])
    step = graph.op("Where", [away, graph.constant(1, int64), graph.constant(-1, int64)])
    odd = graph.op("Where", [graph.op("And", [inexact, even]), graph.op("Add", [bits, step]), bits])
    return graph.cast(graph.op("BitCast", [odd], {"to": onnx_type(float64)}), float64, float32)


@rule("fma", "fmuladd")
def _fma(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """`a * b + c` rounded once, as XLA's CPU backend computes fma, and fmuladd in float32 (`_fused_multiply_add`).
    fmuladd in float16 and bfloat16 is a float32 fma rounded to the dtype, as JAX lowers it for the CPU; XLA's CPU
    backend rejects fma in those.

    float64 fmuladd is a multiply and an add, each rounded, which fmuladd allows (JAX lowers it so for TPUs); XLA's
    CPU backend fuses them, so the results may differ in the last bit, or more where the add cancels the product.
    float64 fma is not done yet: rounding once needs an exact product in float64 itself."""
    dtype = _dtype(equation)
    float32 = np.dtype(np.float32)
    if dtype == float32:
        return [_fused_multiply_add(graph, *inputs)]
    if equation.primitive == "fmuladd" and dtype.itemsize == 2:
        widened = [graph.cast(value, dtype, float32) for value in inputs]
        return [graph.cast(_fused_multiply_add(graph, *widened), float32, dtype)]
    if equation.primitive == "fmuladd" and dtype == np.float64:
        return [graph.op("Add", [graph.op("Mul", inputs[:2]), inputs[2]])]
    raise LoweringError(f"jaxodide cannot lower {equation.primitive} of {dtype} to ONNX yet")


@rule("log1p")
def _log1p(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """log(1 + x), accurate for small x where 1 + x rounds: with u = 1 + x, log(u) * (x / (u - 1)) corrects for that
    rounding (Goldberg, 1991), and is x itself where u is 1. ONNX has no log1p; XLA's CPU backend has its own, so
    the results may differ by a few ulp. float16 and bfloat16 are computed in float32."""
    dtype = _dtype(equation)
    compute_dtype = np.dtype(np.float32) if dtype.itemsize == 2 else dtype
    value = graph.cast(inputs[0], dtype, compute_dtype)
    one = graph.constant(1, compute_dtype)
    shifted = graph.op("Add", [value, one])
    ratio = graph.op("Div", [value, graph.op("Sub", [shifted, one])])
    corrected = graph.op("Mul", [graph.op("Log", [shifted]), ratio])
    # Where u is 1 the ratio is 0 / 0, and where x is +inf it is inf / inf; log1p is x in both.
    exact = graph.op("Or", [graph.op("Equal", [shifted, one]), graph.op("IsInf", [value], {"detect_negative": 0})])
    result = graph.move("Where", [value, corrected], compute_dtype, [exact])
    return [graph.cast(result, compute_dtype, dtype)]


@rule("logistic")
def _logistic(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """As JAX lowers it for the CPU (`logistic_impl`): 1 / (1 + exp(-x)), so it differs from XLA only by exp."""
    return decomposition(_jax_internals.get("logistic_impl"), graph, equation, inputs, **equation.params)


@rule("lgamma")
def _lgamma(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """JAX's own algorithm (`lgamma_impl`), as JAX lowers lgamma for the CPU without jaxlib's custom call, which gives
    the same bits: float32 computed in float64, float16 and bfloat16 in float32 and rounded to the dtype."""
    import jax  # noqa: PLC0415  (jax is imported once jaxodide is installed)

    lgamma_impl = _jax_internals.get("lgamma_impl")
    dtype = _dtype(equation)

    def function(value: Any) -> Any:
        if dtype in (np.float32, np.float64):
            return lgamma_impl(value, use_f64_for_f32=True)
        widened = jax.lax.convert_element_type(value, np.float32)
        return jax.lax.convert_element_type(lgamma_impl(widened, use_f64_for_f32=True), dtype)
    return decomposition(function, graph, equation, inputs)


@rule("polynomial")
def _polynomial(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """As JAX lowers it (`polynomial_lower`): Horner's rule, with fmuladd for floats."""
    return decomposition(_jax_internals.get("polynomial_lower"), graph, equation, inputs, **equation.params)


# ---------------------------------------------------------------- comparisons and logic


def _comparison(op_type: str, negate: bool = False) -> Rule:
    def lower(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        result = graph.compute(op_type, inputs, _dtype(equation), gives_bool=True)
        return [graph.op("Not", [result]) if negate else result]
    return lower


for _primitive, _op_type in (("eq", "Equal"), ("lt", "Less"), ("le", "LessOrEqual"), ("gt", "Greater"),
                             ("ge", "GreaterOrEqual")):
    RULES[_primitive] = _comparison(_op_type)
RULES["ne"] = _comparison("Equal", negate=True)


def _total_order_comparison(op_type: str) -> Rule:
    """XLA's TOTALORDER comparisons (eq_to, le_to, lt_to): floats in IEEE 754's totalOrder, -NaN < -inf < ... < -0.0
    < +0.0 < ... < +inf < +NaN, NaNs by their payloads, compared as integer keys; other dtypes by their values."""
    def lower(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        dtype = _dtype(equation)
        if not _is_float(dtype):
            return [graph.compute(op_type, inputs, dtype, gives_bool=True)]
        keys = [_sort_keys(graph, operand, dtype, total_order=True) for operand in inputs]
        return [graph.compute(op_type, keys, _KEY_DTYPES[dtype.itemsize], gives_bool=True)]
    return lower


for _primitive, _op_type in (("eq_to", "Equal"), ("le_to", "LessOrEqual"), ("lt_to", "Less")):
    RULES[_primitive] = _total_order_comparison(_op_type)


def _logical(boolean: str, bitwise: str) -> Rule:
    def lower(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        dtype = _dtype(equation)
        return [graph.compute(boolean if dtype == np.bool_ else bitwise, inputs, dtype)]
    return lower


RULES["and"] = _logical("And", "BitwiseAnd")
RULES["or"] = _logical("Or", "BitwiseOr")
RULES["xor"] = _logical("Xor", "BitwiseXor")
RULES["not"] = _logical("Not", "BitwiseNot")


@rule("square")
def _square(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    return [graph.compute("Mul", [inputs[0], inputs[0]], _dtype(equation))]


@rule("one_minus_square")
def _one_minus_square(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """(1 + x) * (1 - x), as JAX lowers it."""
    dtype = _dtype(equation)
    one = graph.constant(1, dtype)
    return [graph.compute("Mul", [graph.compute("Add", [one, inputs[0]], dtype),
                                  graph.compute("Sub", [one, inputs[0]], dtype)], dtype)]


# ---------------------------------------------------------------- bits


def _unsigned(dtype: np.dtype) -> np.dtype:
    return _BITS[dtype.itemsize]


def _as_unsigned(graph: Graph, value: str, dtype: np.dtype) -> str:
    """The bits of an integer or float value as the unsigned integer of the same width."""
    unsigned = _unsigned(dtype)
    return value if dtype == unsigned else graph.op("BitCast", [value], {"to": onnx_type(unsigned)})


def _from_unsigned(graph: Graph, value: str, dtype: np.dtype) -> str:
    return value if dtype == _unsigned(dtype) else graph.op("BitCast", [value], {"to": onnx_type(dtype)})


def _shift(graph: Graph, value: str, amount: str, unsigned: np.dtype, direction: str) -> str:
    """onnxruntime's BitShift of unsigned integers, for amounts below the width."""
    return graph.compute("BitShift", [value, amount], unsigned, {"direction": direction})


def _shift_by(graph: Graph, value: str, amount: int, unsigned: np.dtype, direction: str) -> str:
    return _shift(graph, value, graph.constant(amount, unsigned), unsigned, direction)


def _shift_rule(kind: str) -> Rule:
    """XLA's shifts: an amount at or above the width (negative ones too, read as unsigned) shifts every bit out, so
    shift_left and shift_right_logical give 0 and shift_right_arithmetic gives the sign bit everywhere. The operands
    are shifted as unsigned integers of their width (onnxruntime's BitShift is defined for those, below the width)."""
    def lower(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        dtype = _dtype(equation)
        unsigned = _unsigned(dtype)
        width = 8 * dtype.itemsize
        value, amount = (_as_unsigned(graph, name, dtype) for name in inputs)
        too_far = graph.compute("GreaterOrEqual", [amount, graph.constant(width, unsigned)], unsigned,
                                gives_bool=True)
        if kind == "arithmetic":  # as many sign bits as the amount says, at most all but one
            amount = graph.move("Where", [graph.constant(width - 1, unsigned), amount], unsigned, [too_far])
            signed = np.dtype(f"int{width}")
            negative = graph.compute("Less", [graph.op("BitCast", [value], {"to": onnx_type(signed)}),
                                              graph.constant(0, signed)], signed, gives_bool=True)
            inverted = graph.compute("BitwiseNot", [value], unsigned)
            shifted = graph.move("Where", [graph.compute("BitwiseNot", [_shift(graph, inverted, amount, unsigned,
                                                                                "RIGHT")], unsigned),
                                           _shift(graph, value, amount, unsigned, "RIGHT")], unsigned, [negative])
            return [_from_unsigned(graph, shifted, dtype)]
        safe_amount = graph.move("Where", [graph.constant(0, unsigned), amount], unsigned, [too_far])
        shifted = _shift(graph, value, safe_amount, unsigned, "LEFT" if kind == "left" else "RIGHT")
        return [_from_unsigned(graph, graph.move("Where", [graph.constant(0, unsigned), shifted], unsigned,
                                                 [too_far]), dtype)]
    return lower


RULES["shift_left"] = _shift_rule("left")
RULES["shift_right_logical"] = _shift_rule("logical")
RULES["shift_right_arithmetic"] = _shift_rule("arithmetic")


def _population_count(graph: Graph, value: str, unsigned: np.dtype) -> str:
    """The number of set bits of each unsigned integer, by adding neighbouring groups of bits (2, 4, 8, then all the
    bytes, by a multiplication whose top byte is their sum)."""
    width = 8 * unsigned.itemsize

    def pattern(byte: int) -> str:
        return graph.constant(int.from_bytes(bytes([byte]) * unsigned.itemsize, "little"), unsigned)

    def masked(operand: str, mask: str) -> str:
        return graph.compute("BitwiseAnd", [operand, mask], unsigned)

    pairs = graph.compute("Sub", [value, masked(_shift_by(graph, value, 1, unsigned, "RIGHT"), pattern(0x55))],
                          unsigned)
    nibbles = graph.compute("Add", [masked(pairs, pattern(0x33)),
                                    masked(_shift_by(graph, pairs, 2, unsigned, "RIGHT"), pattern(0x33))], unsigned)
    count = masked(graph.compute("Add", [nibbles, _shift_by(graph, nibbles, 4, unsigned, "RIGHT")], unsigned),
                   pattern(0x0F))
    if width == 8:
        return count
    return _shift_by(graph, graph.compute("Mul", [count, pattern(0x01)], unsigned), width - 8, unsigned, "RIGHT")


@rule("population_count")
def _population_count_rule(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    dtype = _dtype(equation)
    unsigned = _unsigned(dtype)
    return [_from_unsigned(graph, _population_count(graph, _as_unsigned(graph, inputs[0], dtype), unsigned), dtype)]


@rule("clz")
def _clz(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """The width less the number of bits of x | x >> 1 | x >> 2 ..., which sets every bit below the highest one."""
    dtype = _dtype(equation)
    unsigned = _unsigned(dtype)
    width = 8 * dtype.itemsize
    value = _as_unsigned(graph, inputs[0], dtype)
    step = 1
    while step < width:
        value = graph.compute("BitwiseOr", [value, _shift_by(graph, value, step, unsigned, "RIGHT")], unsigned)
        step *= 2
    count = graph.compute("Sub", [graph.constant(width, unsigned), _population_count(graph, value, unsigned)],
                          unsigned)
    return [_from_unsigned(graph, count, dtype)]


@rule("bitcast_convert_type")
def _bitcast_convert_type(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """The same bits in another dtype. Between widths, a wider element is the narrower ones along a new last axis,
    the first one the lowest bits (little-endian, as on XLA's CPU backend)."""
    source, target = _dtype(equation), np.dtype(equation.params["new_dtype"])
    onnx_type(target)
    value = inputs[0]
    if source == target:
        return [value]
    if source.itemsize == target.itemsize:
        return [graph.op("BitCast", [value], {"to": onnx_type(target)})]
    shape = list(equation.in_avals[0].shape)
    if source.itemsize > target.itemsize:
        wide, narrow = _unsigned(source), _unsigned(target)
        bits = _as_unsigned(graph, value, source)
        parts = [graph.cast(_shift_by(graph, bits, 8 * narrow.itemsize * index, wide, "RIGHT") if index else bits,
                            wide, narrow)
                 for index in range(source.itemsize // target.itemsize)]
        stacked = graph.op("Concat", [reshape(graph, part, [*shape, 1]) for part in parts], {"axis": len(shape)})
        return [_from_unsigned(graph, stacked, target)]
    wide, narrow = _unsigned(target), _unsigned(source)
    bits = _as_unsigned(graph, value, source)
    result = None
    for index in range(shape[-1]):
        part = graph.cast(reshape(graph, _slice(graph, bits, [0] * (len(shape) - 1) + [index],
                                                shape[:-1] + [index + 1]), shape[:-1]), narrow, wide)
        if index:
            part = _shift_by(graph, part, 8 * narrow.itemsize * index, wide, "LEFT")
        result = part if result is None else graph.compute("BitwiseOr", [result, part], wide)
    assert result is not None
    return [_from_unsigned(graph, result, target)]


@rule("is_finite")
def _is_finite(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    dtype = _dtype(equation)
    nan = graph.compute("IsNaN", inputs, dtype, gives_bool=True)
    infinite = graph.compute("IsInf", inputs, dtype, gives_bool=True)
    return [graph.op("Not", [graph.op("Or", [nan, infinite])])]


@rule("select_n")
def _select_n(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """`select_n(which, *cases)`: cases[which], with a bool `which` for two cases or an int32 one for more."""
    which, *cases = inputs
    which_dtype = _dtype(equation)
    dtype = _dtype(equation, 1)
    if len(cases) == 1:
        return [cases[0]]
    if which_dtype == np.bool_:
        return [graph.move("Where", [cases[1], cases[0]], dtype, [which])]
    result = cases[-1]
    for index in range(len(cases) - 2, -1, -1):
        chosen = graph.compute("Equal", [which, graph.constant(index, which_dtype)], which_dtype,
                               gives_bool=True)
        result = graph.move("Where", [cases[index], result], dtype, [chosen])
    return [result]


@rule("convert_element_type")
def _convert_element_type(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    source, target = _dtype(equation), np.dtype(equation.params["new_dtype"])
    (operand,) = inputs
    if source == target:
        return [operand]
    onnx_type(target)
    if target == np.bool_:
        nonzero = graph.compute("Equal", [operand, graph.constant(0, source)], source, gives_bool=True)
        return [graph.op("Not", [nonzero])]
    if _is_float(source) and not _is_float(target):
        return [_float_to_integer(graph, operand, source, target)]
    return [graph.op("Cast", [operand], {"to": onnx_type(target)})]


def _float_to_integer(graph: Graph, operand: str, source: np.dtype, target: np.dtype) -> str:
    """XLA's conversion: towards zero, saturating at the target's limits, NaN to 0. onnxruntime's Cast of a value out
    of range is C's undefined behaviour."""
    if source.itemsize < 4:  # float16, bfloat16: every one of their values is exact in float32
        operand, source = graph.cast(operand, source, np.dtype(np.float32)), np.dtype(np.float32)
    info = np.iinfo(target)
    # The float nearest the largest integer may be above it (float32(2**31 - 1) is 2**31): at and above it, saturate.
    high, low = np.array(info.max, source), np.array(info.min, source)
    too_high = graph.compute("GreaterOrEqual", [operand, graph.constant(high, source)], source, gives_bool=True)
    too_low = graph.compute("LessOrEqual", [operand, graph.constant(low, source)], source, gives_bool=True)
    nan = graph.compute("IsNaN", [operand], source, gives_bool=True)
    outside = graph.op("Or", [graph.op("Or", [too_high, too_low]), nan])
    safe = graph.move("Where", [graph.constant(0, source), operand], source, [outside])
    result = graph.op("Cast", [safe], {"to": onnx_type(target)})
    result = graph.move("Where", [graph.constant(info.max, target), result], target, [too_high])
    return graph.move("Where", [graph.constant(info.min, target), result], target, [too_low])


# ---------------------------------------------------------------- data movement


def shape_constant(graph: Graph, shape: Sequence[int]) -> str:
    return graph.constant(np.array(shape, np.int64), np.int64)


def reshape(graph: Graph, value: str, shape: Sequence[int]) -> str:
    """Reshape to `shape`; allowzero, since otherwise ONNX takes a 0 in the shape for "the input's size"."""
    return graph.op("Reshape", [value, shape_constant(graph, shape)], {"allowzero": 1})


@rule("broadcast_in_dim")
def _broadcast_in_dim(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """Operand dimension i becomes dimension broadcast_dimensions[i] of `shape`; the others are new."""
    dtype = _dtype(equation)
    (operand,) = inputs
    shape = tuple(equation.params["shape"])
    operand_shape = tuple(equation.in_avals[0].shape)
    if operand_shape == shape:
        return [operand]
    placed = [1] * len(shape)
    for index, dimension in enumerate(equation.params["broadcast_dimensions"]):
        placed[dimension] = operand_shape[index]
    if tuple(placed) != operand_shape:
        operand = reshape(graph, operand, placed)
    if tuple(placed) == shape:
        return [operand]
    return [graph.move("Expand", [operand], dtype, [shape_constant(graph, shape)], data_last=False)]


def _index_vector(graph: Graph, indices: Sequence[str], index_dtypes: Sequence[np.dtype]) -> str:
    """Scalar indices as one int64 vector."""
    columns = [reshape(graph, graph.cast(index, dtype, np.dtype(np.int64)), [1])
               for index, dtype in zip(indices, index_dtypes, strict=True)]
    return columns[0] if len(columns) == 1 else graph.op("Concat", columns, {"axis": 0})


def _clamped_starts(graph: Graph, equation: Equation, indices: list[str], sizes: Sequence[int],
                    first_index: int) -> str:
    """XLA's dynamic slicing clamps each start index into [0, dimension - size], so that the slice fits."""
    operand_shape = equation.in_avals[0].shape
    index_dtypes = [np.dtype(aval.dtype) for aval in equation.in_avals[first_index:]]
    starts = _index_vector(graph, indices, index_dtypes)
    highest = shape_constant(graph, [dimension - size for dimension, size in zip(operand_shape, sizes, strict=True)])
    return graph.op("Min", [graph.op("Max", [starts, shape_constant(graph, [0] * len(sizes))]), highest])


@rule("iota")
def _iota(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """0, 1, 2 ... along `dimension`, in `dtype` (as XLA converts each integer)."""
    dtype, shape, dimension = np.dtype(equation.params["dtype"]), equation.params["shape"], equation.params["dimension"]
    count = shape[dimension]
    values = graph.op("Range", [graph.constant(0, np.int64), graph.constant(count, np.int64),
                                graph.constant(1, np.int64)])
    values = graph.op("Cast", [values], {"to": onnx_type(dtype)})
    placed = [1] * len(shape)
    placed[dimension] = count
    values = reshape(graph, values, placed)
    if tuple(placed) == tuple(shape):
        return [values]
    return [graph.move("Expand", [values], dtype, [shape_constant(graph, shape)], data_last=False)]


@rule("reshape")
def _reshape(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    if equation.params["dimensions"] is not None:
        raise LoweringError("jaxodide cannot lower reshape with dimensions yet")
    return [reshape(graph, inputs[0], equation.out_avals[0].shape)]


@rule("squeeze")
def _squeeze(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    return [reshape(graph, inputs[0], equation.out_avals[0].shape)]


@rule("transpose")
def _transpose(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    return [graph.op("Transpose", inputs, {"perm": list(equation.params["permutation"])})]


@rule("concatenate")
def _concatenate(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    return [graph.op("Concat", inputs, {"axis": equation.params["dimension"]})]


def _slice(graph: Graph, operand: str, starts: Sequence[int], limits: Sequence[int],
           strides: Sequence[int] | None = None) -> str:
    rank = len(starts)
    inputs = [operand, shape_constant(graph, starts), shape_constant(graph, limits),
              shape_constant(graph, list(range(rank)))]
    if strides is not None and any(stride != 1 for stride in strides):
        inputs.append(shape_constant(graph, strides))
    return graph.op("Slice", inputs)


@rule("slice")
def _static_slice(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    params = equation.params
    if not equation.in_avals[0].shape:
        return [inputs[0]]
    return [_slice(graph, inputs[0], params["start_indices"], params["limit_indices"], params["strides"])]


@rule("rev")
def _rev(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    dimensions = list(equation.params["dimensions"])
    if not dimensions:
        return [inputs[0]]
    # From the last element to before the first: an end below -size means "through index 0".
    smallest = np.iinfo(np.int64).min
    return [graph.op("Slice", [inputs[0], shape_constant(graph, [-1] * len(dimensions)),
                               shape_constant(graph, [smallest] * len(dimensions)), shape_constant(graph, dimensions),
                               shape_constant(graph, [-1] * len(dimensions))])]


@rule("split")
def _split(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    shape = equation.in_avals[0].shape
    axis = equation.params["axis"]
    outputs = []
    start = 0
    for size in equation.params["sizes"]:
        starts = [0] * len(shape)
        limits = list(shape)
        starts[axis], limits[axis] = start, start + size
        outputs.append(_slice(graph, inputs[0], starts, limits))
        start += size
    return outputs


@rule("unstack")
def _unstack(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """Each index along `axis`, sliced out without that axis, as JAX lowers unstack."""
    shape = equation.in_avals[0].shape
    axis = equation.params["axis"]
    outputs = []
    for index, out_aval in enumerate(equation.out_avals):
        starts = [0] * len(shape)
        limits = list(shape)
        starts[axis], limits[axis] = index, index + 1
        outputs.append(reshape(graph, _slice(graph, inputs[0], starts, limits), out_aval.shape))
    return outputs


@rule("pad")
def _pad(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """XLA's pad: `interior` padding values between neighbours, then `low` and `high` ones at the ends, where negative
    ones remove elements instead."""
    dtype = _dtype(equation)
    operand, padding_value = inputs
    shape = list(equation.in_avals[0].shape)
    config = equation.params["padding_config"]
    for axis, (_, _, interior) in enumerate(config):
        if interior == 0 or shape[axis] == 0:
            continue
        # Each element followed by `interior` padding values, along a new axis, then all but the last ones.
        expanded = shape[:axis + 1] + [1] + shape[axis + 1:]
        spread = reshape(graph, operand, expanded)
        pads = [0] * len(expanded) * 2
        pads[len(expanded) + axis + 1] = interior
        padded_shape = list(expanded)
        padded_shape[axis + 1] = 1 + interior
        spread = _pad_node(graph, spread, padding_value, pads, dtype)
        merged = shape[:axis] + [shape[axis] * (1 + interior)] + shape[axis + 1:]
        operand = reshape(graph, spread, merged)
        limits = list(merged)
        limits[axis] = shape[axis] + (shape[axis] - 1) * interior
        operand = _slice(graph, operand, [0] * len(merged), limits)
        shape = limits
    if any(low < 0 or high < 0 for low, high, _ in config):  # remove first, so that the pads below are positive
        starts = [max(-low, 0) for low, _, _ in config]
        limits = [size - max(-high, 0) for size, (_, high, _) in zip(shape, config, strict=True)]
        operand = _slice(graph, operand, starts, limits)
    pads = [max(low, 0) for low, _, _ in config] + [max(high, 0) for _, high, _ in config]
    if any(pads):
        operand = _pad_node(graph, operand, padding_value, pads, dtype)
    return [operand]


def _pad_node(graph: Graph, operand: str, padding_value: str, pads: Sequence[int], dtype: np.dtype) -> str:
    pads_name = shape_constant(graph, pads)
    return graph.move("Pad", [operand, padding_value], dtype,
                      build=lambda moved: [moved[0], pads_name, moved[1]])


@rule("dynamic_slice")
def _dynamic_slice(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    operand, *indices = inputs
    sizes = equation.params["slice_sizes"]
    if not sizes:
        return [operand]
    starts = _clamped_starts(graph, equation, indices, sizes, 1)
    limits = graph.op("Add", [starts, shape_constant(graph, sizes)])
    return [graph.op("Slice", [operand, starts, limits, shape_constant(graph, list(range(len(sizes))))])]


@rule("dynamic_update_slice")
def _dynamic_update_slice(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """The update written over the operand from the clamped start indices, as a ScatterND of every element."""
    dtype = _dtype(equation)
    operand, update, *indices = inputs
    sizes = equation.in_avals[1].shape
    if not sizes:
        return [update]
    if 0 in sizes:
        return [operand]
    starts = _clamped_starts(graph, equation, indices, sizes, 2)
    grid = np.stack(np.meshgrid(*[np.arange(size) for size in sizes], indexing="ij"), axis=-1).astype(np.int64)
    positions = graph.op("Add", [graph.constant(grid, np.int64), starts])
    return [graph.move("ScatterND", [operand, update], dtype,
                       build=lambda moved: [moved[0], positions, moved[1]])]


@rule("gather")
def _gather(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """XLA's gather, as one GatherND of every element of the result.

    Each element's position in the operand is the sum of three parts: the start indices of its slice (the last
    dimension of `indices`, placed on the operand dimensions of `start_index_map` and clamped into
    [0, dimension - slice size], as XLA clamps them so that the slice fits), its offset within the slice (along the
    result's `offset_dims`), and, on the operand's batching dimensions, its index along the matching dimension of
    `indices`. FILL_OR_DROP is lowered as JAX lowers it (`_gather_fill`): a clamped gather, masked with the fill value.
    """
    import jax  # noqa: PLC0415  (jax is imported once jaxodide is installed)

    params = equation.params
    dtype = _dtype(equation)
    if params["mode"] == jax.lax.GatherScatterMode.FILL_OR_DROP:
        return decomposition(_jax_internals.get("gather_fill"), graph, equation, inputs,
                             dimension_numbers=params["dimension_numbers"], slice_sizes=params["slice_sizes"],
                             unique_indices=params["unique_indices"],
                             indices_are_sorted=params["indices_are_sorted"], fill_value=params["fill_value"],
                             output_shape=equation.out_avals[0].shape, out_sharding=None)
    numbers = params["dimension_numbers"]
    operand, indices = inputs
    operand_shape, slice_sizes = tuple(equation.in_avals[0].shape), tuple(params["slice_sizes"])
    index_aval = equation.in_avals[1]
    batch_shape = tuple(index_aval.shape[:-1])
    out_shape = tuple(equation.out_avals[0].shape)
    rank = len(operand_shape)
    if 0 in out_shape:
        return [graph.move("Expand", [graph.constant(0, dtype)], dtype, [shape_constant(graph, out_shape)],
                           data_last=False)]
    if rank == 0:  # every slice is the scalar itself
        return [graph.move("Expand", [operand], dtype, [shape_constant(graph, out_shape)], data_last=False)]

    # The start indices, in int64: uint64 ones above int64's range are first clamped in their own dtype.
    start_map = list(numbers.start_index_map)
    highest = [operand_shape[dimension] - slice_sizes[dimension] for dimension in start_map]
    index_dtype = np.dtype(index_aval.dtype)
    starts = indices
    if index_dtype == np.uint64 and start_map:
        starts = graph.compute("Min", [starts, graph.constant(highest, np.uint64)], index_dtype)
    starts = graph.cast(starts, index_dtype, np.dtype(np.int64))
    # Each start on its operand dimension: a product with a 0/1 matrix, from the last axis of `indices` to the operand.
    positions: str | None = None
    if start_map:
        starts = graph.op("Min", [graph.op("Max", [starts, graph.constant(0, np.int64)]),
                                  shape_constant(graph, highest)])
        placement = np.zeros((len(start_map), rank), np.int64)
        placement[np.arange(len(start_map)), start_map] = 1
        positions = graph.op("MatMul", [starts, graph.constant(placement, np.int64)])
    # On the batching dimensions, the index along the matching dimension of `indices`.
    batching = np.zeros((*batch_shape, rank), np.int64)
    for operand_dimension, index_dimension in zip(numbers.operand_batching_dims,
                                                  numbers.start_indices_batching_dims, strict=True):
        placed = [1] * len(batch_shape)
        placed[index_dimension] = batch_shape[index_dimension]
        batching[..., operand_dimension] = np.arange(batch_shape[index_dimension]).reshape(placed)
    if numbers.operand_batching_dims:
        batching_name = graph.constant(batching, np.int64)
        positions = batching_name if positions is None else graph.op("Add", [positions, batching_name])
    # The result's dimensions: those of the batch (in the order of `indices`) and the offset dimensions.
    offset_dims = list(numbers.offset_dims)
    batch_in_out = [dimension for dimension in range(len(out_shape)) if dimension not in offset_dims]
    position_shape = [1] * len(out_shape)
    for dimension, size in zip(batch_in_out, batch_shape, strict=True):
        position_shape[dimension] = size
    offset_shape = [out_shape[dimension] if dimension in offset_dims else 1 for dimension in range(len(out_shape))]
    offsets = np.zeros((*offset_shape, rank), np.int64)
    sliced = [dimension for dimension in range(rank)
              if dimension not in numbers.collapsed_slice_dims and dimension not in numbers.operand_batching_dims]
    for out_dimension, operand_dimension in zip(offset_dims, sliced, strict=True):
        placed = [1] * len(out_shape)
        placed[out_dimension] = slice_sizes[operand_dimension]
        offsets[..., operand_dimension] = np.arange(slice_sizes[operand_dimension]).reshape(placed)
    full = graph.constant(offsets, np.int64)
    if positions is not None:
        full = graph.op("Add", [reshape(graph, positions, [*position_shape, rank]), full])
    if tuple(offset_shape) != out_shape:  # no start indices nor batching dimensions: the same slice for each
        full = graph.op("Expand", [full, shape_constant(graph, [*out_shape, rank])])
    return [graph.move("GatherND", [operand], dtype, [full], data_last=False)]


def _scatter(reduction: str | None) -> Rule:
    """XLA's scatter (`reduction` None: replace; "add": scatter-add), as one ScatterND into the flattened operand.

    Each update window starts at the start indices of its batch (the last dimension of `indices`, on the operand
    dimensions of `scatter_dims_to_operand_dims`); each element of a window gets its linear position in the operand,
    the sum of the window's start, its offset within the window (along `update_window_dims`) and, on the operand's
    batching dimensions, its index along the matching dimension of `indices`. CLIP clamps the start indices into
    [0, dimension - window size], as JAX does (`_clamp_scatter_indices`); otherwise XLA's CPU backend skips a whole
    window that does not fit, for PROMISE_IN_BOUNDS as for FILL_OR_DROP, so such windows are sent to one more element
    after the operand, which is then removed. The updates are applied batch by batch, as XLA's CPU backend applies
    them, so that with repeated indices the last one wins (replace) and sums are taken in XLA's order (add).
    """

    def lower(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        import jax  # noqa: PLC0415  (jax is imported once jaxodide is installed)

        params = equation.params
        if params.get("update_jaxpr") is not None and reduction is None:
            raise LoweringError("jaxodide cannot lower scatter with an update function (lax.scatter_apply) yet")
        dtype = _dtype(equation)
        numbers = params["dimension_numbers"]
        operand, indices, updates = inputs
        operand_shape = tuple(equation.in_avals[0].shape)
        index_aval = equation.in_avals[1]
        update_shape = tuple(equation.in_avals[2].shape)
        size = int(np.prod(operand_shape, dtype=np.int64))
        if size == 0 or 0 in update_shape:
            return [operand]
        rank = len(operand_shape)
        strides = [int(np.prod(operand_shape[dimension + 1:], dtype=np.int64)) for dimension in range(rank)]
        window_dims = list(numbers.update_window_dims)
        windowed = [dimension for dimension in range(rank) if dimension not in numbers.inserted_window_dims
                    and dimension not in numbers.operand_batching_dims]
        window_sizes = [1] * rank
        for operand_dimension, update_dimension in zip(windowed, window_dims, strict=True):
            window_sizes[operand_dimension] = update_shape[update_dimension]
        scatter_dims = [dimension for dimension in range(len(update_shape)) if dimension not in window_dims]
        batch_shape = tuple(index_aval.shape[:-1])
        window_shape = [update_shape[dimension] for dimension in window_dims]
        # The updates batch by batch: their batch dimensions (those of `indices`), then the window's.
        order = scatter_dims + window_dims
        if order != sorted(order):
            updates = graph.op("Transpose", [updates], {"perm": order})

        # The linear position of each window's start, with the shape of the batch and a last dimension of 1.
        start_map = list(numbers.scatter_dims_to_operand_dims)
        clip = params["mode"] == jax.lax.GatherScatterMode.CLIP
        position: str | None = None
        fits: str | None = None
        if start_map:
            highest = [operand_shape[dimension] - window_sizes[dimension] for dimension in start_map]
            index_dtype = np.dtype(index_aval.dtype)
            starts = indices
            if clip and index_dtype == np.uint64:  # those above int64's range, in their own dtype first
                starts = graph.compute("Min", [starts, graph.constant(highest, np.uint64)], index_dtype)
            # uint64 indices above int64's range become negative, and so do not fit either.
            starts = graph.cast(starts, index_dtype, np.dtype(np.int64))
            highest_name = shape_constant(graph, highest)
            if clip:
                starts = graph.op("Min", [graph.op("Max", [starts, graph.constant(0, np.int64)]), highest_name])
            else:
                inside = graph.op("And", [graph.op("GreaterOrEqual", [starts, graph.constant(0, np.int64)]),
                                          graph.op("LessOrEqual", [starts, highest_name])])
                fits = graph.op("ReduceMin", [inside, shape_constant(graph, [-1])], {"keepdims": 1})
            start_strides = np.array([strides[dimension] for dimension in start_map], np.int64).reshape(-1, 1)
            position = graph.op("MatMul", [starts, graph.constant(start_strides, np.int64)])
        if numbers.operand_batching_dims:
            batching = np.zeros((*batch_shape, 1), np.int64)
            for operand_dimension, index_dimension in zip(numbers.operand_batching_dims,
                                                          numbers.scatter_indices_batching_dims, strict=True):
                placed = [1] * (len(batch_shape) + 1)
                placed[index_dimension] = batch_shape[index_dimension]
                along = np.arange(batch_shape[index_dimension]).reshape(placed)
                batching = batching + along * strides[operand_dimension]
            batching_name = graph.constant(batching, np.int64)
            position = batching_name if position is None else graph.op("Add", [position, batching_name])
        # Plus each element's offset within its window.
        offsets = np.zeros((*[1] * len(batch_shape), *window_shape, 1), np.int64)
        for index, operand_dimension in enumerate(windowed):
            placed = [1] * offsets.ndim
            placed[len(batch_shape) + index] = window_shape[index]
            offsets = offsets + np.arange(window_shape[index]).reshape(placed) * strides[operand_dimension]
        linear = graph.constant(offsets, np.int64)
        widened = [*batch_shape, *[1] * len(window_shape), 1]
        if position is not None:
            linear = graph.op("Add", [reshape(graph, position, widened), linear])
        full_shape = [*batch_shape, *window_shape, 1]
        if position is None and batch_shape:
            linear = graph.op("Expand", [linear, shape_constant(graph, full_shape)])
        flat = reshape(graph, operand, [size])
        if fits is not None:
            linear = graph.op("Where", [reshape(graph, fits, widened), linear, graph.constant(size, np.int64)])
            flat = graph.op("Concat", [flat, graph.constant(np.zeros(1, dtype), dtype)], {"axis": 0})

        if reduction is None:
            result = graph.move("ScatterND", [flat, updates], dtype, build=lambda moved: [moved[0], linear, moved[1]])
        else:
            compute_dtype = kernel_dtype(f"ScatterND {reduction}", dtype)
            result = graph.cast(graph.op("ScatterND", [graph.cast(flat, dtype, compute_dtype), linear,
                                                       graph.cast(updates, dtype, compute_dtype)],
                                         {"reduction": reduction}), compute_dtype, dtype)
        if fits is not None:
            result = _slice(graph, result, [0], [size])
        return [reshape(graph, result, operand_shape)]

    return lower


RULES["scatter"] = _scatter(None)
RULES["scatter-add"] = _scatter("add")


# ---------------------------------------------------------------- contractions


# The dtype dot_general accumulates in, where it is not the result's own: float32 for the 16-bit floats, as XLA's CPU
# backend computes them; for small integers and bool, integers whose wrapping products give the same bits once cast
# back (bool: a sum that is not 0 is true).
_DOT_DTYPES = {np.dtype(narrow): np.dtype(wide) for narrow, wide in (
    ("float16", "float32"), (ml_dtypes.bfloat16, "float32"), ("int8", "int32"), ("int16", "int32"),
    ("uint8", "uint32"), ("uint16", "uint32"), ("bool", "int32"))}


@rule("dot_general")
def _dot_general(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """Each operand transposed to (batch, free, contracting) and (batch, contracting, free), reshaped to three
    dimensions for MatMul, and the product reshaped to XLA's order: batch, then lhs free, then rhs free dimensions."""
    (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = equation.params["dimension_numbers"]
    lhs_aval, rhs_aval = equation.in_avals
    out_dtype = np.dtype(equation.out_avals[0].dtype)
    compute_dtype = _DOT_DTYPES.get(out_dtype, out_dtype)
    if compute_dtype not in KERNELS["MatMul"]:
        raise LoweringError(f"onnxruntime has no MatMul for {out_dtype}")
    lhs_shape, rhs_shape = lhs_aval.shape, rhs_aval.shape
    lhs_free = [axis for axis in range(len(lhs_shape)) if axis not in (*lhs_contracting, *lhs_batch)]
    rhs_free = [axis for axis in range(len(rhs_shape)) if axis not in (*rhs_contracting, *rhs_batch)]

    def size(shape: Sequence[int], axes: Sequence[int]) -> int:
        return int(np.prod([shape[axis] for axis in axes], dtype=np.int64))

    def arranged(value: str, aval: Any, order: list[int], three: list[int]) -> str:
        value = graph.cast(value, np.dtype(aval.dtype), compute_dtype)
        if order != sorted(order):
            value = graph.op("Transpose", [value], {"perm": order})
        return reshape(graph, value, three)

    if size(lhs_shape, lhs_contracting) == 0:  # a sum of nothing; onnxruntime's MatMul fails on it for uint32
        shape = equation.out_avals[0].shape
        return [graph.move("Expand", [graph.constant(0, out_dtype)], out_dtype, [shape_constant(graph, shape)],
                           data_last=False)]
    batch = size(lhs_shape, lhs_batch)
    lhs = arranged(inputs[0], lhs_aval, [*lhs_batch, *lhs_free, *lhs_contracting],
                   [batch, size(lhs_shape, lhs_free), size(lhs_shape, lhs_contracting)])
    rhs = arranged(inputs[1], rhs_aval, [*rhs_batch, *rhs_contracting, *rhs_free],
                   [batch, size(rhs_shape, rhs_contracting), size(rhs_shape, rhs_free)])
    product = reshape(graph, graph.op("MatMul", [lhs, rhs]), equation.out_avals[0].shape)
    if out_dtype == np.bool_:
        return [graph.op("Not", [graph.op("Equal", [product, graph.constant(0, compute_dtype)])])]
    return [graph.cast(product, compute_dtype, out_dtype)]


# ---------------------------------------------------------------- reductions


def _fold(graph: Graph, operand: str, shape: Sequence[int], axes: Sequence[int],
          combine: Callable[[str, str], str], identity: Any, dtype: np.dtype) -> str:
    """A reduction over `axes` with an elementwise operator, for those onnxruntime has no reduction of (or none that
    is right): the reduced elements as the last axis, which `combine` halves until one element is left, an
    `identity` appended where the count is odd."""
    kept = [axis for axis in range(len(shape)) if axis not in axes]
    kept_size = int(np.prod([shape[axis] for axis in kept], dtype=np.int64))
    count = int(np.prod([shape[axis] for axis in axes], dtype=np.int64))
    order = [*kept, *axes]
    value = operand if order == sorted(order) else graph.op("Transpose", [operand], {"perm": order})
    value = reshape(graph, value, [kept_size, count])
    while count > 1:
        if count % 2:
            padding = _filled(graph, identity, dtype, [kept_size, 1])
            value = graph.op("Concat", [value, padding], {"axis": 1})
            count += 1
        half = count // 2
        value = combine(_slice(graph, value, [0, 0], [kept_size, half]),
                        _slice(graph, value, [0, half], [kept_size, count]))
        count = half
    return reshape(graph, value, [shape[axis] for axis in kept])


def _reduce(graph: Graph, op_type: str, elementwise: str, operand: str, dtype: np.dtype, shape: Sequence[int],
            axes: Sequence[int], identity: Any) -> str:
    """`op_type` (ReduceSum, ReduceMax ...) over `axes`, in a wider dtype where onnxruntime has no kernel for `dtype`
    (sums and products wrap the same way, maxima and minima are the same values), or else as a fold with the
    `elementwise` operator."""
    try:
        compute_dtype = kernel_dtype(op_type, dtype)
    except LoweringError:
        return _fold(graph, operand, shape, axes,
                     lambda left, right: graph.compute(elementwise, [left, right], dtype), identity, dtype)
    result = graph.op(op_type, [graph.cast(operand, dtype, compute_dtype), shape_constant(graph, axes)],
                      {"keepdims": 0})
    return graph.cast(result, compute_dtype, dtype)


def _filled(graph: Graph, value: Any, dtype: np.dtype, shape: Sequence[int]) -> str:
    return graph.move("Expand", [graph.constant(value, dtype)], dtype, [shape_constant(graph, shape)],
                      data_last=False)


def _all_bits(dtype: np.dtype) -> Any:
    """The value with every bit set: True, or -1 and the largest unsigned integer."""
    return True if dtype == np.bool_ else np.array(-1).astype(dtype)


def _lowest(dtype: np.dtype) -> Any:
    if dtype == np.bool_:
        return False
    return -np.inf if _is_float(dtype) else np.iinfo(dtype.name).min


def _highest(dtype: np.dtype) -> Any:
    if dtype == np.bool_:
        return True
    return np.inf if _is_float(dtype) else np.iinfo(dtype.name).max


type Lower = Callable[[Graph, str, np.dtype, Sequence[int], Sequence[int]], str]


def _reduction(identity: Callable[[np.dtype], Any], lower: Lower) -> Rule:
    """A reduction rule from `lower(graph, operand, dtype, shape, axes)`. A reduction over no axes is the operand
    itself, and one over no elements gives `identity(dtype)` everywhere, XLA's init value."""
    def rule_function(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        dtype = _dtype(equation)
        shape = equation.in_avals[0].shape
        axes = equation.params["axes"]
        if not axes:
            return [inputs[0]]
        if any(shape[axis] == 0 for axis in axes):
            return [_filled(graph, identity(dtype), dtype, equation.out_avals[0].shape)]
        return [lower(graph, inputs[0], dtype, shape, axes)]
    return rule_function


# The dtype float sums and products are computed in, where it is not their own: float32 for the 16-bit floats.
# XLA's CPU backend adds those in their own precision; float32 is more precise (tests/test_compute.py measures it).
_ACCUMULATED = {np.dtype("float16"): np.dtype("float32"), np.dtype(ml_dtypes.bfloat16): np.dtype("float32")}


def _sum_or_product(op_type: str, elementwise: str, identity: int) -> Lower:
    def lower(graph: Graph, operand: str, dtype: np.dtype, shape: Sequence[int], axes: Sequence[int]) -> str:
        compute_dtype = _ACCUMULATED.get(dtype, dtype)
        result = _reduce(graph, op_type, elementwise, graph.cast(operand, dtype, compute_dtype), compute_dtype,
                         shape, axes, identity)
        return graph.cast(result, compute_dtype, dtype)
    return lower


RULES["reduce_sum"] = _reduction(lambda dtype: 0, _sum_or_product("ReduceSum", "Add", 0))
RULES["reduce_prod"] = _reduction(lambda dtype: 1, _sum_or_product("ReduceProd", "Mul", 1))


# The signed integers float bits are ordered as: the 16-bit floats' in int32, for which ReduceMax has a kernel.
_KEY_DTYPES = {2: np.dtype("int32"), 4: np.dtype("int32"), 8: np.dtype("int64")}


def _float_keys(graph: Graph, operand: str, dtype: np.dtype, maximum: bool) -> str:
    """Integers in the order of IEEE 754's totalOrder, -0.0 just below +0.0, with every NaN the largest key (for a
    maximum) or the smallest (for a minimum) of the float's width, which is a NaN's, so that NaN propagates."""
    bits = np.dtype(f"int{8 * dtype.itemsize}")
    info = np.iinfo(bits.name)
    key_dtype = _KEY_DTYPES[dtype.itemsize]
    signed = graph.cast(graph.op("BitCast", [operand], {"to": onnx_type(bits)}), bits, key_dtype)
    nan = graph.compute("IsNaN", [operand], dtype, gives_bool=True)
    keys = _flip_negative(graph, signed, key_dtype, info.max)
    return graph.op("Where", [nan, graph.constant(info.max if maximum else info.min, key_dtype), keys])


def _flip_negative(graph: Graph, signed: str, key_dtype: np.dtype, mask: int) -> str:
    """Negative floats order the other way as integers: flipping every bit but the sign reverses them (-0.0 becomes
    -1), and flipping them again gives the bits back."""
    negative = graph.op("Less", [signed, graph.constant(0, key_dtype)])
    return graph.op("Where", [negative, graph.op("BitwiseXor", [signed, graph.constant(mask, key_dtype)]), signed])


def _max_or_min(op_type: str, elementwise: str) -> Lower:
    """XLA's maximum and minimum: NaN propagates and -0.0 is below +0.0, so floats are compared as integer keys."""
    maximum = op_type == "ReduceMax"

    def lower(graph: Graph, operand: str, dtype: np.dtype, shape: Sequence[int], axes: Sequence[int]) -> str:
        if not _is_float(dtype):
            return _reduce(graph, op_type, elementwise, operand, dtype, shape, axes,
                           _lowest(dtype) if maximum else _highest(dtype))
        bits = np.dtype(f"int{8 * dtype.itemsize}")
        key_dtype = _KEY_DTYPES[dtype.itemsize]
        keys = _float_keys(graph, operand, dtype, maximum)
        info = np.iinfo(key_dtype.name)
        reduced = _reduce(graph, op_type, elementwise, keys, key_dtype, shape, axes, info.min if maximum else info.max)
        signed = _flip_negative(graph, reduced, key_dtype, int(np.iinfo(bits.name).max))
        return graph.op("BitCast", [graph.cast(signed, key_dtype, bits)], {"to": onnx_type(dtype)})
    return lower


RULES["reduce_max"] = _reduction(_lowest, _max_or_min("ReduceMax", "Max"))
RULES["reduce_min"] = _reduction(_highest, _max_or_min("ReduceMin", "Min"))


def _bitwise_reduction(boolean: str, bitwise: str, identity: Callable[[np.dtype], Any]) -> Rule:
    """And, or and xor over the axes. bool's and and or are its minimum and maximum."""
    def lower(graph: Graph, operand: str, dtype: np.dtype, shape: Sequence[int], axes: Sequence[int]) -> str:
        if dtype == np.bool_ and boolean in ("And", "Or"):
            return _reduce(graph, "ReduceMin" if boolean == "And" else "ReduceMax", boolean, operand, dtype, shape,
                           axes, identity(dtype))
        elementwise = boolean if dtype == np.bool_ else bitwise
        return _fold(graph, operand, shape, axes,
                     lambda left, right: graph.compute(elementwise, [left, right], dtype), identity(dtype), dtype)
    return _reduction(identity, lower)


RULES["reduce_and"] = _bitwise_reduction("And", "BitwiseAnd", _all_bits)
RULES["reduce_or"] = _bitwise_reduction("Or", "BitwiseOr", lambda dtype: np.zeros((), dtype))
RULES["reduce_xor"] = _bitwise_reduction("Xor", "BitwiseXor", lambda dtype: np.zeros((), dtype))


def _arg_max_or_min(op_type: str) -> Rule:
    """The index of the first maximum (minimum) along the axis, as JAX's comparator gives it: the first NaN, if there
    is one; -0.0 and +0.0 are equal."""
    def lower(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        dtype = _dtype(equation)
        operand = inputs[0]
        (axis,) = equation.params["axes"]
        attributes = {"axis": axis, "keepdims": 0}
        if dtype == np.uint64:  # with its top bit flipped, it orders as int64
            int64 = np.dtype(np.int64)
            operand = graph.op("BitwiseXor", [graph.op("BitCast", [operand], {"to": onnx_type(int64)}),
                                              graph.constant(np.iinfo(np.int64).min, int64)])
            dtype = int64
        compute_dtype = kernel_dtype(op_type, dtype)
        index = graph.op(op_type, [graph.cast(operand, dtype, compute_dtype)], attributes)  # int64
        if _is_float(dtype):
            nan = graph.compute("IsNaN", [operand], dtype, gives_bool=True)
            first_nan = graph.op("ArgMax", [graph.op("Cast", [nan], {"to": onnx_type(np.dtype(np.uint8))})],
                                 attributes)
            any_nan = graph.op("ReduceMax", [nan, shape_constant(graph, [axis])], {"keepdims": 0})
            index = graph.op("Where", [any_nan, first_nan, index])
        return [graph.cast(index, np.dtype(np.int64), np.dtype(equation.params["index_dtype"]))]
    return lower


RULES["argmax"] = _arg_max_or_min("ArgMax")
RULES["argmin"] = _arg_max_or_min("ArgMin")


def _sort_keys(graph: Graph, operand: str, dtype: np.dtype, total_order: bool = False) -> str:
    """Integers in the order of JAX's sort comparator, in a dtype TopK has a kernel for: floats in IEEE 754's
    totalOrder, but with -0.0 equal to +0.0 and every NaN equal and above +inf (JAX's `_canonicalize_float_for_sort`),
    uint64 with its top bit flipped (it orders as int64), other integers and bool as their values.

    With `total_order`, floats are in totalOrder itself, as XLA's top_k orders them: -NaN < -inf < ... < -0.0 < +0.0
    < ... < +inf < +NaN, NaNs by their payloads."""
    if _is_float(dtype) and total_order:
        bits = np.dtype(f"int{8 * dtype.itemsize}")
        key_dtype = _KEY_DTYPES[dtype.itemsize]
        signed = graph.cast(graph.op("BitCast", [operand], {"to": onnx_type(bits)}), bits, key_dtype)
        return _flip_negative(graph, signed, key_dtype, int(np.iinfo(bits.name).max))
    if _is_float(dtype):
        keys = _float_keys(graph, operand, dtype, maximum=True)
        key_dtype = _KEY_DTYPES[dtype.itemsize]
        negative_zero = graph.op("Equal", [keys, graph.constant(-1, key_dtype)])
        return graph.op("Where", [negative_zero, graph.constant(0, key_dtype), keys])
    if dtype == np.uint64:
        int64 = np.dtype(np.int64)
        return graph.op("BitwiseXor", [graph.op("BitCast", [operand], {"to": onnx_type(int64)}),
                                       graph.constant(np.iinfo(np.int64).min, int64)])
    return graph.cast(operand, dtype, kernel_dtype("TopK", dtype))


@rule("sort")
def _sort(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """XLA's sort with JAX's comparator: every operand in the order of the first `num_keys`, compared
    lexicographically (`_sort_keys`), along `dimension`.

    TopK of every element, smallest first, keeps equal keys in their order; sorting by one key at a time, from the
    last key to the first, gives the lexicographic order, and GatherElements the operands in it. The sort is stable
    when `is_stable` is false too, which is one of the orders XLA allows; XLA's CPU backend then orders equal keys
    differently in longer arrays.
    """
    dimension, num_keys = equation.params["dimension"], equation.params["num_keys"]
    shape = equation.in_avals[0].shape
    if 0 in shape or shape[dimension] == 1:
        return list(inputs)
    count = graph.constant([shape[dimension]], np.int64)
    attributes = {"axis": dimension}
    order: str | None = None
    for operand, aval in reversed(list(zip(inputs[:num_keys], equation.in_avals[:num_keys], strict=True))):
        keys = _sort_keys(graph, operand, np.dtype(aval.dtype))
        if order is not None:
            keys = graph.op("GatherElements", [keys, order], attributes)
        indices = graph.name()
        graph.nodes.append(("TopK", [keys, count], [graph.name(), indices],
                            {"axis": dimension, "largest": 0, "sorted": 1}))
        order = indices if order is None else graph.op("GatherElements", [order, indices], attributes)
    assert order is not None
    return [graph.move("GatherElements", [operand], np.dtype(aval.dtype), [order], attributes, data_last=False)
            for operand, aval in zip(inputs, equation.in_avals, strict=True)]


@rule("top_k")
def _top_k(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """The `k` largest values along `axis`, largest first, and their indices (int32), as XLA's CPU backend gives them:
    floats in IEEE 754's totalOrder (`_sort_keys`), equal values by their index. TopK keeps equal keys in their
    order, which is the stable order; it is also given when `is_stable` is false, where XLA's CPU backend orders
    equal values differently in longer arrays."""
    dtype = _dtype(equation)
    values_aval, indices_aval = equation.out_avals
    if 0 in values_aval.shape:
        return [_filled(graph, np.zeros((), dtype), dtype, values_aval.shape),
                _filled(graph, 0, np.dtype(np.int32), indices_aval.shape)]
    axis = equation.params["axis"]
    keys = _sort_keys(graph, inputs[0], dtype, total_order=True)
    indices = graph.name()
    graph.nodes.append(("TopK", [keys, graph.constant([equation.params["k"]], np.int64)], [graph.name(), indices],
                        {"axis": axis, "largest": 1, "sorted": 1}))
    values = graph.move("GatherElements", [inputs[0]], dtype, [indices], {"axis": axis}, data_last=False)
    return [values, graph.cast(indices, np.dtype(np.int64), np.dtype(np.int32))]


# XLA's CPU compiler rewrites a cumulative sum longer than this into blocks of this length (ReduceWindowRewriter).
_SCAN_BLOCK = 16


def _moved_along(graph: Graph, operand: str, dtype: np.dtype, shape: Sequence[int], axis: int, amount: int) -> str:
    """`operand` moved `amount` places along `axis` (to later places if positive), with zeros in the gap."""
    starts, limits = [0] * len(shape), list(shape)
    pads = [0] * (2 * len(shape))
    if amount > 0:
        limits[axis] -= amount
        pads[axis] = amount
    else:
        starts[axis] = -amount
        pads[len(shape) + axis] = -amount
    return _pad_node(graph, _slice(graph, operand, starts, limits), graph.constant(0, dtype), pads, dtype)


def _window_sums(graph: Graph, operand: str, dtype: np.dtype, shape: Sequence[int], axis: int,
                 reverse: bool) -> str:
    """XLA's reduce-window for a cumulative sum: each output adds its window in ascending order, from 0, so that
    x_0 ... x_(n-1) give ((0 + x_0) + x_1) + ... + x_j at j, or with `reverse` ((0 + x_j) + x_(j+1)) + ... + x_(n-1)
    (not a running sum from the end). All windows at once: step s adds the operand shifted to line up each window's
    s-th element, and 0 where a window is shorter, which changes no sum that started from +0."""
    size = shape[axis]
    total = ""
    for step in range(size):
        amount = -step if reverse else size - 1 - step
        shifted = operand if amount == 0 else _moved_along(graph, operand, dtype, shape, axis, amount)
        total = _plus_zero(graph, shifted, dtype) if step == 0 else graph.compute("Add", [total, shifted], dtype)
    return total


def _plus_zero(graph: Graph, value: str, dtype: np.dtype) -> str:
    """0 + value: -0.0 becomes +0.0. Not as an Add, which onnxruntime's optimizer leaves out when the 0 is a
    constant."""
    if not _is_float(dtype):
        return value
    zero = graph.constant(0, dtype)
    is_zero = graph.compute("Equal", [value, zero], dtype, gives_bool=True)
    return graph.move("Where", [zero, value], dtype, [is_zero])


def _cumulative_sum(graph: Graph, operand: str, dtype: np.dtype, shape: Sequence[int], axis: int,
                    reverse: bool) -> str:
    """As XLA's CPU backend sums: up to `_SCAN_BLOCK` elements in one window each; longer axes padded with zeros to
    whole blocks, summed in windows within each block, and each block's sum added to the (recursive) cumulative sum
    of the blocks before it (after it, with `reverse`)."""
    size = shape[axis]
    if size <= _SCAN_BLOCK:
        return _window_sums(graph, operand, dtype, shape, axis, reverse)
    blocks = -(-size // _SCAN_BLOCK)
    if blocks * _SCAN_BLOCK > size:
        pads = [0] * (2 * len(shape))
        pads[len(shape) + axis] = blocks * _SCAN_BLOCK - size
        operand = _pad_node(graph, operand, graph.constant(0, dtype), pads, dtype)
    block_shape = [*shape[:axis], blocks, _SCAN_BLOCK, *shape[axis + 1:]]
    within = _window_sums(graph, reshape(graph, operand, block_shape), dtype, block_shape, axis + 1, reverse)
    starts = [0] * len(block_shape)
    starts[axis + 1] = 0 if reverse else _SCAN_BLOCK - 1
    limits = list(block_shape)
    limits[axis + 1] = starts[axis + 1] + 1
    totals_shape = [*shape[:axis], blocks, *shape[axis + 1:]]
    totals = reshape(graph, _slice(graph, within, starts, limits), totals_shape)
    scanned = _cumulative_sum(graph, totals, dtype, totals_shape, axis, reverse)
    before = _moved_along(graph, scanned, dtype, totals_shape, axis, -1 if reverse else 1)
    one_per_block = [*shape[:axis], blocks, 1, *shape[axis + 1:]]
    summed = graph.compute("Add", [within, reshape(graph, before, one_per_block)], dtype)
    flat_shape = [*shape[:axis], blocks * _SCAN_BLOCK, *shape[axis + 1:]]
    return _slice(graph, reshape(graph, summed, flat_shape), [0] * len(shape), list(shape))


@rule("cumsum")
def _cumsum(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """XLA's cumulative sum, in its order of additions (`_cumulative_sum`). Along an axis of length 1, XLA copies the
    operand, so that -0.0 stays -0.0, except in bfloat16, which it sums in float32 and so gives 0 + x."""
    dtype = _dtype(equation)
    shape = tuple(equation.in_avals[0].shape)
    axis = equation.params["axis"]
    if 0 in shape or (shape[axis] == 1 and dtype != np.dtype(ml_dtypes.bfloat16)):
        return list(inputs)
    return [_cumulative_sum(graph, inputs[0], dtype, shape, axis, equation.params["reverse"])]


@rule("copy", "copy_p")
def _copy(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    return list(inputs)


# ---------------------------------------------------------------- models


@dataclasses.dataclass(frozen=True)
class Lowered:
    """A jaxpr lowered to an ONNX model: its bytes' graph, the constants to pass first on every call, and the dtypes
    of its outputs (bfloat16 outputs come out as their bits)."""

    nodes: list[_onnx.Node]
    initializers: list[tuple[str, np.ndarray]]
    inputs: list[_onnx.ValueInfo]
    outputs: list[_onnx.ValueInfo]
    const_inputs: list[Any]
    out_dtypes: list[np.dtype]


def lower(jaxpr: Any) -> Lowered:
    """Lower a closed jaxpr to a model whose inputs are its consts (and those of the jaxprs inside it) followed by its
    inputs."""
    graph = Graph()
    for variable in jaxpr.invars:
        onnx_type(np.dtype(variable.aval.dtype))
    arguments = Graph()  # the inputs of the jaxpr come after every const, which lowering finds as it goes
    argument_names = [arguments.input(np.dtype(variable.aval.dtype), variable.aval.shape)
                      for variable in jaxpr.invars]
    graph._count = arguments._count
    results = lower_jaxpr(graph, jaxpr, argument_names)
    outputs = []
    out_dtypes = []
    for index, (variable, result) in enumerate(zip(jaxpr.outvars, results, strict=True)):
        dtype = np.dtype(variable.aval.dtype)
        out_dtypes.append(dtype)
        if dtype not in _runtime.FEED_DTYPES:
            dtype = _BITS[dtype.itemsize]
            result = graph.op("BitCast", [result], {"to": onnx_type(dtype)})
        name = f"output{index}"
        graph.nodes.append(("Identity", [result], [name], {}))
        outputs.append((name, onnx_type(dtype), list(variable.aval.shape)))
    return Lowered(arguments.nodes + graph.nodes, graph.initializers, graph.inputs + arguments.inputs, outputs,
                   graph.const_inputs, out_dtypes)
