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
them to zero, and transcendental functions (exp, log, sin, tanh ...) may differ by a few ulp.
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
}

# Kernels that onnxruntime has but jaxodide does not use, because they give wrong results. Where's float kernels give
# +0.0 where they select -0.0, so floats are selected by their bits (tests/cases/kernel_cases.py checks that this is
# still so).
AVOIDED_KERNELS: dict[str, frozenset[np.dtype]] = {"Where": _names(_FLOAT)}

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

        The result is cast back to `dtype`, unless the operator gives bool (`gives_bool`, comparisons).
        """
        compute_dtype = dtype
        while compute_dtype not in KERNELS[op_type]:
            if compute_dtype not in _WIDER:
                raise LoweringError(f"onnxruntime has no {op_type} for {dtype}")
            compute_dtype = _WIDER[compute_dtype]
        widened = [self.cast(value, dtype, compute_dtype) for value in inputs]
        result = self.op(op_type, widened, attributes)
        return result if gives_bool else self.cast(result, compute_dtype, dtype)

    def move(self, op_type: str, data: Sequence[str], dtype: np.dtype, others: Sequence[str] = (),
             attributes: dict[str, Any] | None = None, *, data_last: bool = True) -> str:
        """`op_type`, which only moves the values of `data`, on their bits where it has no kernel for `dtype`.

        `others` are inputs that are not data (a condition, indices), placed before the data unless `data_last` is
        false.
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


for _primitive, _op_type in (("add", "Add"), ("sub", "Sub"), ("mul", "Mul")):
    RULES[_primitive] = _binary(_op_type)
for _primitive, _op_type in (("exp", "Exp"), ("log", "Log"), ("sin", "Sin"), ("cos", "Cos"), ("tanh", "Tanh"),
                             ("sqrt", "Sqrt"), ("floor", "Floor"), ("ceil", "Ceil"), ("abs", "Abs")):
    RULES[_primitive] = _unary(_op_type)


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


@rule("max", "min")
def _max_min(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    """XLA's max and min propagate NaN and order -0.0 below +0.0 (IEEE 754-2019's maximum and minimum)."""
    dtype = _dtype(equation)
    maximum = equation.primitive == "max"
    result = graph.compute("Max" if maximum else "Min", inputs, dtype)
    if not _is_float(dtype):
        return [result]
    # onnxruntime gives either zero for max(-0.0, 0.0) and min(-0.0, 0.0). Where the operands are equal, the AND of
    # their bits is the maximum (+0.0 unless both are -0.0), the OR the minimum; for other equal values both are x.
    bits = _BITS[dtype.itemsize]
    left, right = (graph.op("BitCast", [value], {"to": onnx_type(bits)}) for value in inputs)
    combined = graph.op("BitCast", [graph.op("BitwiseAnd" if maximum else "BitwiseOr", [left, right])],
                        {"to": onnx_type(dtype)})
    equal = graph.compute("Equal", inputs, dtype, gives_bool=True)
    return [graph.move("Where", [combined, result], dtype, [equal])]


@rule("pow")
def _pow(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
    base_dtype, exponent_dtype = _dtype(equation, 0), _dtype(equation, 1)
    base, exponent = inputs
    if exponent_dtype != base_dtype:  # an integer exponent of a float base
        exponent = graph.cast(exponent, exponent_dtype, base_dtype)
    return [graph.compute("Pow", [base, exponent], base_dtype)]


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


def _logical(boolean: str, bitwise: str) -> Rule:
    def lower(graph: Graph, equation: Equation, inputs: list[str]) -> list[str]:
        dtype = _dtype(equation)
        return [graph.compute(boolean if dtype == np.bool_ else bitwise, inputs, dtype)]
    return lower


RULES["and"] = _logical("And", "BitwiseAnd")
RULES["or"] = _logical("Or", "BitwiseOr")
RULES["xor"] = _logical("Xor", "BitwiseXor")
RULES["not"] = _logical("Not", "BitwiseNot")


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
        operand = graph.op("Reshape", [operand, shape_constant(graph, placed)])
    if tuple(placed) == shape:
        return [operand]
    return [graph.move("Expand", [operand], dtype, [shape_constant(graph, shape)], data_last=False)]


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
