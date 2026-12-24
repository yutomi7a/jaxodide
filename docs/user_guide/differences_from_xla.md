# Differences from XLA

jaxodide's results are compared value by value, by their bytes, with what real JAX computes with XLA's CPU backend.
Each primitive follows XLA's semantics, including the edge cases: integer division by zero, `INT_MIN / -1`,
conversions that saturate, NaN propagation, and the sign of -0.0. Where jaxodide still differs, the difference is
measured and listed here; the tests allow exactly these and no others.

## Subnormal numbers are kept

XLA's CPU backend flushes subnormal numbers (those below the smallest normal number, such as `1e-40` in float32) to
zero, as inputs and as results. onnxruntime and NumPy keep them, and so does jaxodide:

<!-- jaxodide only -->
```python
import jaxodide
jaxodide.install()
import jax
import numpy as np

print(jax.jit(lambda x: x * 3.0)(np.float32(1e-40)))
```

```
2.99998e-40
```

On JAX this prints `0.0`.

## Transcendental functions differ by a few ulp

onnxruntime and NumPy compute these functions with other implementations than XLA's. On the edge values of
jaxodide's tests (float16 to float64), the largest differences from XLA are:

| Function | ulp |
|---|---:|
| `exp`, `log`, `pow` | 1 |
| `sin`, `tanh` | 2 |
| `logistic` | 2 (3 on 900,000 random float32 and float64 values) |
| `log1p` | 3 (4 on 900,000 random float32 values) |
| `erf` | 3 (5 on 2 million random float32 values, none subnormal) |
| `cos` | 4 |
| `lgamma` | 0 (1 in float64) |

Every other elementwise primitive gives XLA's bits exactly, jitted and eager. Jitted results come from onnxruntime
and eager ones from NumPy, so for these functions eager and jitted results may also differ from each other by a few
ulp, as they may in JAX itself. Eager `erf`, `log1p` and `logistic` are computed with onnxruntime too.

Since XLA flushes subnormal inputs to zero too, `erf` of a subnormal can differ by more than a few ulp:
`lax.erf` of float32 `1e-38` is 0 on XLA and `1.128e-38`, a normal number, on jaxodide.

`lgamma` is JAX's own algorithm, which XLA's CPU backend runs as jaxlib's code with the same results; in float32,
float16 and bfloat16 it gives XLA's bits on the tests' values and on 700,000 random float32 values.

## XLA's jit fuses multiplies and adds

When XLA's CPU backend compiles a jitted function, it may compute a multiply followed by an add or a subtract as one
fused multiply-add, rounded once, although the jaxpr has a `mul` and an `add`, which eager JAX rounds each. jaxodide
rounds each, jitted too:

<!-- jaxodide only -->
```python
import jaxodide
jaxodide.install()
import jax
import numpy as np

x = np.float32(1 + 2**-12)
print(jax.jit(lambda x: x * x - 1)(x))
```

```
0.00048828125
```

On JAX this prints `0.00048834085`, `x * x - 1` rounded once; eager, `jax.numpy.multiply(x, x) - 1` is
`0.00048828125` on both. On 100,000 random float32 and float64 triples, XLA's jitted `x * y + z` equals
`lax.fma(x, y, z)` for all of them, and differs from the multiply and add rounded each for about 23%. Which
operations XLA fuses depends on how it groups them when it compiles, and jaxodide does not try to follow it; the tests
compare jitted chains of operations without a multiply followed by an add.

## float64 multiply-add is not fused

`lax.fmuladd` computes `a * b + c` either rounded once (a fused multiply-add) or as a multiply and an add, each
rounded: JAX leaves the choice to the backend. XLA's CPU backend fuses them; jaxodide fuses them in float32, float16
and bfloat16, giving XLA's bits, but not in float64, where `fmuladd` (and so `lax.polynomial` and float64 `lgamma`)
can differ in the last bits, or more where the add cancels the product: `lax.fmuladd(0.1, 10.0, -1.0)` in float64
is `5.551115123125783e-17` on XLA and `0.0` on jaxodide. `lax.fma`, which must round once, raises
`NotImplementedError` in float64.

## Sums depend on the order of addition

XLA and onnxruntime add the terms of a sum in different orders, so float results of `dot_general` (`jnp.dot`,
`matmul`, `einsum`) and of `reduce_sum` and `reduce_prod` (`jnp.sum`, `mean`, `prod`) differ in their last bits. The
tests bound the difference by the standard error bound of a sum: 2 times the dtype's epsilon times the sum of the
terms' magnitudes. The largest differences measured are 1.47 (`dot_general`, float32, 300 terms) and 0.92 (sums,
float32) times epsilon times that sum. Integer results are exact and wrap around as XLA's do.

**float16 and bfloat16 sums are computed in float32.** XLA's CPU backend adds them in their own precision, which
loses more: 4096 times float16 `0.1` is 408.2 on XLA and 409.5 on jaxodide (409.6 exactly). `jnp.sum` and
`jnp.mean` convert 16-bit floats to float32 themselves, so this shows only in `lax.reduce_sum` and in sums JAX's
transformations make, such as the gradients of 16-bit computations. The same holds for `x.at[...].add()` (scatter-add)
where indices repeat: float16 `2048` plus `1` twice is 2048 on XLA and 2050 on jaxodide.

The order of addition also shows in long computations: after 100 steps of training, the loss of the network in
JAX's [pytrees tutorial](https://docs.jax.dev/en/latest/101/pytrees.html) is 0.40110114 on JAX and 0.4011011 on
jaxodide.

## Unstable sorts are stable

`lax.sort(..., is_stable=False)` (`jnp.sort` and `jnp.argsort` with `stable=False`) and
`lax.top_k(..., is_stable=False)` let equal keys come out in any order. jaxodide keeps them in their order, as a
stable sort does; XLA's CPU backend does too in short arrays but not in longer ones: `jnp.argsort` of 25 alternating
zeros and ones, with `stable=False`, starts `[0, 24, 4, 6, ...]` on XLA and `[0, 2, 4, 6, ...]` on jaxodide, and the
indices `lax.top_k` gives for 24 of them start `[23, 1, 21, ...]` on XLA and `[1, 3, 5, ...]` on jaxodide. The tests
compare unstable sorts of 12 elements only.

## NaN signs and payloads

StableHLO does not specify the sign or the payload of a NaN that an operation produces, and they may differ from
XLA's. The tests do not compare them.
