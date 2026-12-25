# Status

jaxodide is work in progress. Everything JAX does in Python works as in JAX, since it is JAX's own code: tracing,
`jax.make_jaxpr`, `jit`, `grad`, `vmap`, pytrees, custom derivatives, configuration and error messages. What is
being built is the computing: each primitive of JAX's jaxprs needs a lowering to ONNX (for `jit`) and a NumPy rule
(for eager use).

## What computes

As of 2026-12-25:

- **Elementwise**: arithmetic (`add`, `sub`, `mul`, `div`, `rem`, `pow`, `integer_pow`, `max`, `min`, `clamp`, `neg`,
  `abs`, `sign`, `square`), `exp`, `log`, `log1p`, `logistic`, `sin`, `cos`, `tanh`, `erf` (not yet in float64),
  `lgamma`, `sqrt`, `floor`, `ceil`, `round`, comparisons (also in IEEE 754's totalOrder: `eq_to`, `le_to`, `lt_to`),
  logical and bitwise operations, shifts, `population_count`, `clz`, `select_n`, `convert_element_type` and
  `bitcast_convert_type`.
- **Multiply-add**: `fma` and `fmuladd`, rounded once as on XLA (float64 `fmuladd` as a multiply and an add, float64
  `fma` not yet), and `polynomial` (`lax.polynomial`) of up to 8 coefficients (JAX evaluates more with `scan`).
- **Data movement**: `broadcast_in_dim`, `reshape`, `squeeze`, `transpose`, `concatenate`, `slice`, `rev`, `split`,
  `unstack`, `pad`, `iota`, `dynamic_slice`, `dynamic_update_slice`, `gather` (`x[indices]`, `jnp.take`) and
  `scatter` (`x.at[...].set()`), in each of JAX's modes.
- **Sorting**: `sort` (`jnp.sort`, `argsort`, `lexsort`), stable, by any number of keys, and `top_k`.
- **Indexed sums**: `scatter-add` (`x.at[...].add()`).
- **Reductions**: sums, products, maxima and minima, `all`, `any`, `argmax` and `argmin`; cumulative sums (`cumsum`),
  added in XLA's order.
- **Contractions**: `dot_general` (`jnp.dot`, `matmul`, `einsum`).

[Primitives](../reference/primitives.md) lists every primitive of JAX and what jaxodide does with it.

In every dtype JAX has, except complex: float16, bfloat16, float32, float64, the signed and unsigned integers of 8 to
64 bits, and bool; with `jax_enable_x64` too.

The [target set](../reference/target.md) measures progress: of the docstring examples
of `jax.numpy`, `jax.lax`, `jax.random`, `jax.nn` and `jax.scipy` that pass on JAX, 302 of 480 pass on jaxodide; of
JAX's tutorial pages, 1 of 17 (`101/pytrees.md`).

## What does not compute yet

A primitive without a lowering raises `NotImplementedError` (jaxodide's `LoweringError`) when it is computed, and
says which primitive it is:

<!-- jaxodide only -->
```python
import jaxodide
jaxodide.install()
import jax.numpy as jnp

try:
    jnp.cumprod(jnp.array([3.0, 1.0, 2.0]))
except NotImplementedError as error:
    print(str(error).splitlines()[0])
```

```
jaxodide cannot lower the primitive cumprod to ONNX yet
```

The main gaps, roughly in the order they will be filled:

- **Random numbers**: `jax.random.key` and `PRNGKey` work; functions that take keys (`split`, `uniform`, `normal`
  ...) do not yet.
- **More elementwise functions**: float64 `erf` and `fma`, `erf_inv`, `atan2`, `expm1`, `tan`, the inverse
  trigonometric and hyperbolic functions, `digamma` and the like.
- **Cumulative reductions** other than sums: `cumprod`, `cummax`, `cummin`, `cumlogsumexp`.
- **More indexed updates**: `x.at[...].multiply()`, `.min()`, `.max()` and `lax.scatter_apply` (`scatter-mul`,
  `scatter-min`, `scatter-max`, and `scatter` with an update function).
- **Control flow**: `cond`, `while`, `scan`, and so `lax.fori_loop`.
- **Callbacks**: `jax.debug.print`, `jax.debug.callback`, `jax.pure_callback`, `io_callback`.
- **Linear algebra, FFT and convolutions**.

Not planned, or not possible on onnxruntime:

- **Complex numbers**: neither onnxruntime nor onnxruntime-web has complex tensors.
- **More than one device**, and sharding over several: jaxodide has one host CPU device.
- **StableHLO and ahead-of-time compilation** (`jax.jit(f).lower(...)`, `jax.export`): they need XLA.
- **Mutable arrays** in jitted functions (`jax.new_ref`).
