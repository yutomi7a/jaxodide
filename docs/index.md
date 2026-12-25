# jaxodide

**jaxodide** runs the real [JAX](https://docs.jax.dev/en/latest/) (the `jax` package, 0.12.2) in
[Pyodide](https://pyodide.org), the CPython build for the browser, where jaxlib cannot be installed. JAX's own Python
code does the tracing and the transformations; jaxodide replaces jaxlib, lowers the primitives of JAX's jaxprs to
[ONNX](https://onnx.ai/) itself, and runs them on onnxruntime-web (on [onnxruntime](https://onnxruntime.ai/) in
CPython).

```python
import jaxodide
jaxodide.install()  # before anything imports jax: from now on `import jax` is the real JAX

import jax
import jax.numpy as jnp


@jax.jit
def rms(x):
    return jnp.sqrt(jnp.mean(x ** 2))


print(rms(jnp.array([3.0, 4.0])))
print(jax.grad(rms)(jnp.array([3.0, 4.0])))
```

```
3.535534
[0.42426407 0.56568545]
```

## Key features

- **The real JAX**: `jit`, `grad`, `vmap`, pytrees, custom derivatives and JAX's error messages are JAX's own code,
  unchanged. A jaxpr traced on jaxodide is the jaxpr JAX traces.
- **XLA's semantics**: each primitive is lowered with XLA's operation semantics as the specification, down to integer
  division by zero, saturating conversions and the sign of -0.0, and tested value by value against real JAX.
- **Eager in NumPy**: a primitive applied outside of `jit` is computed with NumPy, without building a model.
- **One host CPU device**, as JAX has on a CPU.

## Status

Work in progress ([details](user_guide/status.md)). Tracing works; computing (milestone 2 of [decision
0001](decisions/0001-real-jax-with-own-lowering.md)) covers the elementwise, data movement and reduction primitives,
`gather`, `scatter`, `sort`, `top_k`, `cumsum` and `dot_general` so far. Of JAX's own documentation examples that run
on JAX, 302 of 480 docstring examples and 1 of 17 tutorial pages give the same output on jaxodide (2026-12-25).

Start with [Getting started](user_guide/getting_started.md); results differ from XLA's only as
[Differences from XLA](user_guide/differences_from_xla.md) lists.

## jaxodide or jaxort

[jaxort](https://yutomi7a.github.io/jaxort/) reimplements a subset of JAX's API without JAX, and needs only NumPy and
onnxruntime. jaxodide runs JAX itself, so code and libraries written for JAX run unchanged, at the cost of loading
JAX in the browser.

---

jaxodide is an independent project. It is not affiliated with or endorsed by Google, the JAX authors or the Pyodide
project.
