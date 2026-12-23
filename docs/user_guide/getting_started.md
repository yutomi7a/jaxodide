# Getting started

jaxodide is meant for [Pyodide](https://pyodide.org), Python in the browser, where jaxlib cannot be installed. It
supports one JAX release at a time, the one jaxlib-wasm is built from: **JAX 0.12.2**, in **Pyodide 314**.

!!! note "Not released yet"
    jaxodide is not on PyPI yet. Until it is, build its wheel and the ml_dtypes wheel from the repository (see
    [Building the wheels](../developer_guide/contributing.md#building-the-wheels)) and install those files in
    place of the names below.

## Install

In Pyodide, install jaxodide with `micropip`, then JAX itself without its dependencies: `jax` requires jaxlib, which
has no Pyodide build and which jaxodide replaces. JAX 0.12.2 also needs ml_dtypes 0.7, newer than the 0.5.4 that
Pyodide 314 ships.

<!-- not run -->
```python
import micropip

await micropip.install(["jaxodide", "ml_dtypes>=0.7", "jax==0.12.2", "opt_einsum"], deps=False)
```

## Install jaxodide, then import JAX

`jaxodide.install()` must run before anything imports `jax` or `jaxlib`. From then on, `import jax` loads the real
JAX package, on jaxodide's stand-in for jaxlib. It returns the `jax` module, and calling it again does nothing.

```python
import jaxodide
jaxodide.install()

import jax
import jax.numpy as jnp

x = jnp.arange(3.0)
print(repr(x + 1))
print(jax.jit(lambda x: x * 2 + 1)(x))
print(jax.make_jaxpr(lambda x: x * 2 + 1)(x))
```

```
Array([1., 2., 3.], dtype=float32)
[1. 3. 5.]
{ lambda ; a:f32[3]. let
    b:f32[3] = mul a 2.0:f32[]
    c:f32[3] = add b 1.0:f32[]
  in (c,) }
```

From here on, JAX's own documentation applies: [JAX 101](https://docs.jax.dev/en/latest/101/index.html) is the
place to learn JAX. What jaxodide can compute so far is in [Status](status.md).

## Where the computing happens

JAX hands jaxodide two kinds of work:

- **A jitted function** (`jax.jit`, and the many `jax.numpy` functions that JAX jits itself, such as `jnp.add`) is
  traced to a jaxpr, which jaxodide lowers to one ONNX model and runs on onnxruntime-web (on onnxruntime in CPython).
  The model is kept while JAX keeps the jaxpr, so calling the function again with the same shapes runs it at once.
- **A primitive applied outside of `jit`**, such as `jax.lax.add(x, x)` or the steps of `jnp.arange`, is computed with
  NumPy, without a model. Matrix products (`dot_general`) are the exception: they run on onnxruntime, eager ones too,
  because NumPy computes them many times slower in Pyodide.

Both give the results XLA gives, apart from the documented [differences from XLA](differences_from_xla.md).

## In CPython

jaxodide also runs in CPython, which is how its tests compare it with real JAX: there, jaxlib's own compiled modules
take the place of the WebAssembly build (`jaxodide.install(native)`), and models run on the onnxruntime package. In
CPython you would normally use JAX with jaxlib itself.
