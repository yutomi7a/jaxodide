# API

jaxodide has almost no API of its own: once it is installed, the API is JAX's.

## `jaxodide.install(native=None)`

Makes `import jax` load the real JAX without jaxlib, and returns the `jax` module.

It must run before anything imports `jax` or `jaxlib`; afterwards, calling it again returns `jax` and does nothing
else.

`native` is the module with jaxlib's compiled host code. By default it is `jaxodide._native`, the WebAssembly build
that ships inside the package for Pyodide. jaxodide's tests in CPython pass a module made of jaxlib's own compiled
modules instead (`tests/cases/native_from_jaxlib.py`).

It raises:

- `RuntimeError` if `jax` or `jaxlib` was imported before it;
- `ImportError` if the installed `jax` is not the release jaxodide supports (`JAXLIB_VERSION`), if `native` lacks one
  of jaxlib's modules, or if JAX's private functions that jaxodide replaces have changed.

## `jaxodide.JAXLIB_VERSION`

The JAX and jaxlib release jaxodide supports, the one jaxlib-wasm is built from. JAX requires the exact jaxlib it was
released with, so jaxodide supports one release at a time.

<!-- jaxodide only -->
```python
import jaxodide

print(jaxodide.JAXLIB_VERSION)
```

```
0.12.2
```

## Errors while computing

- A primitive that jaxodide cannot lower yet raises `NotImplementedError` (jaxodide's `LoweringError`), naming the
  primitive, when a computation needs it; see [Primitives](primitives.md).
- What needs XLA itself raises `NotImplementedError` saying so: lowering to StableHLO (`jax.jit(f).lower(...)`,
  `jax.export`) and the parts of jaxlib's client that only XLA has.
