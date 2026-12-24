# jaxodide

jaxodide runs the real [`jax`](https://github.com/jax-ml/jax) package (0.12.2) in [Pyodide](https://pyodide.org), the
CPython build for the browser, where jaxlib cannot be installed. JAX's own Python code does the tracing and the
transformations; jaxodide replaces jaxlib and lowers the primitives of JAX's jaxprs to ONNX itself, to run them on
onnxruntime-web (onnxruntime in CPython).

Documentation: <https://yutomi7a.github.io/jaxodide/>

**jaxodide is *unofficial***: it is not affiliated with or endorsed by Google, the JAX authors or the Pyodide project.

## Status

Early work: the first milestone, the skeleton, is done. Tracing works (`jax.make_jaxpr`, `jax.grad`, `jax.vmap`,
...), in CPython and in Pyodide 314, where `jaxodide.install()` takes about 4 seconds (the budget is 5), and
`jax.devices()` gives one host CPU device as on a CPU. Computing is the second milestone, in progress: jitted
functions run as ONNX models on onnxruntime (onnxruntime-web in Pyodide) and eager operations are computed with
NumPy, so far for the elementwise primitives (arithmetic, comparisons, conversions, select, shifts, bit counts,
bitcasts), data movement (reshaping, transposing, concatenating, slicing, padding, dynamic slices, gathers,
scatters, sorts) and reductions (sums, products, maxima, minima, `all`, `any`, `argmax`, `argmin`). Matrix
products (`dot_general`) run on onnxruntime, eager ones too. The design is
[ADR 0001](docs/decisions/0001-real-jax-with-own-lowering.md).

## How it works

`jaxodide.install()` puts a stand-in for jaxlib in front of the import system, so that `import jax` loads the real JAX
on top of:

- `jaxodide._native`: jaxlib's own host-side C++ (pytrees, configuration state, caches, the pretty printer, value
  canonicalization, `bytes_dtype`), compiled to a Pyodide extension of about 1.5 MB. See [`native/`](native/README.md).
- Python stand-ins for the rest of what JAX needs while tracing (`jit`/`pjit`, `Array`, tracebacks), an XLA client
  with one host CPU device and its memories, jaxlib's sharding classes, and the C++ part of JAX's own array class
  over NumPy arrays, so that `jax.device_put` gives arrays that print and behave as JAX's; everything else that needs
  XLA is a placeholder, and lowering to StableHLO raises.

Computing replaces XLA in two places (`_execute.py`, `_eager.py`):

- A jitted function is lowered to one ONNX model per jaxpr: `_lowering.py` has a rule per primitive that emits ONNX
  nodes, with XLA's semantics as the specification (integer division by zero, saturating conversions, -0.0 ...). The
  model is cached while JAX keeps the jaxpr and runs on onnxruntime 1.31.1, or onnxruntime-web 1.31.1 in Pyodide.
- An eager primitive is computed with NumPy, by rules with the same semantics, where NumPy can compute it; anything
  else goes through JAX's own dispatch to an ONNX model.

Results have XLA's bits, except that subnormals are kept where XLA's CPU backend flushes them to zero and that
transcendental functions (exp, log, sin, tanh, pow ...) may differ by a few ulp; the tests measure both.

In Pyodide, JAX 0.12.2 needs ml_dtypes 0.7, which Pyodide 314 does not ship yet: install the wheel that
`native/build_ml_dtypes.sh` builds together with jaxodide's own wheel, then `jax` and `opt_einsum` without
dependencies (`jax` requires jaxlib, which jaxodide replaces):

```python
import micropip
await micropip.install(["ml_dtypes-0.7.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl",
                        "jaxodide-0.0.0-py3-none-any.whl", "jax==0.12.2", "opt_einsum"], deps=False)
import jaxodide
jax = jaxodide.install()   # before anything imports jax; from now on `import jax` is the real JAX
import jax.numpy as jnp

x = jnp.arange(3.0)
print(repr(x + 1))                           # Array([1., 2., 3.], dtype=float32)
print(jax.jit(lambda x: x * 2 + 1)(x))       # [1. 3. 5.]
print(jax.make_jaxpr(lambda x: x * 2 + 1)(x))
```

Both computations run ONNX models: many `jax.numpy` functions, `jnp.add` among them, are jitted in JAX itself.
Primitives applied outside of jit, such as `jax.lax.add(x, x)` or the steps of `jnp.arange`, are computed with NumPy.

onnxruntime-web is not part of the wheel: at the first computation that runs an ONNX model, jaxodide downloads its
three files (1.31.1, from the jsDelivr CDN), checks each against the SHA-256 written in `_runtime.py`, and runs them.
Each model run waits for onnxruntime-web with Pyodide's `run_sync`, which needs JavaScript Promise Integration
(JSPI) in the browser or Node.js.

## Development

```sh
uv sync --extra test
uv run --extra test pytest -q tests/test_jaxodide.py tests/test_target.py tests/test_runtime.py \
    tests/test_lowering.py tests/test_compute.py tests/test_docs.py
uv run --extra test --with ty==1.5.0 ty check
```

On CPython the tests use jaxlib's own compiled modules in place of the WebAssembly build, run each script in
`tests/cases/` on real JAX and on jaxodide, and compare the results: jaxprs as text, computed values by their bytes
(`tests/compare.py`). `tests/test_pyodide.py` runs the same scripts in Pyodide 314 on Node.js, once jaxlib-wasm and
the ml_dtypes wheel are built and `tests/web` is installed (see `CLAUDE.md`).

## License

Apache License 2.0 ([LICENSE](LICENSE)). `native/src/` contains sources of JAX and XLA (Copyright The JAX Authors and
The OpenXLA Authors), some of them modified as listed in [`native/README.md`](native/README.md).
