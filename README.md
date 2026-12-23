# jaxodide

jaxodide runs the real [`jax`](https://github.com/jax-ml/jax) package (0.12.2) in [Pyodide](https://pyodide.org), the
CPython build for the browser, where jaxlib cannot be installed. JAX's own Python code does the tracing and the
transformations; jaxodide replaces jaxlib and will lower the primitives of JAX's jaxprs to ONNX, to run them on
onnxruntime-web.

**jaxodide is *unofficial***: it is not affiliated with or endorsed by Google, the JAX authors or the Pyodide project.

## Status

Early work: the first milestone, the skeleton, is done. Tracing works (`jax.make_jaxpr`, `jax.grad`, `jax.vmap`,
...), in CPython and in Pyodide 314, where `jaxodide.install()` takes about 4 seconds (the budget is 5), and
`jax.devices()` gives one host CPU device as on a CPU. Computing is the second milestone, in progress: jitted
functions run as ONNX models on onnxruntime (onnxruntime-web in Pyodide) and eager operations are computed with
NumPy, so far for the elementwise primitives (arithmetic, comparisons, conversions, select) and data movement
(reshaping, transposing, concatenating, slicing, padding, dynamic slices). The design is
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

In Pyodide, JAX 0.12.2 needs ml_dtypes 0.7, which Pyodide 314 does not ship yet: install the wheel that
`native/build_ml_dtypes.sh` builds together with jaxodide's own wheel, then `jax` and `opt_einsum` without
dependencies (`jax` requires jaxlib, which jaxodide replaces):

```python
import micropip
await micropip.install(["ml_dtypes-0.7.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl",
                        "jaxodide-0.0.0-py3-none-any.whl", "jax==0.12.2", "opt_einsum"], deps=False)
import jaxodide
jax = jaxodide.install()   # before anything imports jax; from now on `import jax` is the real JAX
print(jax.make_jaxpr(lambda x: jax.numpy.sin(x) * 2)(1.0))
```

## Development

```sh
uv sync --extra test
uv run --extra test pytest -q tests/test_jaxodide.py
```

On CPython the tests use jaxlib's own compiled modules in place of the WebAssembly build, run each script in
`tests/cases/` on real JAX and on jaxodide, and compare the results.

## License

Apache License 2.0 ([LICENSE](LICENSE)). `native/src/` contains sources of JAX and XLA (Copyright The JAX Authors and
The OpenXLA Authors), some of them modified as listed in [`native/README.md`](native/README.md).
