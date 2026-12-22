# jaxodide

jaxodide runs the real [`jax`](https://github.com/jax-ml/jax) package (0.12.2) in [Pyodide](https://pyodide.org), the
CPython build for the browser, where jaxlib cannot be installed. JAX's own Python code does the tracing and the
transformations; jaxodide replaces jaxlib and will lower the primitives of JAX's jaxprs to ONNX, to run them on
onnxruntime-web.

**jaxodide is *unofficial***: it is not affiliated with or endorsed by Google, the JAX authors or the Pyodide project.

## Status

Early work. Tracing works (`jax.make_jaxpr`, `jax.grad`, `jax.vmap`, ...); computing does not yet. The design is
[ADR 0001](docs/decisions/0001-real-jax-with-own-lowering.md).

## How it works

`jaxodide.install()` puts a stand-in for jaxlib in front of the import system, so that `import jax` loads the real JAX
on top of:

- `jaxodide._native`: jaxlib's own host-side C++ (pytrees, configuration state, caches, the pretty printer, value
  canonicalization, `bytes_dtype`), compiled to a Pyodide extension of about 1.5 MB. See [`native/`](native/README.md).
- Python stand-ins for the rest of what JAX needs while tracing (`jit`/`pjit`, `Array`, tracebacks); everything that
  needs XLA is a placeholder.

```python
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
