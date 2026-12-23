# Contributing

## Principles

- **Do not reimplement JAX.** JAX's own code runs unchanged and gives JAX's own jaxprs, results and error messages;
  jaxodide changes only what replaces jaxlib and how primitives are computed.
- **Lower each primitive with XLA's semantics as the specification**, edge cases included. Where results still
  differ, measure the difference and document it in [Differences from XLA](../user_guide/differences_from_xla.md);
  the tests allow exactly the documented differences.
- **Prefer compiling more of jaxlib's own C++** over writing a Python stand-in, when it does not pull in XLA.
- **Reach JAX's private functions through `_jax_internals`** only, so that a new JAX release is one list to check.

## Setting up

```sh
uv sync --extra test
```

In CPython, jaxlib's own compiled modules (installed with the `test` extra) take the place of the WebAssembly build.

## Testing

Every case runs on real JAX and on jaxodide, and the results are compared: jaxprs as text, computed values by their
bytes (`tests/compare.py`), with edge inputs such as 0, -0, inf, NaN, empty arrays, x64, Python scalars, and for
integers division by 0 and `INT_MIN / -1`. A new test must fail on the code before the fix.

```sh
# CPython (a few minutes), and the type check
uv run --extra test pytest -q tests/test_jaxodide.py tests/test_target.py tests/test_runtime.py \
    tests/test_lowering.py tests/test_compute.py tests/test_docs.py
uv run --extra test --with ty==1.5.0 ty check

# Pyodide: after building jaxlib-wasm and the ml_dtypes wheel (see jaxlib-wasm)
(cd tests/web && pnpm install)
JAXODIDE_REQUIRE_PYODIDE=1 uv run --extra test pytest -q tests/test_pyodide.py
```

The scripts in `tests/cases/` print their results as JSON; the tests run each in a new process on both sides. In
Pyodide they run on Node.js; Node.js 22 needs `--experimental-wasm-jspi`, which the tests pass.

Every new shape is a new ONNX model and onnxruntime session, each with its own thread pool, so large runs grow in
memory. On Linux, run anything heavy under a memory cap, so that it is stopped instead of the machine swapping:

```sh
systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 uv run --extra test pytest -q ...
```

## The target set

JAX's documentation examples measure progress ([Target set](../reference/target.md)). They run in about two
minutes per side:

```sh
bash tests/target/fetch_docs.sh   # once
uv run --extra test --extra target python tests/target/run.py jax
uv run --extra test --extra target python tests/target/run.py jaxodide
uv run --extra test --extra target python tests/target/run.py compare
uv run --extra test python scripts/gen_target.py   # the Target set page
```

## Adding a primitive

1. Add a lowering rule to `RULES` in `src/jaxodide/_lowering.py`, following XLA's semantics. If onnxruntime lacks a
   kernel for a dtype, add the operator to `KERNELS` (measured by `tests/cases/kernel_cases.py`).
2. Unless it is a heavy operation (matrix products, convolutions), add a NumPy rule with the same semantics to
   `RULES` in `src/jaxodide/_eager.py`.
3. Add cases to a script in `tests/cases/` (or a new one with its test in `tests/test_compute.py` and
   `tests/test_pyodide.py`), in every dtype and with edge values, jitted and eager.
4. Regenerate the [Primitives](../reference/primitives.md) page: `uv run --extra test python scripts/gen_primitives.py`.

## The site

```sh
uv run --only-group docs zensical serve   # or: build --clean, into site/
```

The pages are in `docs/` and the navigation in `mkdocs.yml`. `tests/test_docs.py` runs each page's Python examples on
real JAX and on jaxodide and checks that both print the same, and that an output shown after an example is what it
prints; `<!-- jaxodide only -->` before an example skips it on JAX, `<!-- not run -->` skips it. It also checks links
and that the Primitives page is current.

## Building the wheels

jaxodide is not released yet. To install it in Pyodide, build jaxlib-wasm (see [jaxlib-wasm](jaxlib_wasm.md)), then
the wheel, which takes the WebAssembly extension:

```sh
uv build --wheel   # dist/jaxodide-0.0.0-py3-none-any.whl
```

and install it with the ml_dtypes wheel from `native/dist/`, then `jax==0.12.2` and `opt_einsum`, all with
`micropip.install(..., deps=False)`.

## Commits

One issue per commit, with its tests; each commit leaves the tests and the type check passing. The message is a short
imperative subject, then what was wrong, with a concrete example or number, and how it is fixed.
