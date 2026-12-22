# native/: jaxlib's host-side modules for Pyodide

JAX is pure Python, but it imports jaxlib, whose single native library bundles XLA (over 300 MB) and has no
WebAssembly build. Most of what JAX needs from jaxlib while *tracing* has nothing to do with XLA, though: pytrees,
configuration state, a few caches, the pretty printer and value canonicalization. This directory compiles exactly
those C++ sources of jaxlib 0.12.2, unchanged except where noted below, into one Pyodide extension module,
`jaxodide._native`, which jaxodide uses to run the real `jax` package in the browser.

This is an unofficial build, not affiliated with or endorsed by Google or the JAX authors.

| Submodule | jaxlib source | Name in JAX |
|---|---|---|
| `pytree` | `jaxlib/pytree.cc` | `jaxlib._jax.pytree` |
| `config` | `jaxlib/config.cc` | `jaxlib._jax.config` |
| `utils` | `jaxlib/utils.cc` | `jaxlib.utils` |
| `weakref_lru_cache` | `jaxlib/weakref_lru_cache*.cc` | `jaxlib.weakref_lru_cache` |
| `pretty_printer` | `jaxlib/_pretty_printer.cc` | `jaxlib._pretty_printer` |
| `canonicalize` | the canonicalize_value part of `jaxlib/py_values.cc` | `jaxlib._jax.canonicalize_value` and its setters |
| `dtypes` | `xla/python/bytes_dtype.cc` (`ExportBytesDType`, as `jaxlib/jax.cc` calls it) | `jaxlib._jax.bytes_dtype` |

The module is about 1.5 MB. It targets Pyodide 314.0.8 (Python 3.14, Emscripten 5.0.3); marimo's WebAssembly
notebooks use Pyodide 314 too.

## Building

Needs `uv`, `git`, `cmake`, `curl` and `unzip`, plus Node.js 22+ for the smoke test.

```sh
bash setup_toolchain.sh   # once: about 2 minutes and 2 GB, everything under toolchain/
bash build.sh             # about 20 seconds: ../src/jaxodide/_native.cpython-314-wasm32-emscripten.so
cd test && npm install && node smoke.mjs
```

`setup_toolchain.sh` installs:

1. `pyodide-build` 0.39.4 and `nanobind` 3.1.0 in a Python 3.14 virtual environment,
2. Pyodide's cross-build environment (the Python headers) and Emscripten with Pyodide's patches, through
   `pyodide xbuildenv install` / `install-emscripten`,
3. abseil-cpp, built with Pyodide's flags (`-fPIC -fwasm-exceptions -sSUPPORT_LONGJMP=wasm`),
4. the NumPy C headers of Pyodide's own NumPy wheel (wasm32 configuration).

Set `WORK=/some/dir` for the scripts to keep the toolchain elsewhere.

## ml_dtypes for Pyodide

JAX 0.12.2 requires ml_dtypes 0.7 or newer and raises at import with an older one. Pyodide 314.0.8 ships ml_dtypes
0.5.4, and PyPI has no WebAssembly wheel of 0.7, so jaxodide builds one:

```sh
bash build_ml_dtypes.sh   # about 30 seconds: dist/ml_dtypes-0.7.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl
```

It downloads the source distribution from PyPI, stops unless its SHA-256 is the one PyPI publishes, and builds it
unchanged with `pyodide build`. The wheel has to be installed in Pyodide before `jax`, in place of Pyodide's own
ml_dtypes. Once Pyodide ships ml_dtypes 0.7 or newer, this script can go.

## Changes to the jaxlib sources

The sources come from the `jax-v0.12.2` tag of jax-ml/jax (`jaxlib/`) and from openxla/xla at commit
`b154f08806fae95cdfba6c91c33957ce190d6003`, the one JAX 0.12.2 pins in its `MODULE.bazel` (`xla/python/nb_numpy.*`,
`xla/python/bytes_dtype.*`, `xla/python/safe_static_init.h`, `xla/tsl/python/lib/core/numpy.*`). When moving to a new
JAX release, take both from that release: jaxlib's files from its tag, XLA's from the commit it pins. Changes:

| File | Change |
|---|---|
| `pytree.cc` | The two protobuf serialization functions and their bindings are removed |
| `utils.cc`, `weakref_lru_cache_module.cc`, `_pretty_printer.cc` | `NB_MODULE(name, m)` becomes a plain function that fills a submodule (one line each) |
| `canonicalize_value.cc` / `.h` (new) | Lines 107-124, 1019-1180 and 1590-1652 of `py_values.cc` and the matching declarations of `py_values.h`, as they are. The includes are cut down to what this part uses (adding `nanobind/stl/string.h`, which `py_values.cc` got through other headers), and `InitCanonicalizeValueHandlers` does not register `PyArray`, which needs XLA |
| `module.cc` (new) | Puts the submodules together. The canonicalize bindings are copied from `jaxlib/jax.cc` and `jaxlib/jax_jit.cc`; the `dtypes` submodule is filled by `xla::ExportBytesDType`, as `jax.cc` fills `_jax` |
| Stand-in headers (new) | `jaxlib/pytree.pb.h` (a forward declaration), `xla/pjrt/exceptions.h` (`XlaRuntimeError` only), `tsl/profiler/lib/traceme.h` (a no-op `TraceMe`), `tsl/platform/platform.h` (empty) |

The jaxlib and XLA sources are under the Apache License 2.0, as stated at the top of each file, like the rest of
jaxodide (`../LICENSE`).
