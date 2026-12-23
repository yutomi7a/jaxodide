# jaxlib-wasm

JAX is pure Python, but it imports jaxlib, whose native library bundles XLA (over 300 MB) and has no WebAssembly
build. What JAX needs from jaxlib while tracing has little to do with XLA: pytrees, configuration state, a few caches,
the pretty printer and value canonicalization. `native/` compiles exactly those C++ sources of jaxlib 0.12.2, mostly
unchanged, into one Pyodide extension module of about 1.5 MB, `jaxodide._native`.

| Submodule | jaxlib source |
|---|---|
| `pytree` | `jaxlib/pytree.cc` |
| `config` | `jaxlib/config.cc` |
| `utils` | `jaxlib/utils.cc` |
| `weakref_lru_cache` | `jaxlib/weakref_lru_cache*.cc` |
| `pretty_printer` | `jaxlib/_pretty_printer.cc` |
| `canonicalize` | the canonicalize_value part of `jaxlib/py_values.cc` |
| `dtypes` | `xla/python/bytes_dtype.cc` |

It targets Pyodide 314.0.8 (Python 3.14, Emscripten 5.0.3).

## Building

Needs `uv`, `git`, `cmake`, `curl` and `unzip`, and Node.js 22 or newer for the smoke test:

```sh
bash native/setup_toolchain.sh   # once: about 2 minutes and 2 GB, under native/toolchain/
bash native/build.sh             # about 20 seconds: src/jaxodide/_native.cpython-314-wasm32-emscripten.so
(cd native/test && npm install && node smoke.mjs)
```

JAX 0.12.2 requires ml_dtypes 0.7, newer than the 0.5.4 that Pyodide 314 ships, and PyPI has no WebAssembly wheel of
it, so `native/` builds one from PyPI's source distribution, checked by its SHA-256:

```sh
bash native/build_ml_dtypes.sh   # about 30 seconds: native/dist/ml_dtypes-0.7.0-...-wasm32.whl
```

The sources, every change made to them, and the toolchain are described in
[`native/README.md`](https://github.com/yutomi7a/jaxodide/blob/main/native/README.md). Every change to a copied
source must be listed there.
