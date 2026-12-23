"""jaxodide: run the real JAX (the `jax` package) where jaxlib cannot be installed, such as Pyodide.

jaxodide is unofficial: it is not affiliated with Google, the JAX authors or the Pyodide project.

JAX itself is pure Python; what it lacks in the browser is jaxlib, which bundles XLA. `install()` puts a stand-in
for jaxlib in front of the import system, so that `import jax` loads the real JAX package on top of:

- jaxlib's own host-side C++ code (pytree, config, utils, weakref_lru_cache, pretty printer, canonicalize_value,
  bytes_dtype), compiled to WebAssembly as the `jaxodide._native` extension (built from `native/`), and
- Python stand-ins for the parts of jaxlib that JAX needs while tracing (see `_jaxlib.py`), and an XLA client with
  one host CPU device (`_client.py`).

Tracing works as in JAX (`jax.make_jaxpr`, `jax.grad`, `jax.vmap`, ...), because it is JAX's own code. Jitted
computations run as ONNX models (`_execute.py`, `_lowering.py`) on onnxruntime, or onnxruntime-web in Pyodide, and
eager primitives are computed with NumPy (`_eager.py`), for the primitives that `_lowering.RULES` lowers so far. Only one JAX release is supported (see `JAXLIB_VERSION`), since JAX requires the exact jaxlib
it was released with.
"""
from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

from . import _jax_internals, _jaxlib, _stub

__all__ = ["JAXLIB_VERSION", "install"]

JAXLIB_VERSION = _jaxlib.JAXLIB_VERSION


def install(native: Any = None) -> ModuleType:
    """Make `import jax` load the real JAX without jaxlib, and return the `jax` module.

    `native` is the module with jaxlib's compiled host code; by default `jaxodide._native`, the WebAssembly build
    that ships inside the package for Pyodide. Must be called before anything imports `jax` or `jaxlib`.
    """
    jaxlib = sys.modules.get("jaxlib")
    if isinstance(jaxlib, _stub.StubModule) and "jax" in sys.modules:
        return sys.modules["jax"]  # already installed
    if jaxlib is not None or "jax" in sys.modules:
        raise RuntimeError("jaxodide.install() must run before `jax` or `jaxlib` is imported")
    if native is None:
        native = importlib.import_module("jaxodide._native")
    missing = [name for name in _jaxlib.NATIVE_SUBMODULES if not hasattr(native, name)]
    if missing:
        raise ImportError(f"{native!r} lacks the submodules {missing}; rebuild it from native/")
    _stub.install(_jaxlib.replacements(native))
    import jax

    if jax.__version__ != JAXLIB_VERSION:
        raise ImportError(f"jaxodide supports jax {JAXLIB_VERSION} only, but jax {jax.__version__} is installed")
    _jax_internals.check(jax.__version__)
    from . import _eager, _execute  # noqa: PLC0415  (they reach JAX's internals, which exist only now)

    _execute.install()
    _eager.install()
    return jax
