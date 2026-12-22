"""Build the `native` argument of `jaxodide.install` from an installed jaxlib, then hide that jaxlib.

On CPython the compiled modules come from jaxlib itself: the same C++ sources that `jaxodide._native` is built from.
This tests the Python side of `jaxodide` (the import hook and the stand-ins) without a WebAssembly build.
"""
import sys
import types

import jaxlib._jax as jaxlib_jax
import jaxlib._pretty_printer
import jaxlib.utils
import jaxlib.weakref_lru_cache

from jaxodide import _jaxlib

native = types.SimpleNamespace(
    pytree=jaxlib_jax.pytree,
    config=jaxlib_jax.config,
    utils=jaxlib.utils,
    weakref_lru_cache=jaxlib.weakref_lru_cache,
    pretty_printer=jaxlib._pretty_printer,
    dtypes=types.SimpleNamespace(bytes_dtype=jaxlib_jax.bytes_dtype),
    canonicalize=types.SimpleNamespace(
        set_enable_x64_state=jaxlib_jax.jax_jit.set_enable_x64_state,
        **{name: getattr(jaxlib_jax, name) for name in _jaxlib.CANONICALIZE_NAMES},
    ),
)
# From here on `import jaxlib...` must go through jaxodide's import hook.
for name in [name for name in sys.modules if name == "jaxlib" or name.startswith("jaxlib.")]:
    del sys.modules[name]
