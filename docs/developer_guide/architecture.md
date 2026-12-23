# Architecture

The design and the reasons for it are in [decision 0001](../decisions/0001-real-jax-with-own-lowering.md). This page
is the map of the code (`src/jaxodide/`).

## Overview

```
import jax                 jaxodide's import hook serves `jaxlib` and its modules:
                           jaxlib's own C++ (jaxodide._native)  +  Python stand-ins

jax.jit(f)(x)              JAX traces f to a jaxpr and calls pjit._pjit_call_impl_python,
                           replaced by _execute.call_impl  ->  _lowering: one ONNX model per jaxpr
                                                           ->  _runtime: onnxruntime / onnxruntime-web

jax.lax.add(x, y)          JAX calls dispatch.xla_primitive_callable for the primitive,
                           replaced by _eager.primitive_callable  ->  a NumPy rule,
                                                                  or else JAX's own path to a jitted primitive
```

Everything else, tracing and the transformations above all, is JAX's own code and runs unchanged.

## Replacing jaxlib

- **`_stub.py`**: the import hook. `install()` puts a finder in front of the import system that serves `jaxlib` and
  its submodules; names jaxodide does not provide are placeholders that raise when used.
- **`_jaxlib.py`**: the stand-ins, and `replacements(native)`, the map from each `(module, name)` of jaxlib to what
  the stubs serve. Stand-ins keep jaxlib's names and signatures.
- **`jaxodide._native`**: jaxlib's own host-side C++ (pytrees, configuration state, caches, the pretty printer, value
  canonicalization), compiled to WebAssembly; see [jaxlib-wasm](jaxlib_wasm.md).
- **`_client.py`**: the XLA client with one host CPU device (`Client`, `Device`, `Memory`, `DeviceList`).
- **`_array.py`**: the C++ part of JAX's `ArrayImpl`, over a NumPy array, and the jaxlib functions that make arrays.
- **`_sharding.py`**: jaxlib's sharding classes, onto which JAX moves its own methods, and XLA's `HloSharding` for
  the shardings of one device.

## Reaching JAX's internals

jaxodide replaces a few of JAX's private functions and uses some of its private objects. All of them are listed in
`INTERNALS` in **`_jax_internals.py`** and reached with `_jax_internals.get`; nothing else imports `jax._src`. At
`install()` every entry is checked, so that a new JAX release is a list to go through rather than errors deep in a
computation.

## Computing

- **`_execute.py`** replaces `pjit._pjit_call_impl_python`. JAX's own `_finalize_lojax` resolves the shardings and
  prunes unused inputs; the jaxpr is lowered to one ONNX model, cached weakly while JAX keeps the jaxpr, and its
  outputs become JAX's `ArrayImpl`s on the one device. The jaxpr's constants are inputs of the model, passed on every
  call.
- **`_lowering.py`** is the table `RULES` from primitive name to a rule that emits ONNX nodes for one equation, with
  XLA's operation semantics as the specification. Where JAX lowers a primitive by tracing a Python function
  (`mlir.lower_fun`), the rule traces the same function and lowers its jaxpr (`decomposition`). `KERNELS` lists the
  dtypes onnxruntime has a kernel for, per operator, as measured; an operation in another dtype is computed in a wider
  one (`Graph.compute`), and data movement moves the bits (`Graph.move`). `AVOIDED_KERNELS` lists kernels that give
  wrong results, which jaxodide does without.
- **`_eager.py`** replaces `dispatch.xla_primitive_callable`. A primitive with a NumPy rule in `RULES`, applied to
  plain arrays on the one device, is computed with NumPy; its result's type comes from the primitive's own abstract
  evaluation. Anything else goes on to JAX's own function, and so to a one-primitive ONNX model.
- **`_onnx.py`** and **`_runtime.py`** are jaxort's ONNX writer and runtime, copied: the model's bytes, the sessions
  (at most 64 alive), onnxruntime in CPython, and in Pyodide onnxruntime-web, downloaded and checked by SHA-256 and
  waited for with `run_sync`.
