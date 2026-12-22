# ADR 0001: Real JAX as the front end, with jaxpr primitives lowered to ONNX by jaxodide

- Status: proposed
- Date: 2026-12-22

## Context

jaxodide runs the real `jax` package in Pyodide (WebAssembly), where jaxlib cannot be installed. jaxort's ADR 0001
(`docs/developer_guide/decisions/0001-jax-free-stand-in.md` in jaxort) left this direction, "C", to jaxodide:
JAX provides the API, tracing, `grad`, `vmap` and custom derivatives, and jaxodide only has to lower each primitive of
the resulting jaxprs to ONNX once. jaxodide is started again from scratch, from jaxort and jaxlib-wasm only.

### What the previous attempt showed

The previous jaxodide (archived as `yutomi7a/jaxodide-jax2onnx`, direction "B") exported jaxprs with jax2onnx. Its
front end worked and is worth keeping:

- jaxlib's host-side C++ (pytree, config, utils, weakref_lru_cache, the pretty printer, canonicalize_value) built for
  Pyodide 314 as one extension of about 1.5 MB, an import hook serving `jaxlib.*`, and Python stand-ins for jit/pjit,
  `Array` and `Traceback`. With these, JAX's own code traced unchanged and gave JAX's own jaxprs and error messages.
- JAX dispatches every computation to `pjit._pjit_call_impl_python` and every transfer to
  `dispatch._device_put_impl`; replacing these two functions was enough to execute.

Its back end, jax2onnx, was the problem (all measured on 2026-12-22, Pyodide 314 on Node.js unless noted):

- Start-up: `install()` took 8.0 s; jax2onnx loaded 426 modules, more than JAX itself (254). Without flax and
  equinox, as in Pyodide, its plugin loading logged 123 tracebacks (4,674 lines).
- Semantics: integer `div` / `rem` were exported as ONNX Div / Mod, so a division by 0 raised in onnxruntime and
  `INT_MIN / -1` killed the process with SIGFPE (XLA defines -1, x, INT_MIN and 0). A uint64 `select` became a Where
  onnxruntime has no kernel for; `jax.random.key` was exported as an int32 BitShift onnxruntime rejects.
- Coverage: `inv`, `solve`, `svd`, `fft` of real input and `random.permutation` did not convert or run.
- Structure: jax2onnx converts the jaxprs inside `scan` / `while` / `cond` itself, so every fix in front of it had
  to trace those bodies again to reach them.
- Eager use: each new shape exported a model (21 ms each); a cached eager `x + 1.0` took 0.50 ms against 0.005 ms in
  NumPy. On CPython, JAX's `lax_numpy_operators_test` passed 1,083 of the 1,633 tests that pass on real JAX.

### Measurements that constrain the design

- JAX 0.12.1 defines 297 primitives. About 150 are in lax proper (lax, slicing, control flow, windowed reductions,
  trig, exp/log, convolution); 13 more in special functions, 18 in linear algebra and 16 in random. Parallel (36),
  cuDNN (11), state, export and the like are outside the scope. The previous jaxodide's test cases and memo's RSA
  model bind 75 distinct primitives (including jit, scan, while, cond, custom_jvp_call and the random primitives).
- Floating point: XLA on CPU flushes subnormals to zero, as inputs and results; onnxruntime and NumPy keep them.
  `exp`, `log`, `sin`, `tanh` differ from XLA by 1 to 43 ulp on 7-16% of float32 inputs. NumPy and onnxruntime agree
  bit for bit on add, sub, mul, div, max and sqrt (20,008 inputs, subnormals included), not on exp, log, sin, tanh or pow.
- Speed: in Pyodide, a 512x512 `tanh(m @ m) @ m` took 23 ms on onnxruntime-web and 684 ms in NumPy; one call to
  onnxruntime-web costs about 0.3 ms however small. Against CPython's onnxruntime on one thread, onnxruntime-web was
  3-4 times slower on heavy work and 7-19 times on elementwise work (jaxort, onnxruntime-web 1.23.2).
- Memory: every onnxruntime session has its own thread pool (5 threads here) and, unless disabled, a CPU memory arena
  holding 2.6 times its inputs (disabled in jaxort ef77e5f9). onnxruntime-web keeps no buffers per session, but its
  WebAssembly memory grows to about 3 times the largest run and never shrinks.

## Decision (proposed)

1. **Front end.** The real `jax` package, one pinned release (0.12.1 to start), unchanged. jaxlib is replaced as in
   the previous attempt: the import hook and placeholders, jaxlib-wasm (jaxlib's host-side C++ built for Pyodide) and
   Python stand-ins. These parts are carried over from `jaxodide-jax2onnx` with its fixes (the backend client
   factories raise; the array type is registered for `add_any`; weak references).
2. **One place for JAX internals.** Every private JAX function or registry jaxodide replaces or uses is reached
   through one module that checks them at `install()` and names what moved, so that moving to a new JAX release is a
   list to work through.
3. **Lowering.** A table from primitive to a lowering function that emits ONNX nodes directly, equation by equation,
   with no intermediate array API. The specification is XLA's operation semantics; where jaxodide differs (subnormals,
   transcendental functions), the difference is measured and documented. jaxodide lowers the jaxprs inside higher-order
   primitives itself: `jit` and custom derivative calls are inlined, `scan` / `while` become ONNX Loop, `cond` becomes
   If (or Where when every branch is cheap). Typed PRNG keys cross models as their uint32 data, and `threefry2x32` is
   lowered from uint32 operations (jaxort already computes it bit-exactly).
4. **Order of work.** The 75 primitives above first, ordered by use; then the rest of lax proper, special functions,
   random and linear algebra as programs need them. JAX's own tests measure coverage.
5. **Execution.** A jitted function is one ONNX model per closed jaxpr, cached weakly by the jaxpr. Eager dispatch of a
   single primitive is evaluated with NumPy where NumPy gives onnxruntime's bits (data movement, integer and bit
   operations, comparisons, select, add, sub, mul, div, max, min, sqrt), and goes to onnxruntime otherwise, including
   heavy operations such as `dot_general`, which NumPy runs 30 times slower in Pyodide.
6. **Runtime.** onnxruntime sessions are created without the CPU memory arena, their number is bounded, and a model is
   never kept only because of its shape. The runtime is shared with jaxort or kept in step with it (see the open
   questions).
7. **Testing.** As before: every case runs on real JAX and on jaxodide in CPython (with jaxlib's own compiled modules)
   and in Pyodide, comparing jaxprs and values, with edge inputs including integer division by 0 and INT_MIN / -1 and
   subnormals. JAX's own test files run on jaxodide one at a time under a memory cap, against a list of tests known to
   pass that may only grow.

## Consequences

- Each primitive costs one lowering and its tests. Differentiation, batching and the jnp API come from JAX; jaxort
  pays for each operation three times (a constant path, a traced path and a differentiation rule per ONNX op).
- jaxodide is tied to one JAX release and to private JAX functions. Each upgrade has to rebuild jaxlib-wasm and walk the
  list from decision 2.
- Start-up is JAX's import plus jaxlib-wasm. JAX's import time in Pyodide has not been measured yet; it bounds what
  jaxodide can reach without jax2onnx.
- Download is JAX (pure Python) plus the 1.5 MB extension; no onnx, onnx_ir or jax2onnx.
- Results follow onnxruntime's floating point, not XLA's: subnormals are kept and transcendental functions differ by a
  few ulp. jaxodide documents this rather than hiding it behind test tolerances.

## Milestones (proposed)

1. Skeleton: the front end carried over; `jax.make_jaxpr` works in CPython (with jaxlib's modules) and in Pyodide
   (with jaxlib-wasm). Measure JAX's import time in Pyodide.
2. Elementwise operations, data movement and reductions lowered; the eager NumPy path; first JAX test files.
3. Control flow (`scan`, `while`, `cond`) and random numbers; memo's models run unchanged.
4. Coverage driven by JAX's test files and by the programs jaxodide is meant to run.

## Open questions

- **Sharing with jaxort.** jaxodide needs an ONNX writer (jaxort's is 167 lines, opset 18, eight dtypes, Loop / If
  bodies) and a runtime (jaxort's is 274 lines: session cache, onnxruntime and onnxruntime-web backends). jaxort's
  ADR leaves the choice to jaxodide. The options are to depend on jaxort through a public API that jaxort would add,
  to depend on its private modules as the previous attempt did, or to copy them. Copying the writer and depending on a
  public runtime would keep fixes such as the arena in one place.
- **Opset.** jaxort writes opset 18. `bitcast_convert_type` (used by JAX's float samplers) needs BitCast from opset 26,
  which onnxruntime-web 1.31.1 runs. The writer needs more dtypes too (float16, bfloat16, int16, uint16, uint64,
  complex), each of which has to be checked in both onnxruntime and onnxruntime-web.
- **Eager arithmetic in NumPy.** Moving add, mul and the like to NumPy keeps onnxruntime's bits on CPython. Whether
  NumPy in Pyodide agrees with onnxruntime-web has not been measured.
- **Which JAX release.** 0.12.1 matches the jaxlib-wasm sources at hand. A later release means rebuilding them first.
