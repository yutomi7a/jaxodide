# ADR 0001: Real JAX as the front end, with jaxpr primitives lowered to ONNX by jaxodide

- Status: accepted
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
- Floating point: XLA on CPU flushes subnormals to zero, as inputs and results; onnxruntime and NumPy keep them. `exp`,
  `log`, `sin`, `tanh` differ from XLA by 1 to 43 ulp on 7-16% of float32 inputs. NumPy and onnxruntime agree bit for
  bit on add, sub, mul, div, max and sqrt (20,008 inputs, subnormals included), not on exp, log, sin, tanh or pow.
- Speed: in Pyodide, a 512x512 `tanh(m @ m) @ m` took 23 ms on onnxruntime-web and 684 ms in NumPy; one call to
  onnxruntime-web costs about 0.3 ms however small. Against CPython's onnxruntime on one thread, onnxruntime-web was
  3-4 times slower on heavy work and 7-19 times on elementwise work (jaxort, onnxruntime-web 1.23.2).
- Memory: every onnxruntime session has its own thread pool (5 threads here) and, unless disabled, a CPU memory arena
  holding 2.6 times its inputs (disabled in jaxort ef77e5f9). onnxruntime-web keeps no buffers per session, but its
  WebAssembly memory grows to about 3 times the largest run and never shrinks.

## Target

Decided on 2026-12-22: jaxodide is for running the examples in JAX's documentation unchanged in the browser, for
example in marimo's or JupyterLite's notebooks. This is what a reimplementation such as jaxort cannot reach, and it is
countable. JAX's own test files measure coverage beyond that.

JAX 0.12.2's documentation (the `jax-v0.12.2` tag) has 286 pages, 158 of them with Python code (3,099 code cells), and
3,664 docstring example lines (`>>>`) in 82 source files. By a crude text search, 117 of the 158 pages touch devices,
sharding, Pallas, export, callbacks or accelerators. The tutorials are in `101` (7 pages with code), `201` (13), `301`
(8) and `notebooks` (26).

How it is counted (decided on 2026-12-22): the docstring examples of `jax.numpy`, `jax.lax`, `jax.random`, `jax.nn` and
`jax.scipy`, run as doctests so that the printed output is compared too, and the code cells of the tutorial pages in
`101`, `201` and `notebooks`, leaving out pages about multiple devices, sharding, Pallas and accelerators. A page counts
when all its cells run and print what JAX prints, within the documented floating point differences. Decided on
2026-12-23: a page that is about something else and has a section on sharding counts without that section and without
what sets up several devices for it. So far this is `201/callbacks.md`: its section "Callbacks and sharding" and the
line `jax.config.update('jax_num_cpu_devices', 8)` are left out (`PARTLY_EXCLUDED` in `tests/target/run.py`), and its
callbacks on one device are counted. Also decided on 2026-12-23: pages run with NumPy's global generator and Python's
`random` seeded (`pages.SEED` in `tests/target/pages.py`, after importing JAX, whose import draws from that generator),
since some draw data from them without a seed and their output would differ between any two runs; and a cell whose printed floats differ from JAX's only within the documented
floating point differences is listed as a known difference (`KNOWN_DIFFERENCES` in `tests/target/run.py`), its output
not compared and its errors still compared. So far this is cell 9 of `101/pytrees.md`, a loss after 100 steps of
training, whose last printed digit depends on the order of summation.

What the target implies for the rest of this ADR:

- Decided on 2026-12-22: callbacks are supported by evaluating a jaxpr that contains them on the eager path (see
  decision 5). `jax.debug.print` is used in 1 tutorial page in `101`, 3 in `201` and 2 in `notebooks`, and
  `pure_callback` in 2 in `201`.
- Decided on 2026-12-22: jaxodide presents one host CPU device, as JAX does on a CPU (see decision 1). The examples use
  the device APIs: `jax.devices()` (2 tutorial pages in `201`, 9 in `notebooks`), `x.devices()`, `x.sharding` (1 page in
  `101`, 4 in `201`, 11 in `notebooks`) and `jax.device_put` (7 and 9).
- Decided on 2026-12-22: the order of work (decision 4) follows the failures in this set, and the milestones are
  measured on it.
- Decided on 2026-12-22: arrays print as JAX prints them (`Array([1., 2.], dtype=float32)`), since doctests compare
  output; this includes the values that `jax.debug.print` formats.

## Decision

1. **Front end.** The real `jax` package, unchanged, in its latest release (decided on 2026-12-22): 0.12.2, released on
   2026-12-21. jaxlib's host-side code must match JAX's release exactly, so jaxlib-wasm is rebuilt from the
   `jax-v0.12.2` sources (the previous attempt's are 0.12.1), and jaxodide moves to each new release of JAX in the same
   way. jaxlib is replaced as in the previous attempt: the import hook and placeholders, jaxlib-wasm (jaxlib's host-side
   C++ built for Pyodide) and Python stand-ins. These parts are carried over from `jaxodide-jax2onnx` with its fixes
   (the array type is registered for `add_any`; weak references). Unlike there, where the factories of XLA clients
   raised, jaxodide presents one host CPU device, as JAX does on a CPU, so that `jax.devices()`, `x.devices()` and
   `x.sharding` give what the documentation shows (decided on 2026-12-22). What only a real XLA client can do (lowering
   to StableHLO, compiling) still raises. A concrete array is JAX's own `ArrayImpl` (decided on 2026-12-22): JAX
   defines it in Python and moves its methods onto jaxlib's C++ class, so jaxodide provides only what that class gives
   (`jaxlib/py_array.cc`: the constructor, the read-only attributes, the values, deletion), over a NumPy array, and the
   jaxlib functions that make arrays (`batched_device_put`, `array_result_handler` and the copies). Printing,
   `x.sharding`, `x.devices()` and indexing are then JAX's own code. The previous attempt's array class of its own would
   have had to match all of that by hand.
2. **One place for JAX internals.** Every private JAX function or registry jaxodide replaces or uses is reached
   through one module. At `install()` it checks that each of them exists and is the kind of object expected (a
   function, a dict, a class) and raises one error that lists every one that is missing or changed, so that moving to
   a new JAX release is a list to work through. It does not test behaviour; the tests do.
3. **Lowering.** A table from primitive to a lowering function that emits ONNX nodes directly, equation by equation,
   with no intermediate array API. The specification is the StableHLO specification together with JAX's own lowering
   rule for each primitive; where jaxodide differs (subnormals, transcendental functions), the difference is measured
   and documented. Many primitives JAX lowers not to one StableHLO operation but by tracing a Python function made of
   simpler primitives (`mlir.lower_fun` in JAX 0.12.2: `random_bits` and `threefry2x32`, `lgamma`, `digamma`, `igamma`,
   the cumulative reductions, and `erf_inv` on some platforms). Where JAX does so, jaxodide uses the same decomposition,
   so that only the simpler primitives need an ONNX lowering and the results follow JAX's own algorithms; how those
   functions can be reached is to be found out in milestone 2 (decided on 2026-12-22). jaxodide lowers the jaxprs inside
   higher-order primitives itself: `jit` and custom derivative calls are inlined, `scan` / `while` become ONNX Loop, and
   `cond` becomes If (decided on 2026-12-22). Evaluating every branch and selecting with Where, as jaxort does, would
   run branches on inputs they are not meant for (a branch guarding against a negative input still computes its NaN,
   which then spoils gradients); Where is considered only where a measurement shows If to be too slow. Typed PRNG keys
   cross models as their uint32 data, and `threefry2x32` is lowered from uint32 operations (jaxort already computes it
   bit-exactly). Models use ONNX opset 26 (decided on 2026-12-22): `bitcast_convert_type`, which JAX's float samplers
   use, needs BitCast from that opset, and onnxruntime-web 1.31.1 runs it. The copied writer moves from opset 18 to 26
   and gains the dtypes JAX uses (float16, bfloat16, int16, uint16, uint64, complex), each checked in onnxruntime and
   onnxruntime-web. The constants of a closed jaxpr (its `consts`) become inputs of the model and are passed on every
   call, while the literals inside equations stay in the graph (decided on 2026-12-22). Embedded as initializers, a
   large constant such as a closed-over weight matrix would be copied into the bytes of every model that uses it, hashed
   whenever its session is looked up (sessions are keyed by a hash of the model bytes) and kept alive by every such
   session; as an input it stays the one array that JAX's jaxpr holds.
4. **Order of work.** By the failures in the target set (the doctests and tutorial cells, see "Target"), then by JAX's
   own test files (decided on 2026-12-22). The 75 primitives of the previous attempt's test cases are only a first
   estimate of where to start.
5. **Execution.** A jitted function is one ONNX model per closed jaxpr, cached weakly by the jaxpr. Eager dispatch of a
   single primitive is evaluated with NumPy wherever NumPy can compute it (decided on 2026-12-22), except heavy
   operations such as `dot_general` and convolutions, which go to onnxruntime because NumPy runs them 30 times slower
   in Pyodide. Eager and jit then give the same bits for data movement, integer and bit operations, comparisons,
   select, and the operations IEEE 754 rounds correctly (add, sub, mul, div, sqrt). For functions such as exp, log,
   sin, tanh and pow, NumPy and onnxruntime use different implementations, so eager and jit may differ by a few ulp,
   as eager and jit may in JAX itself (XLA fuses and contracts operations under jit). The difference is measured per
   primitive and documented, and tests compare eager results of those primitives with a stated tolerance.
   Callbacks (`jax.debug.print` and `jax.debug.callback`, `jax.pure_callback`, `io_callback`) cannot run inside an
   ONNX model: ONNX has no operator that calls back into Python, and custom operators cannot be added to
   onnxruntime-web. A jaxpr that contains a callback is therefore not exported: it is evaluated equation by equation on
   the eager path, and each callback calls its Python function there (decided on 2026-12-22). This keeps the order of
   ordered callbacks and runs exactly the callbacks left in the jaxpr that JAX's transformations produced (`vmap`,
   `grad`, and the removal of unused `pure_callback` results). It is slower than one model, which matters little for
   debugging output. In JAX 0.12.2's tutorials, the 18 code cells with callbacks use them under `jit` (13), with `vmap`
   (4), with `grad` (3) and with `ordered=True` (2), and none inside `scan`, `while_loop` or `fori_loop`. A callback
   inside a loop would need the loop run from Python; splitting a jaxpr into models around its callbacks is left until
   an example needs the speed. `buffer_callback` is out of scope.
6. **Runtime.** jaxodide starts from a copy of jaxort's ONNX writer and runtime (decided on 2026-12-22; see "Sharing
   with jaxort" below), with these rules (decided on 2026-12-22):
   - onnxruntime sessions are created without the CPU memory arena.
   - A model, and its session, lives while its jaxpr is alive in JAX's caches (the weak cache of decision 5) and while
     it is among the most recently used sessions of the process; one bound covers all sessions, set from measurements
     (jaxort uses 256). Nothing keeps a session alive just because it was made for some shape.
   - On CPython, sessions keep onnxruntime's default number of threads: one thread made heavy work 2 to 5.7 times
     slower. On onnxruntime-web, sessions run on one thread, as in jaxort.
   - On onnxruntime-web, each input and output is copied several times per call, and the WebAssembly memories of
     Pyodide and onnxruntime-web both hold the arrays (a 93 MB input: 290 MB and 410 MB). Fewer copies is a goal,
     measured before and after each change.
7. **Testing.** As before: every case runs on real JAX and on jaxodide in CPython (with jaxlib's own compiled modules)
   and in Pyodide, comparing jaxprs and values, with edge inputs including integer division by 0 and INT_MIN / -1 and
   subnormals. JAX's own test files run on jaxodide one at a time under a memory cap, against a list of tests known to
   pass that may only grow.

## Sharing with jaxort

Decided on 2026-12-22: jaxodide copies jaxort's ONNX writer (`_onnx.py`, 167 lines) and runtime (`_runtime.py`, 274
lines) instead of depending on jaxort, and moves the runtime to a package shared by both projects once the conditions
below are met.

Why a copy first:

- jaxodide's needs already differ from jaxort's and are not settled: opset 26 rather than 18 (BitCast), more dtypes
  (float16, bfloat16, uint64, complex) and onnxruntime-web 1.31.1 rather than 1.23.2. A shared interface now would fix
  these differences before they are understood.
- Start-up time is a design goal. Importing `jaxort._runtime` runs `jaxort/__init__.py` and loads 52 modules of jaxort
  (about 80 ms in CPython, more in Pyodide), for a runtime that itself needs only the writer and NumPy.
- jaxort is not on PyPI yet, and depending on its private modules is what the previous attempt did; changes in jaxort
  (the missing uint64, the memory arena) then surfaced only inside jaxodide.
- The two files are about 440 lines, so keeping a copy in step costs little.

How the copy is kept:

- Each copied file states the jaxort commit it was copied from, and jaxodide changes it freely from there.
- A fix to the runtime that applies to both projects is made in both, and each commit names the other. Fixes known so
  far that the copy must include or that are open in both: sessions without the CPU memory arena (jaxort ef77e5f9);
  a bound on the sessions a jitted function keeps alive; uint64 tensors on onnxruntime-web; the thread pool per
  onnxruntime session (5 threads here; one thread made heavy work 2 to 5.7 times slower).

When to move the runtime to a shared package (the first that happens):

- The same runtime fix has had to be made in both projects for the second time.
- The two runtimes have the same interface: the same backends, the same session options and the same way of passing
  arrays, so that one package serves both without options that only one project uses.

The ONNX writer stays copied even then, unless the two writers have also converged: it is small, and jaxodide's opset
and dtypes are what it changes for.

## Consequences

- Each primitive costs one lowering and its tests. Differentiation, batching and the jnp API come from JAX; jaxort
  pays for each operation three times (a constant path, a traced path and a differentiation rule per ONNX op).
- jaxodide supports one JAX release at a time, the latest, and depends on private JAX functions. Each new release
  means rebuilding jaxlib-wasm and walking the list from decision 2, and releases are frequent: 0.12.0, 0.12.0.1,
  0.12.1 and 0.12.2 came out between 2026-10-19 and 2026-12-21.
- Start-up is JAX's import plus jaxlib-wasm: with JAX 0.12.2, `jaxodide.install()` took 3.88 to 3.93 s in Pyodide on
  Node.js (five runs on 2026-12-22, AMD Ryzen 5 7640U), against 8.0 s for the previous attempt with jax2onnx. The
  start-up budget is 5 s (decided on 2026-12-22), checked by `tests/test_pyodide.py`; what milestones 2 to 4 add
  must fit in the remaining second or so. The budget is for the development machine: CI only reports the time
  (decided on 2026-12-22, after GitHub's ubuntu-latest runner took 5.21 s).
- Download is JAX (pure Python) plus the 1.5 MB extension; no onnx, onnx_ir or jax2onnx.
- Following the latest JAX can require newer dependencies than Pyodide ships. JAX 0.12.2 requires ml_dtypes 0.7,
  while Pyodide 314.0.8 has 0.5.4 and the newest Pyodide (315.0.0a3) none, so jaxodide builds ml_dtypes 0.7.0 for
  Pyodide itself (`native/build_ml_dtypes.sh`, 102 KB) and ships it beside its own wheel until Pyodide catches up.
- Constants cost a transfer on every call instead of a copy in every model. On onnxruntime-web, jaxort's runtime copies
  each input several times per call (`tobytes`, the conversion to JavaScript, `slice`, and onnxruntime-web's copy into
  its WebAssembly memory), so large constants slow each call in proportion to their size. Keeping a model's constant
  tensors on the JavaScript side across calls is the first remedy to measure. onnxruntime also cannot fold
  computations on constants it does not see.
- Results follow onnxruntime's floating point, not XLA's: subnormals are kept and transcendental functions differ by a
  few ulp. Eager results of those functions come from NumPy and may differ from jit's by a few ulp. jaxodide documents
  this rather than hiding it behind test tolerances.

## Milestones

1. Skeleton: jaxlib-wasm rebuilt from the `jax-v0.12.2` sources, the front end carried over with one host CPU device;
   `jax.make_jaxpr` works in CPython (with jaxlib's modules) and in Pyodide (with jaxlib-wasm). Measure the import time
   of JAX in Pyodide and set a start-up budget for `install()` from it (the previous attempt took 8.0 s, mostly
   jax2onnx); every later milestone stays within it. CI runs the CPython tests, the type check and the WebAssembly
   build from the start.
2. Elementwise operations, data movement and reductions lowered; the eager NumPy path; how to reach JAX's
   decompositions (decision 3); a harness that runs the target set (doctests and tutorial cells) and reports what
   passes; the first JAX test files.
3. Control flow (`scan`, `while`, `cond`), random numbers and callbacks; the tutorial pages in `101` run unchanged.
4. Coverage driven by the target set and JAX's test files. Distribution: a wheel that holds the WebAssembly extension
   and installs with `micropip` (on PyPI).

## Open questions

None at the moment. The questions this ADR first left open (sharing with jaxort, the opset, eager arithmetic in NumPy,
the JAX release) were decided on 2026-12-22 and are recorded above.
