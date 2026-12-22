# jaxodide

jaxodide runs the real `jax` package in Pyodide (WebAssembly), where jaxlib cannot be installed. JAX's own Python code
does the tracing and the transformations; jaxodide replaces jaxlib and lowers the primitives of JAX's jaxprs to ONNX
itself, to run them on onnxruntime-web (onnxruntime in CPython).
It is unofficial: not affiliated with Google, the JAX authors or the Pyodide project. Keep the docs saying so.

## Status
- Started again from scratch on 2026-12-22, from jaxort and jaxlib-wasm only. There is no code yet.
- The design is ADR 0001 (`docs/decisions/0001-real-jax-with-own-lowering.md`), still *proposed* as a whole. Decided
  on 2026-12-22: the target, JAX's documentation examples running unchanged in the browser (counted as doctests and
  tutorial cells, see the ADR), one host CPU device as JAX has on a CPU, the latest JAX release (0.12.2, with jaxlib-wasm rebuilt from its sources), ONNX opset 26, eager
  primitives in NumPy wherever NumPy can compute them (a few ulp from jit for exp, log and the like, documented), and
  a copy of jaxort's ONNX writer and runtime (see the ADR for when the runtime moves to a shared package). New open
  questions are the user's to decide; do not build on one as if it were settled.
- The previous attempt exported jaxprs with jax2onnx. It is archived as `yutomi7a/jaxodide-jax2onnx`, with a local
  checkout in `../jaxodide-jax2onnx`. Its front end (jaxlib-wasm in `native/`, the import hook in `_stub.py`, the
  stand-ins in `_jaxlib.py`) and its tests are the material to carry over; read them there.
- jaxort (`../jaxort`) is a separate project that reimplements JAX without JAX. Its ADR 0001 gives jaxodide this
  direction ("C"). jaxort does not depend on jaxodide.

## Principles
- Do not reimplement JAX. JAX's own code runs unchanged and gives JAX's own jaxprs, results and error messages;
  jaxodide changes only what replaces jaxlib and how primitives are executed.
- Do not use jax2onnx. Each primitive is lowered by jaxodide, with XLA's operation semantics as the specification.
  Where jaxodide's results differ (subnormals, transcendental functions), measure the difference and document it.
- Prefer compiling more of jaxlib's own C++ over writing a Python stand-in, when it does not pull in XLA.
- Reach every private JAX function or registry through one place, so that a new JAX release is a list to check.

## Naming
- Use descriptive names (`value`, `dtype`, `closed_jaxpr`, `replacements`), not shorthand (`x`, `dt`, `cj`).
- Exception: stand-ins keep jaxlib's names and signatures, and functions that replace JAX's keep JAX's parameter names.

## Types
- Every function annotates its parameters and return value. Once there is code, ty runs in CI with a pinned version;
  where ty cannot know a type (JAX internals, the native module), use `typing.cast` or `Any` with a short comment
  rather than changing behaviour.

## Workflow for changes
- One issue per commit. Each commit carries its own tests and leaves the full test suite green.
- Commit identity: author and committer are both `yutomi7a <39802664+yutomi7a@users.noreply.github.com>`.
  Do not rely on the machine's git config; commit with
  `git -c user.name=yutomi7a -c user.email=39802664+yutomi7a@users.noreply.github.com commit`.
  Never use a personal email address anywhere in history.
- Commit messages are in English: a short imperative subject, then a body saying what was wrong
  (with a concrete number or example) and how it is fixed. End with a `Co-Authored-By: Claude` trailer.
- Code comments, docstrings, error messages and docs are English only.
- Bump the version only for a release, and only when the user asks for one. A push does not need a new version number.
- Do not push. Stop after committing and report the diff summary and test results.
- Never force-push or rewrite published history.

## Testing changes
- The development machine has 16 GB of memory. Run only tests that can be expected to fit in it, and estimate
  before starting. Run one test command at a time (not several in the background), give pytest-xdist few workers
  (`-n 4` at most), and run JAX's own tests one file at a time. If a run would not fit, say so instead of starting it.
- Run anything heavy under a memory cap, so that it is killed instead of freezing the desktop:
  `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 <command>`. The machine has 13 GiB of usable RAM,
  60 GB of swap on disk and no OOM daemon, so running out of RAM means thrashing, not a quick kill: on 2026-12-22,
  JAX's own tests on the previous jaxodide, with 8 workers, grew to 11 GB of RAM and 57 GB of swap and froze it.
- Why such runs grow: every new shape is a new ONNX model and onnxruntime session. Each session has its own thread
  pool (5 threads, about 40 MB of address space here) and, unless disabled, a CPU memory arena holding 2.6 times its
  inputs. onnxruntime-web's WebAssembly memory grows to about 3 times the largest run and never shrinks.
- Before a long run, time one short run and estimate the whole. Output under `/tmp` is lost on a restart.
- Measure memory (RSS) in a fresh process: after other tests, memory the allocator keeps counts as growth.
  Compare speeds by alternating the variants, at least 5 runs each, and report the median and the range.
- Compare with real JAX: jaxprs as well as values, in CPython (with jaxlib's own compiled modules in place of the
  WebAssembly build) and in Pyodide. Include edge inputs: 0, -0, inf, nan, empty arrays, x64 and Python scalars, and
  for integers division by 0 and INT_MIN / -1 (onnxruntime raises on the first and traps with SIGFPE on the second,
  killing the process). A comparison with a tolerance hides differences such as XLA's flushing of subnormals.
- Check that each new test fails on the code before the fix.
- Pyodide's `run_sync` needs JSPI: Node.js 22 needs `--experimental-wasm-jspi`; Node.js 26 rejects that flag.
