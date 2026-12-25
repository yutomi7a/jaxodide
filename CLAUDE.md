# jaxodide

jaxodide runs the real `jax` package in Pyodide (WebAssembly), where jaxlib cannot be installed. JAX's own Python code
does the tracing and the transformations; jaxodide replaces jaxlib and lowers the primitives of JAX's jaxprs to ONNX
itself, to run them on onnxruntime-web (onnxruntime in CPython).
It is unofficial: not affiliated with Google, the JAX authors or the Pyodide project. Keep the docs saying so.

## Status
- Started again from scratch on 2026-12-22, from jaxort and jaxlib-wasm only. Milestone 1 (the skeleton) was done on
  2026-12-22: tracing works on JAX 0.12.2 in CPython and Pyodide, with one host CPU device, JAX's internals are
  reached through one module, and CI runs it all. Milestone 2 (computing) is in progress: jitted
  functions run as ONNX models and eager primitives are computed with NumPy, so far for the elementwise, data
  movement (gather, scatter and sort included) and reduction primitives (cumsum too), and dot_general (on
  onnxruntime, eager too);
  302 of the 480 target doctests and 1 of the 17 target pages (101/pytrees.md) that pass on JAX pass on 2026-12-25.
- The design is ADR 0001 (`docs/decisions/0001-real-jax-with-own-lowering.md`), accepted on 2026-12-22: the target
  (JAX's documentation examples), the JAX release, the opset, eager in NumPy, one host CPU device, constants as inputs,
  callbacks on the eager path, copying jaxort's writer and runtime, the runtime rules and the milestones. Follow it;
  changing a decision, and any new open question, is the user's to decide. Do not build on an open question as if it
  were settled.
- The previous attempt exported jaxprs with jax2onnx. It is archived as `yutomi7a/jaxodide-jax2onnx`, with a local
  checkout in `../jaxodide-jax2onnx`. Its front end (jaxlib-wasm in `native/`, the import hook in `_stub.py`, the
  stand-ins in `_jaxlib.py`) and its tests are the material to carry over; read them there.
- jaxort (`../jaxort`) is a separate project that reimplements JAX without JAX. Its ADR 0001 gives jaxodide this
  direction ("C"). jaxort does not depend on jaxodide.

## Layout
- `src/jaxodide/` `__init__.py` (`install(native=None)`), `_stub.py` (import hook, placeholders for jaxlib names),
  `_jaxlib.py` (stand-ins and `replacements(native)`, the map from `(module, name)` to what the stubs serve),
  `_client.py` (the XLA client with one host CPU device: `Client`, `Device`, `Memory`, `DeviceList`),
  `_array.py` (the C++ part of JAX's `ArrayImpl` over a NumPy array, and the jaxlib functions that make arrays),
  `_jax_internals.py` (every private JAX object jaxodide uses, `INTERNALS`, reached with `get` and checked at
  `install()`), `_sharding.py` (jaxlib's sharding classes, onto which JAX moves its own methods, and XLA's
  `HloSharding` for the shardings of one device: replicated, manual, unknown, unreduced; tiles raise),
  `_onnx.py` / `_runtime.py` (jaxort's ONNX writer and runtime, copied at jaxort 0f303614: opset 26, onnxruntime and
  onnxruntime-web 1.31.1; models take and give only the dtypes in `_runtime.FEED_DTYPES`, no bfloat16, no complex),
  `_lowering.py` (the table of rules from primitive to ONNX nodes, `KERNELS` / `AVOIDED_KERNELS` measured from
  onnxruntime, `decomposition` for JAX's `mlir.lower_fun` functions), `_execute.py` (replaces
  `pjit._pjit_call_impl_python`: one model per jaxpr, cached weakly), `_eager.py` (replaces
  `dispatch.xla_primitive_callable`: eager primitives with a NumPy rule in `RULES`, the rest through JAX's dispatch)
- `native/` jaxlib-wasm: jaxlib 0.12.2's host-side C++ and XLA's files at the commit JAX pins, mostly unchanged,
  `module.cc`, stand-in headers, `setup_toolchain.sh` / `build.sh` (Pyodide 314.0.8) and a smoke test in `native/test/`.
  Every change to a copied source must be listed in `native/README.md`.
- `tests/cases/` scripts that print results as JSON; `native_from_jaxlib.py` gives jaxlib's own compiled modules in
  place of the WebAssembly build.
- `docs/` the site's pages (zensical, `mkdocs.yml`); `docs/decisions/` the ADRs, which are pages of the site too
- `scripts/` `gen_primitives.py` (writes `docs/reference/primitives.md` from the rule tables; `tests/test_docs.py`
  checks it is current) and `gen_target.py` (writes `docs/reference/target.md` from the target set's results)
- `tests/target/` the harness of the target set (ADR 0001): `doctests.py` (docstring examples), `pages.py` (tutorial
  pages), `run.py` (runs them with real JAX or jaxodide and compares; `EXCLUDED` pages, and `PARTLY_EXCLUDED`
  sections of pages), `fetch_docs.sh`.

## Principles
- Do not reimplement JAX. JAX's own code runs unchanged and gives JAX's own jaxprs, results and error messages;
  jaxodide changes only what replaces jaxlib and how primitives are executed.
- Do not use jax2onnx. Each primitive is lowered by jaxodide, with XLA's operation semantics as the specification.
  Where jaxodide's results differ (subnormals, transcendental functions), measure the difference and document it.
- Prefer compiling more of jaxlib's own C++ over writing a Python stand-in, when it does not pull in XLA.
- Reach every private JAX function or registry through one place, so that a new JAX release is a list to check:
  add it to `INTERNALS` in `_jax_internals.py` and use `_jax_internals.get`, never `import jax._src...` elsewhere.

## Naming
- Use descriptive names (`value`, `dtype`, `closed_jaxpr`, `replacements`), not shorthand (`x`, `dt`, `cj`).
- Exception: stand-ins keep jaxlib's names and signatures, and functions that replace JAX's keep JAX's parameter names.

## Types
- Every function annotates its parameters and return value. ty runs in CI with a pinned version (1.5.0);
  where ty cannot know a type (JAX internals, the native module), use `typing.cast` or `Any` with a short comment
  rather than changing behaviour.

## Workflow for changes
- One issue per commit. Each commit carries its own tests and leaves the CPython tests and the type check
  ("Testing changes") green.
- Commit identity: author and committer are both `yutomi7a <39802664+yutomi7a@users.noreply.github.com>`.
  Do not rely on the machine's git config; commit with
  `git -c user.name=yutomi7a -c user.email=39802664+yutomi7a@users.noreply.github.com commit`.
  Never use a personal email address anywhere in history.
- Commit messages are in English: a short imperative subject, then a body saying what was wrong
  (with a concrete number or example) and how it is fixed. End with a `Co-Authored-By: Claude` trailer.
- Code comments, docstrings, error messages and docs are English only.
- Bump the version only for a release, and only when the user asks for one. A push does not need a new version number.
- A fix to `_onnx.py` or `_runtime.py` (copied from jaxort) that applies to jaxort too is committed in both
  projects, and each commit message names the other's commit (ADR 0001, "Sharing with jaxort").
- Stop after every commit. Once a commit is made, report its diff summary and test results and end the turn;
  wait for the user's reply before starting the next change, even when the request named several issues, a plan
  lists the next steps, or the next fix looks obvious. A fix committed in both jaxort and jaxodide (see above) is
  one step: commit it in both, then stop. On 2026-12-23, in both projects, several commits followed one another
  without a reply.
- Do not push.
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
- CPython: `uv run --extra test pytest -q tests/test_jaxodide.py tests/test_target.py tests/test_runtime.py
  tests/test_lowering.py tests/test_compute.py tests/test_docs.py` (about 10 minutes), which runs each script in
  `tests/cases/` on real JAX and on jaxodide in subprocesses and compares the results (`tests/compare.py`: computed
  values by their bytes, with only the differences ADR 0001 documents), tests the harness and the ONNX runtime, and
  runs the site's examples on both (`tests/test_docs.py`: what they print, the outputs the pages show, links).
  Type check: `uv run --extra test --with ty==1.5.0 ty check`.
- jaxlib-wasm: once `bash native/setup_toolchain.sh`, then `bash native/build.sh` after any change in `native/`, and
  the smoke test `(cd native/test && npm install && node smoke.mjs)`. `bash native/build_ml_dtypes.sh` builds the
  ml_dtypes 0.7 wheel that JAX 0.12.2 needs in Pyodide (into `native/dist/`).
- Pyodide: after building both, `(cd tests/web && pnpm install)` (Pyodide and onnxruntime-web, which `run.mjs` serves
  on a local port because Node.js cannot fetch file: URLs) and
  `uv run --extra test pytest -q tests/test_pyodide.py`, which runs the same scripts in Pyodide 314 and compares them
  with JAX in CPython. It is skipped when something is missing; set `JAXODIDE_REQUIRE_PYODIDE=1` to make that an error.
  Pyodide is 32-bit, so NumPy integers that JAX's own code puts into jaxprs print as `np.int32(...)` there; the
  comparison treats them as `np.int64(...)` (`platform_neutral`).
- Target set: `bash tests/target/fetch_docs.sh` once, then, one at a time and under the memory cap,
  `uv run --extra test --extra target python tests/target/run.py jax` (about 2 minutes), the same with `jaxodide`,
  and `... run.py compare` for what passes. Results go to `tests/target/results/` (git-ignored).
- Site: `uv run --only-group docs zensical build --clean` (or `serve`) builds `docs/` with the navigation in
  `mkdocs.yml` into `site/` (git-ignored); `.github/workflows/docs.yml` deploys it to GitHub Pages on a push to main.
- Every file a script downloads is checked against a SHA-256 written in the script before it is used.
- CI (`.github/workflows/test.yml`) runs the CPython tests with the type check, and builds jaxlib-wasm and ml_dtypes
  to run the smoke test and the Pyodide tests (Node.js 22). The start-up budget is checked only here; CI sets
  `JAXODIDE_START_UP_REPORT_ONLY=1` and reports the time as a notice. The repository uses SHA-256 object IDs, which
  `actions/checkout` supports from v6 on; v4 and v5 fail with "mismatched algorithms".
- Compare with real JAX: jaxprs as well as values, in CPython (with jaxlib's own compiled modules in place of the
  WebAssembly build) and in Pyodide. Include edge inputs: 0, -0, inf, nan, empty arrays, x64 and Python scalars, and
  for integers division by 0 and INT_MIN / -1 (onnxruntime raises on the first and traps with SIGFPE on the second,
  killing the process). A comparison with a tolerance hides differences such as XLA's flushing of subnormals.
- Check that each new test fails on the code before the fix.
- Pyodide's `run_sync` needs JSPI: Node.js 22 needs `--experimental-wasm-jspi`; Node.js 26 rejects that flag.
