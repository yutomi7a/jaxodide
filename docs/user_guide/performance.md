# Performance and memory

## Models and shapes

A jitted function becomes one ONNX model per jaxpr, that is, per combination of input shapes and dtypes (and static
arguments) it is called with. Building a model and its onnxruntime session costs far more than running it, so:

- **Keep shapes fixed.** A function called with 100 different lengths builds 100 models. Pad inputs to a few sizes
  where the lengths vary.
- **Jit larger functions.** Each call of a model has a fixed cost (about 0.3 ms on onnxruntime-web, as measured for
  jaxort), so one model that does the whole step is cheaper than many small ones.
- **Small eager steps are cheap.** A primitive applied outside of `jit` is computed with NumPy and builds no model.

A model lives as long as JAX keeps the jaxpr in its caches; `jax.clear_caches()` lets them go. At most 64 sessions
are alive at once over the whole process; a function called on more shapes than that rebuilds the sessions it needs
again.

## Speed

onnxruntime-web runs on one thread in WebAssembly. Measured for jaxort (onnxruntime-web 1.23.2), it was 3 to 4 times
slower than CPython's onnxruntime on one thread for heavy work, such as matrix products, and 7 to 19 times slower for
elementwise work. In Pyodide, onnxruntime-web computed a 512x512 `tanh(m @ m) @ m` in 23 ms, against 684 ms in NumPy:
this is why matrix products run on onnxruntime even outside of `jit`.

## Memory

- In the browser, each input and output is copied several times per call, between Pyodide's and onnxruntime-web's
  WebAssembly memories, which both hold the arrays: a 93 MB input took 290 MB in one and 410 MB in the other.
- onnxruntime-web's WebAssembly memory grows to about 3 times the largest run and never shrinks.
- Constants of a jitted function (arrays it closes over) are passed to the model on every call, like its arguments.
- In CPython, each onnxruntime session has its own thread pool; jaxodide creates sessions without onnxruntime's CPU
  memory arena, so that they do not keep the buffers of their largest run.
