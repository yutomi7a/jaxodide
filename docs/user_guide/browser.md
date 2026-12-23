# In the browser

## What jaxodide needs

- **Pyodide 314**, the release jaxlib-wasm is built for.
- **JavaScript Promise Integration (JSPI).** A computation waits for onnxruntime-web, which works with JavaScript
  promises, through Pyodide's `run_sync`. That needs a JavaScript engine with JSPI, and Python code entered through
  `pyodide.runPythonAsync` or a function called with `callPromising`; under the synchronous `pyodide.runPython`,
  `run_sync` raises "Cannot stack switch because the Python entrypoint was a synchronous function". Node.js 22 needs
  the `--experimental-wasm-jspi` flag; Node.js 26 has JSPI without it (and rejects the flag).
- **Network access to jsDelivr**, once per page load (see below).

## What is downloaded

| What | Size | When |
|---|---:|---|
| JAX 0.12.2 (pure Python) and opt_einsum | 3.8 MB | with `micropip` |
| jaxodide, with jaxlib's host code compiled to WebAssembly | 1.5 MB extension | with `micropip` |
| ml_dtypes 0.7 for Pyodide | 0.1 MB | with `micropip` |
| onnxruntime-web 1.31.1: its module, Emscripten's module and the WebAssembly binary | 15 MB | at the first computation that runs a model |

jaxodide downloads onnxruntime-web's three files from the jsDelivr CDN itself, checks each against the SHA-256 written
in jaxodide, and only then runs them: a changed file on the CDN raises an error instead of running. onnxruntime-web
gets the checked bytes and downloads nothing itself. It runs on one thread.

## A page that runs jaxodide

<!-- not run -->
```html
<script src="https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.js"></script>
<script type="module">
  const pyodide = await loadPyodide();
  await pyodide.loadPackage("micropip");
  await pyodide.runPythonAsync(`
    import micropip
    await micropip.install(["jaxodide", "ml_dtypes>=0.7", "jax==0.12.2", "opt_einsum"], deps=False)

    import jaxodide
    jaxodide.install()
    import jax.numpy as jnp
    print(jnp.linspace(0.0, 1.0, 5))
  `);
</script>
```

## Start-up

`jaxodide.install()` imports JAX, and that is most of its cost: in Pyodide on Node.js it takes about 3.9 s (AMD Ryzen
5 7640U, 2026-12-22). The first computation that runs a model adds the download of onnxruntime-web; later ones only
build the models they need.
