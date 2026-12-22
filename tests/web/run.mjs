// Run a script on the real JAX in Pyodide, with jaxodide and its WebAssembly extension.
// Usage: node [--experimental-wasm-jspi] run.mjs <ml_dtypes wheel> <jaxodide wheel> <Python script>
// The .py files next to the script are copied too, so it can import them. Writes to stderr how long
// jaxodide.install() took; the script's own output goes to stdout.
import { loadPyodide } from "pyodide";
import fs from "node:fs";
import path from "node:path";

const [mlDtypesWheel, jaxodideWheel, script] = process.argv.slice(2).map((file) => path.resolve(file));
const pyodide = await loadPyodide({ stdout: (text) => console.log(text), stderr: (text) => console.error(text) });
// NumPy from Pyodide; ml_dtypes from our own wheel (JAX 0.12.2 needs 0.7, Pyodide 314 has 0.5.4).
await pyodide.loadPackage(["numpy", "micropip"], { messageCallback: () => {} });
pyodide.FS.mkdirTree("/wheels");
for (const wheel of [mlDtypesWheel, jaxodideWheel]) {
  pyodide.FS.writeFile("/wheels/" + path.basename(wheel), fs.readFileSync(wheel));
}
pyodide.FS.mkdirTree("/scripts");
for (const fileName of fs.readdirSync(path.dirname(script))) {
  if (fileName.endsWith(".py")) {
    pyodide.FS.writeFile("/scripts/" + fileName, fs.readFileSync(path.join(path.dirname(script), fileName)));
  }
}
// jax pins jaxlib, which has no Pyodide build and which jaxodide replaces: install without dependencies.
await pyodide.runPythonAsync(`
import micropip
wheels = ["emfs:/wheels/${path.basename(mlDtypesWheel)}", "emfs:/wheels/${path.basename(jaxodideWheel)}"]
await micropip.install(wheels + ["jax==0.12.2", "opt_einsum==3.4.0"], deps=False)
`);
const exitCode = pyodide.runPython(`
def _main():
    import runpy, sys, time, traceback
    try:
        start = time.perf_counter()
        import jaxodide
        jaxodide.install()
        seconds = time.perf_counter() - start
        stub = type(sys.modules["jaxlib"]).__name__
        sys.stderr.write(f"jaxodide.install() took {seconds:.2f} s; jaxlib is {stub}\\n")
        sys.path.insert(0, "/scripts")
        runpy.run_path("/scripts/${path.basename(script)}", run_name="__main__")
    except BaseException:
        traceback.print_exc()
        return 1
    return 0
_main()`);
// Writes to a pipe are asynchronous, and process.exit drops what is still queued: flush both streams first.
const flushed = (stream) => new Promise((resolve) => stream.write("", resolve));
await Promise.all([flushed(process.stdout), flushed(process.stderr)]);
process.exit(exitCode);
