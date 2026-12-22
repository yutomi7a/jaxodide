// Smoke test of the built extension in Pyodide, without JAX.
// Usage: npm install && node smoke.mjs [../../src/jaxodide/_native.cpython-314-wasm32-emscripten.so]
import { loadPyodide } from 'pyodide';
import fs from 'fs';
const so = process.argv[2] ?? new URL('../../src/jaxodide/_native.cpython-314-wasm32-emscripten.so', import.meta.url).pathname;
const py = await loadPyodide();
await py.loadPackage(['numpy'], { messageCallback: () => {} });
// Only the extension, under a package of its own name (the Python files of jaxodide are not needed here).
py.FS.mkdirTree('/lib/jaxodide');
py.FS.writeFile('/lib/jaxodide/__init__.py', '');
py.FS.writeFile('/lib/jaxodide/_native.cpython-314-wasm32-emscripten.so', fs.readFileSync(so));
py.runPython("import sys; sys.path.insert(0, '/lib')");
py.runPython(fs.readFileSync(new URL('smoke.py', import.meta.url), 'utf8'));
