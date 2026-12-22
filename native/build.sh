#!/bin/bash
# Build the extension jaxodide._native for Pyodide 314 from src/, into ../src/jaxodide/_native.cpython-314-wasm32-emscripten.so.
# Submodules: pytree, config, utils, weakref_lru_cache, pretty_printer, canonicalize.
# Run setup_toolchain.sh once first.
set -euo pipefail
cd "$(dirname "$0")"
source "${WORK:-$PWD/toolchain}/env.sh"
source "$EMSDK/emsdk_env.sh" >/dev/null 2>&1
# Start from no objects, so that a file that fails to compile cannot be linked from an earlier build.
rm -rf obj
mkdir -p obj ../src/jaxodide
F="-O2 -fPIC -fwasm-exceptions -sSUPPORT_LONGJMP=wasm -std=c++20 -Isrc -I$PYINC -I$NB/include -I$NB/ext/robin_map/include -I$ABSL/include -I$NPINC -DNDEBUG"
pids=()
for f in src/jaxlib/*.cc src/xla/python/*.cc src/xla/tsl/python/lib/core/*.cc src/module.cc; do
  em++ $F -c "$f" -o "obj/$(echo "${f#src/}" | tr / _ | sed 's/\.cc$//').o" &
  pids+=($!)
done
em++ ${F/c++20/c++17} -c "$NB/src/nb_combined.cpp" -o obj/nb_combined.o &
pids+=($!)
# The compilers run in parallel; a bare `wait` would not report one that failed.
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if [ "$failed" -ne 0 ]; then
  echo "build.sh: compilation failed (see the errors above)" >&2
  exit 1
fi
em++ -O2 -fwasm-exceptions -sSUPPORT_LONGJMP=wasm -sSIDE_MODULE=1 obj/*.o \
  -Wl,--start-group "$ABSL"/lib/libabsl_*.a -Wl,--end-group \
  -o ../src/jaxodide/_native.cpython-314-wasm32-emscripten.so
ls -la ../src/jaxodide/_native.cpython-314-wasm32-emscripten.so
