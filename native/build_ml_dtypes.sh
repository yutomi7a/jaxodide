#!/bin/bash
# Build ml_dtypes for Pyodide 314, into dist/ml_dtypes-<version>-cp314-cp314-pyemscripten_*_wasm32.whl.
# JAX 0.12.2 requires ml_dtypes 0.7 or newer and refuses to import with an older one, but Pyodide 314.0.8 ships
# ml_dtypes 0.5.4, and PyPI has no WebAssembly wheel of 0.7. Run setup_toolchain.sh once first.
set -euo pipefail
cd "$(dirname "$0")"
WORK=${WORK:-$PWD/toolchain}
VERSION=0.7.0
# The SHA-256 PyPI publishes for ml_dtypes-0.7.0.tar.gz.
SHA256=67fd890fb09d1e068cfe1b4dc8e204430ae7632102b4a4f854b093b6f02b3950
SDIST="$WORK/ml_dtypes-$VERSION.tar.gz"

if [ ! -f "$SDIST" ]; then
  curl -sfL -o "$SDIST.part" "https://files.pythonhosted.org/packages/source/m/ml_dtypes/ml_dtypes-$VERSION.tar.gz"
  mv "$SDIST.part" "$SDIST"
fi
if ! echo "$SHA256  $SDIST" | sha256sum -c --quiet; then
  echo "build_ml_dtypes.sh: $SDIST does not have the expected SHA-256; delete it and run again" >&2
  exit 1
fi

rm -rf "$WORK/ml_dtypes-src"
mkdir -p "$WORK/ml_dtypes-src" dist
tar xzf "$SDIST" -C "$WORK/ml_dtypes-src"
rm -f dist/ml_dtypes-*.whl
(cd "$WORK/ml_dtypes-src/ml_dtypes-$VERSION" &&
  PYODIDE_XBUILDENV_PATH="$WORK/xbuildenv" "$WORK/venv/bin/pyodide" build . --outdir "$OLDPWD/dist")
ls -la dist/ml_dtypes-$VERSION-*.whl
