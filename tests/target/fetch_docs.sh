#!/bin/bash
# Download JAX's documentation at the release jaxodide follows, for the target set of ADR 0001: the tutorial pages of
# docs/101, docs/201 and docs/notebooks (the MyST .md versions) go into tests/target/docs/.
set -euo pipefail
cd "$(dirname "$0")"
TAG=jax-v0.12.2
# The SHA-256 of GitHub's archive of the tag, as downloaded on 2026-12-22.
SHA256=e30e71b2598936c1fa0d2f435bc83105a0fbc2baa6da93d7036e7c78309336c4
ARCHIVE=download/$TAG.tar.gz

mkdir -p download
if [ ! -f "$ARCHIVE" ]; then
  curl -sfL -o "$ARCHIVE.part" "https://github.com/jax-ml/jax/archive/refs/tags/$TAG.tar.gz"
  mv "$ARCHIVE.part" "$ARCHIVE"
fi
if ! echo "$SHA256  $ARCHIVE" | sha256sum -c --quiet; then
  echo "fetch_docs.sh: $ARCHIVE does not have the expected SHA-256; delete it and run again" >&2
  exit 1
fi
rm -rf docs
mkdir docs
tar xzf "$ARCHIVE" -C docs --strip-components=2 --wildcards \
  "jax-$TAG/docs/101/*.md" "jax-$TAG/docs/201/*.md" "jax-$TAG/docs/notebooks/*.md"
ls docs/*/*.md | wc -l
