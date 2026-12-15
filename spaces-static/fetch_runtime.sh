#!/usr/bin/env bash
# Vendor onnxruntime-web into ort/ from npm, at a pinned version.
#
# The runtime is ~11 MB of WebAssembly. Committing it would put a binary blob
# that large into a research repository for no gain: it is a third-party
# artifact with a pinned version, so fetching it is reproducible. It is
# vendored rather than loaded from a CDN so the published Space makes no
# third-party request and works offline.
set -euo pipefail
VERSION="1.20.1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "fetching onnxruntime-web@${VERSION} from npm"
( cd "$TMP" && npm install "onnxruntime-web@${VERSION}" --no-audit --no-fund >/dev/null )

mkdir -p "$HERE/ort"
for f in ort.wasm.min.js ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  cp "$TMP/node_modules/onnxruntime-web/dist/$f" "$HERE/ort/$f"
  printf '  %-34s %8d bytes\n' "$f" "$(stat -c%s "$HERE/ort/$f")"
done
echo "ort/ ready — serve this directory and open index.html"
