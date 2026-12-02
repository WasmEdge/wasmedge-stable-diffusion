#!/usr/bin/env bash
set -euo pipefail

crate=wasmedge_stable_diffusion
response="$RUNNER_TEMP/crate-version.json"
status=$(curl -sS --retry 3 -o "$response" -w '%{http_code}' \
    -A "WasmEdge release ($GITHUB_SERVER_URL/$GITHUB_REPOSITORY)" \
    "https://crates.io/api/v1/crates/$crate/$VERSION")

case "$status" in
    404) echo 'publish=true' >> "$GITHUB_OUTPUT" ;;
    200)
        # crates.io records the SHA-256 of the entire uploaded .crate archive.
        if ! jq -e --arg expected "$CHECKSUM" \
            '.version | .yanked == false and .checksum == $expected' "$response" >/dev/null; then
            echo "::error::Published $crate $VERSION is yanked or differs from the release package."
            exit 1
        fi
        echo 'publish=false' >> "$GITHUB_OUTPUT"
        ;;
    *) echo "::error::crates.io returned HTTP $status for $crate $VERSION"; exit 1 ;;
esac
