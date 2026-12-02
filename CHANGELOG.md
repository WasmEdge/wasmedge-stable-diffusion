## 0.4.0 (2026-12-02)

### Breaking Changes

- the Rust session API replaces the legacy contexts and requires version 2 of the WasmEdge Stable Diffusion guest ABI.

### Features

- add CLI params (#9)
- migrate the Rust guest and CLI to the session ABI

### Fixes

- use the Rust compiler from the release commit
- support bounded JSON encoding with older serde-json
- recover empty uploads before retrying WASI assets
- verify release contents before publishing
- reject non-finite generation parameters
