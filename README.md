# wasmedge-stable-diffusion

Rust guest bindings and a command-line example for WasmEdge's Stable Diffusion
plug-in. Version 0.4 of this crate uses guest ABI **2** (plug-in 0.5.0).
A session loads a model and can serve both text-to-image and image-to-image
requests. See the [upstream ABI](https://github.com/WasmEdge/WasmEdge/blob/029b3866c23be9dfb8b38869f20a3755b26e403e/plugins/wasmedge_stablediffusion/ABI.md)
for accepted model formats, option names and limits.

## Download and run

Use a WasmEdge runtime and matching plug-in built with
[WasmEdge PR #5672](https://github.com/WasmEdge/WasmEdge/pull/5672) or later.
To build them from source, configure WasmEdge with
`-DWASMEDGE_PLUGIN_STABLEDIFFUSION=ON`. Ensure WasmEdge can discover the
plug-in (set `WASMEDGE_PLUGIN_PATH` to its directory when using a build tree).
With WasmEdge's stand-in, `Session::open` reports ABI version 0. An older
plug-in missing the session imports fails at Wasm module instantiation.

Each published guest version has its own CLI in [GitHub Releases](https://github.com/WasmEdge/wasmedge-stable-diffusion/releases).
Run the following in the directory where you keep your models and output,
using the tag of the release you want.

```sh
tag=v0.4.0
wasm="wasmedge-stable-diffusion-$tag.wasm"
gh release download "$tag" --repo WasmEdge/wasmedge-stable-diffusion --pattern "$wasm"
```

Place your model in `models/` and create a separate output directory. The
examples use the filename `sd-v1-5.safetensors`. One compatible model is the
[SD 1.5 FP16 checkpoint used by WasmEdge's tests](https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive/blob/main/v1-5-pruned-emaonly-fp16.safetensors).
The guest reads model weights, LoRAs and embeddings under the read-only
`/models` preopen. The plug-in also checks whether another writable preopen
would let the guest modify those files. Input images can come from any
guest-readable directory.

```sh
mkdir -p out
wasmedge --dir "/models:$PWD/models:readonly" --dir "/out:$PWD/out" "$wasm" \
  -m /models/sd-v1-5.safetensors -p "a lighthouse at dawn" -s 42 -o /out/dawn.png
wasmedge --dir "/models:$PWD/models:readonly" --dir "/out:$PWD/out" "$wasm" \
  -m /models/sd-v1-5.safetensors --mode img2img -i /out/dawn.png \
  -p "the same lighthouse at night" --strength 0.6 -o /out/night.png
```

Use `--help` to see the CLI options. With `-b 3 -o /out/dawn.png`, the guest
writes `dawn.png`, `dawn-2.png` and `dawn-3.png` one at a time. The CLI
defaults to a 128 MiB guest buffer limit per image. Set `--max-image-bytes`
to change it. The host independently enforces its image dimensions and model
limits.

## Build from source

From the repository root, compile the CLI into a temporary directory. Use
the resulting `$wasm` in the run commands above.

```sh
rustup target add wasm32-wasip1
build_dir=$(mktemp -d)
cargo build --locked --release --target wasm32-wasip1 \
  --manifest-path example/Cargo.toml --target-dir "$build_dir"
wasm="$build_dir/wasm32-wasip1/release/wasmedge_stable_diffusion_example.wasm"
```

## Releases

Configure GitHub and crates.io before enabling automatic releases in
`WasmEdge/wasmedge-stable-diffusion`.

1. In **Settings → Actions → General → Workflow permissions**, enable
   **Allow GitHub Actions to create and approve pull requests**.
   [GitHub Actions repository settings](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-github-actions-settings-for-a-repository#preventing-github-actions-from-creating-or-approving-pull-requests)
2. In **Settings → Environments**, create `crates-io`. Under **Deployment
   branches and tags**, choose **Selected branches and tags** and add a single
   **Branch** rule for `main`. Leave the tag rules empty.
3. A crate owner must register repository `WasmEdge/wasmedge-stable-diffusion`,
   workflow `release.yml` and environment `crates-io` as a Trusted Publisher
   for `wasmedge_stable_diffusion`. Replace any existing entry for this workflow
   that has an empty environment. [crates.io Trusted Publishing guide](https://crates.io/docs/trusted-publishing)

Knope reads Conventional Commits on `main` and opens or refreshes the
`release` PR with both Cargo manifests and lockfiles and `CHANGELOG.md`.
During `0.x`, a breaking change bumps the minor version. A `feat` or `fix`
bumps the patch version. After each bot update, a maintainer with write access
must select **Approve workflows to run** on the PR for the Rust checks to start.
If `main` advances, let **Prepare Release** regenerate the PR before merging.
[GitHub's workflow approval behavior](https://docs.github.com/en/actions/concepts/security/github_token#when-github_token-triggers-workflow-runs)

On merge, **Release** compares the merged tree with the prepared PR and checks
crates.io before publishing the `v<version>` GitHub Release with its changelog
and WASI CLI. The next job publishes the crate from the same commit. A retry
accepts an existing crate only when its archive checksum matches the local
package and the version is active. Both artifacts use the Rust toolchain pinned
in that commit's `.github/actions/setup-release-rust/action.yml`.

Rerun the failed jobs or dispatch **Release** on `main` with the merged PR
number. If the merged tree was stale, revert the release PR's version and
changelog changes on `main` and run **Prepare Release** to get a fresh PR.

### Recover a GitHub release after workflow files change

If creating or publishing a draft for an older commit returns HTTP 403 or 404
after `.github/workflows/` changes on `main`, GitHub can require **Workflows**
write permission in addition to **Contents** write. A maintainer can complete
the GitHub step with a credential that has both permissions.
[GitHub Releases API permissions](https://docs.github.com/en/rest/releases/releases#create-a-release)

1. Use the tag and full merge SHA logged by **Publish the changelog and WASI
   asset on GitHub**. If the remote tag exists, verify that it resolves to this
   SHA. If the release is missing, create a draft with
   `gh release create "$tag" --draft --target "$commit" --title "$title" --notes-file "$notes"`
   in this repository. Use that version's heading and notes from the merge
   commit's `CHANGELOG.md` and add `--prerelease` for a prerelease version.
2. Dispatch **Release** with the same PR number to upload and verify the
   runner-built WASI asset. If publishing the draft still needs maintainer
   permissions, inspect `gh release view "$tag" --json isDraft,targetCommitish,assets`.
   Check the draft target or existing tag against the merge SHA and the uploaded
   asset's name and SHA-256 against the workflow log. Publish the verified draft
   with `gh release edit "$tag" --draft=false`.
3. Dispatch **Release** again with the same PR number to verify the public
   asset and finish the crates.io job.

## Rust API

```rust
use wasmedge_stable_diffusion::{
    GenerationRequest, ImageFormat, ImageInputs, SDResult, Session, SessionConfig,
};

fn generate_pair() -> SDResult<(Vec<u8>, Vec<u8>)> {
    let mut session = Session::open(&SessionConfig {
        model_path: Some("/models/sd-v1-5.safetensors".into()),
        ..Default::default()
    })?;
    let mut request = GenerationRequest {
        prompt: "a lighthouse at dawn".into(),
        seed: Some(42),
        ..Default::default()
    };
    let limit = 128 * 1024 * 1024;
    let first = session.generate(&request, ImageInputs::default())?
        .read(0, ImageFormat::Png, limit)?;

    request.prompt = "the same lighthouse at night".into();
    request.strength = Some(0.6);
    let next = session.generate(&request, ImageInputs {
        init_image: Some(&first),
        ..Default::default()
    })?.read(0, ImageFormat::Png, limit)?;
    session.close()?;
    Ok((first, next))
}
```

Pass PNG or JPEG bytes for an initial image, mask or ControlNet input.
`Generation` borrows the session. Read the images you want to keep before
the next generation. `read` returns owned bytes, and `read_into` accepts a
reusable buffer. `ImageFormat::Rgb8` returns three bytes per pixel in row
order. Dropping a session closes it, including when `?` returns early.
Call `close()` explicitly to inspect the close status.

## Migrating from 0.3

| Previous use | ABI v2 equivalent |
| --- | --- |
| `SDBuidler`, per-task contexts | Open one `Session` with a `SessionConfig` and supply a `GenerationRequest` per call. Rebuild the Wasm guest. |
| Input path and host output path | Read input bytes in the guest, pass `ImageInputs`, then write each returned image through WASI. |
| LoRA directory and prompt tag | Pass `--lora /models/style.safetensors=0.8` per request. Use a LoRA trained for the base model. |
| Embedding directory | Supply each file with `--embedding token=/models/embedding.safetensors`, then use its name in the prompt. |
| Numeric enum values, `-1` defaults | Use ABI names such as `euler_a` and `q4_k`. Leave optional values unset to use the host defaults. |
| Model conversion | Convert offline with the command-line tool from stable-diffusion.cpp. |

ABI v2 removed PhotoMaker and Canny preprocessing. For models quantized in
their files, an incompatible LoRA can still terminate the host process. The
guest's buffer checks apply to guest memory. The embedder controls memory
available for model loading and inference. See the [plug-in's model and LoRA rules](https://github.com/WasmEdge/WasmEdge/blob/029b3866c23be9dfb8b38869f20a3755b26e403e/plugins/wasmedge_stablediffusion/ABI.md#64-lora-and-embedding-files).

## Tests

The WASI integration tests run the compiled guest against a Node.js test host.
They check the blob table, ABI version, close behavior and result lengths.

```sh
cargo test --locked --manifest-path rust/Cargo.toml
cargo test --locked --manifest-path example/Cargo.toml
CARGO_TARGET_WASM32_WASIP1_RUNNER="node $PWD/rust/tests/mock-host.cjs" \
  cargo test --locked --manifest-path rust/Cargo.toml --target wasm32-wasip1 --test session_abi
```

With the plug-in installed and an SD 1.5 model available, run the same-session
PNG-to-image and raw RGB test against WasmEdge:

```sh
CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmedge --dir /models:$PWD/models:readonly --env SD_TEST_MODEL=/models/sd-v1-5.safetensors" \
  cargo test --locked --manifest-path rust/Cargo.toml --target wasm32-wasip1 --test real_plugin -- --ignored
```
