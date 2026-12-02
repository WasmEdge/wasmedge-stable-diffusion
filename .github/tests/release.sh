#!/usr/bin/env bash
# Run the release checks against local Git history and simulated registry/GitHub responses.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
scripts="$root/.github/scripts"
sandbox=$(mktemp -d)
trap 'rm -rf "$sandbox"' EXIT
export RUNNER_TEMP="$sandbox" GITHUB_OUTPUT="$sandbox/output" GH_REPO=example/repo
export GITHUB_SERVER_URL=https://github.com GITHUB_REPOSITORY="$GH_REPO"
export VERSION=0.4.0-rc.1+build.2
export PATH="$sandbox/bin:$PATH"
mkdir "$sandbox/bin"

workflow_step() {
    ruby -ryaml -e '
        job = YAML.load_file(ARGV[0]).fetch("jobs").fetch(ARGV[1])
        puts job.fetch("steps").find { |s| s["name"] == ARGV[2] }.fetch("run")
    ' "$root/.github/workflows/$1.yml" "$1" "$2"
}
reject() {
    local error=$1
    shift
    if "$@" > "$sandbox/error" 2>&1; then
        echo "Expected failure: $*" >&2
        exit 1
    fi
    grep -F -- "$error" "$sandbox/error" >/dev/null || { cat "$sandbox/error"; exit 1; }
}

cat > "$sandbox/bin/gh" <<'GH'
#!/usr/bin/env bash
set -euo pipefail
state="$RUNNER_TEMP/release.json"
tag="v$VERSION"
case "$1 $2" in
    "api repos/$GH_REPO/git/commits/$PREPARED")
        git show -s --format=%B "$PREPARED" | jq -Rs --arg tree "$(git rev-parse "$PREPARED^{tree}")" \
            '{message: ., parents: [{}], tree: {sha: $tree}}' ;;
    "api graphql") if [[ -f "$state" ]]; then echo id; fi ;;
    "api repos/$GH_REPO/commits/refs/tags/$tag") git --git-dir="$REMOTE" rev-parse "$tag^{commit}" ;;
    "release view") cat "$state" ;;
    "release create")
        echo create >> "$RUNNER_TEMP/writes"
        [[ ! -f "$state" && "$*" == *"--target $(git rev-parse HEAD)"* && "$*" == *"--prerelease=true"* ]]
        jq -n --arg sha "$(git rev-parse HEAD)" '{isDraft: true, targetCommitish: $sha, assets: []}' > "$state" ;;
    "api --method")
        [[ "$3 $4" == "DELETE starter-url" ]]
        echo delete >> "$RUNNER_TEMP/writes"
        jq '.assets = []' "$state" > "$state.next" && mv "$state.next" "$state" ;;
    "release upload")
        echo upload >> "$RUNNER_TEMP/writes"
        jq --arg name "$(basename "$4")" --arg digest "sha256:$(sha256sum < "$4" | cut -d' ' -f1)" \
            '.assets = [{name: $name, digest: $digest, state: "uploaded"}]' "$state" > "$state.next"
        mv "$state.next" "$state"
        if [[ -n ${MOVE_ON_UPLOAD:-} ]]; then git --git-dir="$REMOTE" update-ref "refs/tags/$tag" "$MOVE_ON_UPLOAD"; fi ;;
    "release edit")
        [[ "$4" == "--draft=false" ]]
        echo publish >> "$RUNNER_TEMP/writes"
        if ! git --git-dir="$REMOTE" show-ref --verify --quiet "refs/tags/$tag"; then
            git --git-dir="$REMOTE" update-ref "refs/tags/$tag" "$(git rev-parse HEAD)"
        fi
        jq '.isDraft = false' "$state" > "$state.next" && mv "$state.next" "$state" ;;
    *) echo "Unexpected gh command: $*" >&2; exit 1 ;;
esac
GH
cat > "$sandbox/bin/curl" <<'CURL'
#!/usr/bin/env bash
set -eu
cp "$RUNNER_TEMP/registry.json" "$RUNNER_TEMP/crate-version.json"
echo "$HTTP_STATUS"
CURL
printf '#!/usr/bin/env bash\nexit 0\n' > "$sandbox/bin/knope"
chmod +x "$sandbox/bin/"*

git init -qb main "$sandbox/repo"
cd "$sandbox/repo"
git config user.name 'Release test'
git config user.email 'release@example.invalid'
git config commit.gpgsign false
git commit -q --allow-empty -sm 'test: initialize release history'
base=$(git rev-parse HEAD)
git switch -qc release
printf '## %s (2026-12-01)\n\n### Fixes\n\n- New notes\n\n## 0.3.2\n\n- Old notes\n' "$VERSION" > CHANGELOG.md
git add CHANGELOG.md
git commit -qsm "chore: prepare release $VERSION" --trailer "Prepared-tree: $(git write-tree)"
PREPARED=$(git rev-parse HEAD)
export PREPARED
verify=$(workflow_step release 'Verify the merged tree matches the prepared release')
git switch -qc stale "$base"
echo feature > feature
git add feature
git commit -qsm 'feat!: change the API'
advanced=$(git rev-parse HEAD)
git merge -q --no-ff release --signoff -m 'chore: merge stale release'
reject 'merged tree differs' bash -eo pipefail -c "$verify"
git switch -qc rebased "$advanced"
git cherry-pick "$PREPARED" >/dev/null
PREPARED=HEAD reject 'merged tree differs' bash -eo pipefail -c "$verify"

git switch -q main
git merge -q --no-ff release --signoff -m 'chore: merge prepared release'
bash -eo pipefail -c "$verify"
merged=$(git rev-parse HEAD)
# Editing this version's date and notes must leave the later feature in Knope's commit range.
sed 's/2026-12-01/2026-12-02/; s/New notes/Edited notes/' CHANGELOG.md > updated
mv updated CHANGELOG.md
git commit -qam 'feat: extend the CLI' --signoff
prepare=$(workflow_step prepare-release 'Prepare the release PR')
bash -eo pipefail -c "$prepare"
[[ "$(git rev-parse "v$VERSION")" == "$merged" && "$(git rev-list --count "v$VERSION..HEAD")" == 1 ]]

# Start with a matching annotated remote tag and no GitHub release.
export REMOTE="$sandbox/origin.git"
git clone -q --bare . "$REMOTE"
git remote add origin "$REMOTE"
git switch -q --detach "$merged"
git --git-dir="$REMOTE" -c user.name=test -c user.email=release@example.invalid -c tag.gpgsign=false \
    tag -fa "v$VERSION" "$merged" -m 'release fixture' >/dev/null
name="wasmedge-stable-diffusion-v$VERSION.wasm"
echo wasm > "$RUNNER_TEMP/$name"
publish="$scripts/publish-github-release.sh"
bash "$publish"
grep -Fxq '## Fixes' "$RUNNER_TEMP/release-notes.md"
grep -Fxq -- '- New notes' "$RUNNER_TEMP/release-notes.md"
if grep -q 'Old notes' "$RUNNER_TEMP/release-notes.md"; then exit 1; fi
[[ "$(cat "$sandbox/writes")" == $'create\nupload\npublish' ]]
: > "$sandbox/writes"
bash "$publish"
[[ ! -s "$sandbox/writes" ]]

# The first release also works with neither a tag nor a draft.
rm "$sandbox/release.json"
git --git-dir="$REMOTE" update-ref -d "refs/tags/v$VERSION"
bash "$publish"
[[ "$(cat "$sandbox/writes")" == $'create\nupload\npublish' ]]
: > "$sandbox/writes"

# A tag moved since checkout must block even deleting a starter asset.
jq -n --arg name "$name" --arg sha "$merged" \
    '{isDraft:true, targetCommitish:$sha, assets:[{name:$name,state:"starter",size:0,apiUrl:"starter-url"}]}' > "$sandbox/release.json"
git --git-dir="$REMOTE" update-ref "refs/tags/v$VERSION" "$base"
reject 'Remote tag' bash "$publish"
[[ ! -s "$sandbox/writes" ]]
git --git-dir="$REMOTE" update-ref -d "refs/tags/v$VERSION"
# An unrelated tagless draft cannot receive the asset.
mv "$sandbox/release.json" "$sandbox/matching-draft"
jq '.targetCommitish = "main"' "$sandbox/matching-draft" > "$sandbox/release.json"
reject 'draft targeting' bash "$publish"
[[ ! -s "$sandbox/writes" ]]
mv "$sandbox/matching-draft" "$sandbox/release.json"
# A tagless draft can be repaired. A tag move during upload still blocks publication.
MOVE_ON_UPLOAD="$base" reject 'Remote tag' bash "$publish"
[[ "$(cat "$sandbox/writes")" == $'delete\nupload' ]]
: > "$sandbox/writes"
git --git-dir="$REMOTE" update-ref -d "refs/tags/v$VERSION"
bash "$publish"
[[ "$(cat "$sandbox/writes")" == publish && "$(git --git-dir="$REMOTE" rev-parse "v$VERSION")" == "$merged" ]]

CHECKSUM=$(sha256sum < "$RUNNER_TEMP/$name" | cut -d' ' -f1)
export CHECKSUM
registry="$scripts/check-release-crate.sh"
jq -n --arg sum "$CHECKSUM" '{version:{yanked:false, checksum:$sum}}' > "$sandbox/registry.json"
HTTP_STATUS=404 bash "$registry"
[[ "$(tail -1 "$GITHUB_OUTPUT")" == publish=true ]]
HTTP_STATUS=200 bash "$registry"
[[ "$(tail -1 "$GITHUB_OUTPUT")" == publish=false ]]
HTTP_STATUS=200 CHECKSUM=other reject 'differs' bash "$registry"
jq -n --arg sum "$CHECKSUM" '{version:{yanked:true, checksum:$sum}}' > "$sandbox/registry.json"
HTTP_STATUS=200 reject 'yanked' bash "$registry"
HTTP_STATUS=503 reject 'HTTP 503' bash "$registry"
echo 'Release workflow checks passed'
