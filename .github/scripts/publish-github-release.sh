#!/usr/bin/env bash
set -euo pipefail

tag="v$VERSION"
ref="refs/tags/$tag"
name="wasmedge-stable-diffusion-$tag.wasm"
file="$RUNNER_TEMP/$name"
commit=$(git rev-parse HEAD)
digest="sha256:$(sha256sum < "$file" | cut -d' ' -f1)"
echo "Release $tag at $commit: $name $digest"

verify_target() {
    local tagged
    # The peeled ref sorts last for annotated tags. An empty result means the tag is absent.
    tagged=$(git ls-remote --sort=refname origin "$ref" "$ref^{}" | tail -n 1 | cut -f1)
    if [[ -n "$tagged" ]]; then
        if [[ "$tagged" != "$commit" ]]; then
            echo "::error::Remote tag $tag points to $tagged, expected $commit."
            exit 1
        fi
    elif [[ ${1:-} != creating ]]; then
        # GitHub can defer creating the tag until the draft is published.
        gh release view "$tag" --json isDraft,targetCommitish |
            jq -e --arg sha "$commit" '.isDraft and .targetCommitish == $sha' >/dev/null || {
                echo "::error::An untagged release must be a draft targeting $commit."
                exit 1
            }
    fi
}

# GraphQL binds these variables from the gh arguments below.
# shellcheck disable=SC2016
query='query($owner: String!, $repo: String!, $tag: String!) {
  repository(owner: $owner, name: $repo) { release(tagName: $tag) { id } }
}'
release_id=$(gh api graphql -F owner='{owner}' -F repo='{repo}' -f tag="$tag" \
    -f query="$query" --jq '.data.repository.release.id // ""')
if [[ -z "$release_id" ]]; then
    # Use the checked-in Knope title and only this version's notes, including on tag-only retries.
    title=$(awk -v v="$VERSION" '$1 == "##" && $2 == v {sub(/^## +/, ""); print; exit}' CHANGELOG.md)
    [[ -n "$title" ]]
    notes="$RUNNER_TEMP/release-notes.md"
    awk -v v="$VERSION" '
        $1 == "##" { if (found) exit; found = ($2 == v); next }
        found { sub(/^##/, "#"); print }
    ' CHANGELOG.md > "$notes"
    prerelease=false
    if [[ ${VERSION%%+*} == *-* ]]; then prerelease=true; fi
    verify_target creating
    gh release create "$tag" --draft --target "$commit" --title "$title" --notes-file "$notes" --prerelease="$prerelease"
fi

release=$(gh release view "$tag" --json assets,isDraft)
asset=$(jq -c --arg name "$name" '.assets[] | select(.name == $name)' <<< "$release")
# GitHub can leave an empty starter asset after a failed upload.
if [[ -n "$asset" ]] && jq -e '.state == "starter" and .size == 0' <<< "$asset" >/dev/null; then
    verify_target
    gh api --method DELETE "$(jq -er '.apiUrl' <<< "$asset")"
    asset=''
fi
if [[ -z "$asset" ]]; then
    verify_target
    gh release upload "$tag" "$file"
    release=$(gh release view "$tag" --json assets,isDraft)
fi

verify_asset() {
    jq -e --arg name "$name" --arg digest "$digest" \
        'any(.assets[]; .name == $name and .state == "uploaded" and .digest == $digest)' >/dev/null || {
            echo "::error::Release $tag is missing the expected $name with digest $digest."
            exit 1
        }
}
verify_asset <<< "$release"
if jq -e '.isDraft' <<< "$release" >/dev/null; then
    verify_target
    gh release edit "$tag" --draft=false
fi

[[ "$(gh api "repos/$GH_REPO/commits/$ref" --jq .sha)" == "$commit" ]]
published=$(gh release view "$tag" --json isDraft,assets)
jq -e '.isDraft == false' <<< "$published" >/dev/null
verify_asset <<< "$published"
