#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$here/public-base.env"
mode=${1:---help}
case $mode in
  --export|--verify|--restore) [[ $# == 2 ]];;
  *) printf '%s\n' 'build-public-base.sh --export EMPTY_DIR | --verify BUNDLE_DIR | --restore BUNDLE_DIR'; exit 64;;
esac
bundle=$(cd -- "$2" && pwd -P)
mapfile -t public_diff < "$here/public-cuda.diffids"
mapfile -t runtime_diff < "$here/compat-runtime.diffids"
(( ${#public_diff[@]} > 0 && ${#runtime_diff[@]} > ${#public_diff[@]} ))
for i in "${!public_diff[@]}"; do [[ ${public_diff[i]} == "${runtime_diff[i]}" ]]; done
for id in "${runtime_diff[@]}"; do [[ $id =~ ^sha256:[0-9a-f]{64}$ ]]; done
config=blobs/sha256/${GLM53_COMPAT_BASE_ID#sha256:}
blob() { printf 'blobs/sha256/%s' "${1#sha256:}"; }
items=(manifest.json "$config")
declare -A seen=()
for id in "${runtime_diff[@]:${#public_diff[@]}}"; do
  if [[ -z ${seen[$id]:-} ]]; then items+=("$(blob "$id")"); seen[$id]=1; fi
done

manifest() {
  local sep='' id
  printf '[{"Config":"%s","RepoTags":[],"Layers":[' "$config"
  for id in "${runtime_diff[@]}"; do
    printf '%s"%s"' "$sep" "$(blob "$id")"
    sep=,
  done
  printf ']}]\n'
}

assert_docker_rootfs() {
  local id=$1 pinned=$2
  [[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}} {{.GraphDriver.Name}}' "$id") == "$id linux/amd64 overlay2" ]]
  docker image inspect --format '{{range .RootFS.Layers}}{{println .}}{{end}}' "$id" \
    | sed '/^$/d' | cmp -- "$pinned" -
}

check_idle() {
  local running gpu_pids
  running=$(docker ps -q) || return 1
  [[ -z $running ]] || { echo 'Host has active containers; defer image I/O.' >&2; return 75; }
  if command -v nvidia-smi >/dev/null; then
    gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ -z $gpu_pids ]] || return 75
  fi
}

verify() {
  (cd "$bundle"
   cmp -- manifest.json <(manifest)
   for f in "${items[@]:1}"; do
     [[ -f $f && ! -L $f ]]
     printf '%s  %s\n' "${f##*/}" "$f"
   done | sha256sum --strict -c -)
  printf 'VERIFIED_RUNTIME_DELTA public=%s runtime=%s public_layers=%s total_layers=%s\n' \
    "$GLM53_CUDA_CONFIG_ID" "$GLM53_COMPAT_BASE_ID" "${#public_diff[@]}" "${#runtime_diff[@]}"
}

case $mode in
  --export)
    [[ -z $(ls -A "$bundle") ]]
    check_idle
    assert_docker_rootfs "$GLM53_COMPAT_BASE_ID" "$here/compat-runtime.diffids"
    docker image save "$GLM53_COMPAT_BASE_ID" | tar -xf - -C "$bundle" "${items[@]:1}"
    manifest > "$bundle/manifest.json"
    verify
    ;;
  --verify) verify;;
  --restore)
    check_idle
    assert_docker_rootfs "$GLM53_CUDA_CONFIG_ID" "$here/public-cuda.diffids" || {
      printf 'Pull the pinned CUDA parent first: docker pull %s\n' "$GLM53_CUDA_BASE" >&2
      exit 1
    }
    verify
    tar -cf - -C "$bundle" "${items[@]}" | docker image load
    assert_docker_rootfs "$GLM53_COMPAT_BASE_ID" "$here/compat-runtime.diffids"
    if docker image inspect "$GLM53_COMPAT_BASE_TAG" >/dev/null 2>&1; then
      [[ $(docker image inspect --format '{{.Id}}' "$GLM53_COMPAT_BASE_TAG") == "$GLM53_COMPAT_BASE_ID" ]]
    else
      docker image tag "$GLM53_COMPAT_BASE_ID" "$GLM53_COMPAT_BASE_TAG"
    fi
    printf 'RESTORED_RUNTIME=%s\n' "$GLM53_COMPAT_BASE_ID"
    ;;
esac
