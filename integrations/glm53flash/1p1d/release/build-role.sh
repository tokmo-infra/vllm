#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
base=${BASE_IMAGE:-local/glm53flash-dflash2:r15b-rust-c32-1126}
base_id=${BASE_CONFIG_ID:-sha256:967f7f4b00f5a2ef9df70a5f079ee271a93820d6b8b90201f9e9e180b245c392}
image=${ENGINE_IMAGE:-local/glm53flash-r6:source-rebuild}
stock=7617641f874d021c748b3476ed25ece07f67e477c4ff6bd45de052fddb3a7c67
rust=0f4f79cfde3d57dd5319a69724a4d07622c9b1636e35b676bdf216e896f7a709
mode=${1:-build}
case $mode in
  build|--check|--seal) [[ $# -le 1 ]];;
  --stage) [[ $# == 2 && -d $2 && -z $(ls -A -- "$2") ]];;
  *) echo 'build-role.sh [--check | --seal | --stage EMPTY_DIR]' >&2; exit 64;;
esac
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/payload/d" "$stage/payload/p"
# Same input in a checkout and in the extracted source ZIP (no Git required).
source_dir=$stage/payload/source
mkdir "$source_dir"
(
  cd "$root"
  find vllm \( -name __pycache__ -o -name .DS_Store \) -prune -o ! -type d -print | LC_ALL=C sort > "$stage/source.paths"
  [[ -s $stage/source.paths ]]
  if grep -E '[[:space:]]' "$stage/source.paths" || grep -F "\\" "$stage/source.paths"; then exit 1; fi
  while IFS= read -r file; do [[ -f $file && ! -L $file ]] || exit 1; done < "$stage/source.paths"
  tar -cf - -T "$stage/source.paths"
) | tar -xf - -C "$source_dir"
chmod 0755 "$source_dir/vllm/utils/numa_wrapper.sh"
(cd "$source_dir" && tr '\n' '\0' < "$stage/source.paths" | xargs -0 sha256sum > source.sha256)
if [[ $mode == --seal ]]; then
  (cd "$source_dir" && sha256sum source.sha256) > "$stage/source-tree.sha256"
else
  (cd "$source_dir" && sha256sum -c "$here/source-tree.sha256")
fi
# Responses is pinned to the deployed file only in the release overlays.
# Keep payload/source and its seal on the normal Git version.
responses=vllm/entrypoints/openai/responses/serving.py
(cd "$source_dir" && sha256sum --strict -c "$here/responses-before.sha256")
# Preserve the allowlist, including files that had the same contents on both roles.
awk '{print $2}' "$here/d.sha256" > "$stage/paths"
printf '%s\n' vllm/v1/worker/gpu/model_states/default.py vllm/config/speculative.py "$responses" >> "$stage/paths"
awk '/^--- a\// {print substr($2, 3)}' "$here/prefill.patch" >> "$stage/paths"
LC_ALL=C sort -u -o "$stage/paths" "$stage/paths"
if grep -Ev '^vllm/[a-zA-Z0-9_./-]+\.py$' "$stage/paths" || grep -E '(^|/)\.\.?(/|$)' "$stage/paths"; then exit 1; fi
(cd "$source_dir" && tar -cf - -T "$stage/paths") | tar -xf - -C "$stage/payload/d"
(cd "$stage/payload/d" && patch --batch --forward --fuzz=0 -s "$responses" < "$here/responses.patch")
cp -a "$stage/payload/d/vllm" "$stage/payload/p/"
(cd "$stage/payload/p" && patch --batch --forward --fuzz=0 -s -p1 < "$here/prefill.patch")
for role in d p; do
  (cd "$stage/payload/$role" && sha256sum --strict -c "$here/responses-after.sha256")
  (cd "$stage/payload/$role" && while IFS= read -r file; do sha256sum "$file"; done < "$stage/paths") > "$stage/payload/$role/$role.sha256"
  if [[ $mode == --seal ]]; then
    cp -- "$stage/payload/$role/$role.sha256" "$here/$role.sha256"
  else
    cmp -- "$here/$role.sha256" "$stage/payload/$role/$role.sha256"
  fi
done
if [[ $mode == --seal ]]; then
  cp -- "$stage/source-tree.sha256" "$here/source-tree.sha256"
else
  cp -- "$here/source-tree.sha256" "$stage/payload/"
fi
if [[ $mode == --check || $mode == --seal ]]; then exit 0; fi
: "${R12_BINARY:?set R12_BINARY to the verified vllm-rs binary}"
install_binary() {
  local expected=$1 src=$2 dst=$3
  [[ -f $src ]]
  install -m 0755 -- "$src" "$stage/payload/$dst"
  (cd "$stage/payload" && printf '%s  %s\n' "$expected" "$dst" | sha256sum -c -)
}
if [[ -n ${STOCK_FLASHKDA_BINARY:-} ]]; then install_binary "$stock" "$STOCK_FLASHKDA_BINARY" flashkda-d.so; fi
install_binary "$rust" "$R12_BINARY" vllm-rs
install -m 0644 -- "$here/responses-after.sha256" "$stage/payload/"
install -m 0755 -- "$here/release-entrypoint" "$stage/"
install -m 0644 -- "$here/Dockerfile.release" "$here/prepare-role-trees" "$here/verify-role" "$stage/"
if [[ $mode == --stage ]]; then
  cp -a "$stage/payload" "$stage/Dockerfile.release" "$stage/prepare-role-trees" "$stage/release-entrypoint" "$stage/verify-role" "$2/"
  exit 0
fi
[[ $(docker image inspect -f '{{.Id}} {{.Os}}/{{.Architecture}}' "$base") == "$base_id linux/amd64" ]]
# Build only on an idle benchmark node. --stage is also available for isolated builders.
running=$(docker ps -q)
[[ -z $running ]]
if command -v nvidia-smi >/dev/null; then
  gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  [[ -z $gpu_pids ]]
fi
if docker image inspect "$image" >/dev/null 2>&1; then
  echo "Refusing to overwrite existing image: $image" >&2; exit 1
fi
docker build --pull=false --network none --rm=false --force-rm=false \
  --iidfile "$stage/image.id" --build-arg "BASE_IMAGE=$base" \
  -f "$stage/Dockerfile.release" "$stage"
iid=$(cat "$stage/image.id")
[[ $iid =~ ^sha256:[a-f0-9]{64}$ ]]
docker image tag "$iid" "$image"
[[ $(docker image inspect -f '{{.Id}}' "$image") == "$iid" ]]
printf 'RELEASE_IMAGE=%s\nRELEASE_IMAGE_ID=%s\n' "$image" "$iid"
