#!/usr/bin/env bash
# Build locally without pulling a base or starting an engine.
set -euo pipefail
cd -- "$(dirname -- "$0")"
base=sha256:073b4fbde0374f51926a74d21a6060f99727934cb52212fa7aa32b75eabe9c7a
ref=${1:-local/glm53flash-k5:c300-legacybf1205a}
tag=local/glm53flash-k5:c300-legacybf1205a-store-fallback-20261207
src=4a407b19617339ba321f547166e579daa5ba5db239fcd706545ef225d607af49
[[ $(docker image inspect --format '{{.Id}}' "$ref") == "$base" ]]
printf '%s  scheduler.py\n' "$src" | sha256sum --check --status
if ! docker image inspect "$tag" >/dev/null 2>&1; then
    ctx=$(mktemp -d)
    trap 'rm -f -- "$ctx/scheduler.py" "$ctx/Dockerfile"; rmdir -- "$ctx"' EXIT
    cp Dockerfile scheduler.py "$ctx/"
    DOCKER_BUILDKIT=0 docker build --network=none --pull=false \
        --build-arg "BASE=$ref" --tag "$tag" "$ctx" >&2
fi
# A stopped disposable container gives an exact readback, without loading CUDA.
check_image() (
    cid=$(docker create --network=none --entrypoint /bin/false "$tag")
    trap 'docker rm "$cid" >/dev/null' EXIT
    installed=$(docker cp "$cid:/usr/local/lib/python3.14/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py" - |
        tar -xOf - | sha256sum | cut -d' ' -f1)
    [[ $installed == "$src" ]]
)
check_image
python3 - "$base" "$tag" <<'PY'
import json
import subprocess
import sys

base, candidate = json.loads(subprocess.check_output(['docker', 'image', 'inspect', *sys.argv[1:]]))
a, b = base['RootFS']['Layers'], candidate['RootFS']['Layers']
assert b[:-1] == a, 'image must add a single layer to the locked C300 base'
for option in ('Entrypoint', 'Cmd', 'Env', 'User', 'WorkingDir'):
    assert base['Config'].get(option) == candidate['Config'].get(option), option
assert candidate['Config']['Labels']['org.tokmo.glm53.patch'] == 'mooncake-store-read-fallback-20261207'
print(candidate['Id'])
PY
