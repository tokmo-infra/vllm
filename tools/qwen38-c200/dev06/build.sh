#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
if [[ $# != 2 || ! -f $1/Dockerfile || ! -f $1/prefill.sha256 || ! -f $1/decode.sha256 ]]; then
    echo "Usage: $0 STAGED_CONTEXT IMAGE_TAG" >&2
    exit 2
fi
base=local/qwen38-nvfp4:bd75f7ecd-8283
expected='sha256:5c375ad856c2ce455752dc506aa9b80aeec527979eb750540cb5fd559300d5ac linux/amd64'
actual=$(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$base")
if [[ $actual != "$expected" ]]; then
    echo "Unexpected dev06 base: $actual" >&2
    exit 1
fi
if [[ $2 == "$base" ]]; then
    echo 'Choose a new image tag; do not overwrite the base' >&2
    exit 2
fi
docker build --platform linux/amd64 --pull=false --network=none \
    --build-arg "BASE=$base" --target dev06-base --tag "$2" -- "$1"
