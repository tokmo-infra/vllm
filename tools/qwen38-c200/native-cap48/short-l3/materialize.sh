#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

[[ $# == 1 && ! -e $1 && ! -L $1 ]] || {
    echo "Usage: $0 NEW_OVERLAY_DIR" >&2
    exit 2
}
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../../.." && pwd)
prefill=$repo/tools/qwen38-c200/dev06/prefill/vllm
worker=distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py

mkdir -- "$1"
cp -- "$prefill/v1/core/sched/scheduler.py" "$1/p-scheduler.py"
cp -- "$prefill/$worker" "$1/p-worker.py"
cp -- "$repo/vllm/$worker" "$1/d-worker.py"
cd -- "$1"
sha256sum -c "$here/base.sha256"
for role_file in p-scheduler.py p-worker.py d-worker.py; do
    patch --batch --forward --fuzz=0 -p1 < "$here/$role_file.patch"
done
sha256sum -c "$here/runtime.sha256"
