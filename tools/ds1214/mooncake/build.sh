#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a disposable build environment with Mooncake's build dependencies.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source_dir=${1:?clean Mooncake v0.3.14 checkout required}
build_dir=${2:?separate empty build directory required}
shift 2
pin=e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c
[[ $(git -C "$source_dir" rev-parse HEAD) == "$pin" ]]
[[ -z $(git -C "$source_dir" status --porcelain) ]]
[[ $(git -C "$source_dir/extern/pybind11" rev-parse HEAD) == 58c382a8e3d7081364d2f5c62e7f429f0412743b ]]
[[ ! -e "$build_dir" || -z $(ls -A "$build_dir") ]]
git -C "$source_dir" apply --check "$here/v0.3.14.patch"
git -C "$source_dir" apply "$here/v0.3.14.patch"
cmake -S "$source_dir" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_KV_EVENTS=ON -DBUILD_UNIT_TESTS=ON -DWITH_EP=OFF -DWITH_STORE_RUST=OFF \
  -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DUSE_TENT=OFF -DUSE_EVENT_DRIVEN_COMPLETION=ON "$@"
cmake --build "$build_dir" --parallel "${MAX_JOBS:-8}" --target mooncake_master mooncake_client store engine \
  buffer_allocator_test segment_test master_service_test storage_backend_test file_storage_test local_ssd_test transfer_task_test
