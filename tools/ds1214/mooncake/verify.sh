#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "${1:?Mooncake build directory}/mooncake-store/tests"
report=$(mktemp)
trap 'rm -f "$report"' EXIT
for t in buffer_allocator_test segment_test master_service_test storage_backend_test file_storage_test local_ssd_test transfer_task_test; do
  timeout 180 "./$t" --gtest_filter='*OffsetWatermark*:*Watermark*:*Evict*:*Physical*:*BatchLoad*:*OffloadHeartbeat*:*OffloadRecovery*:*RemoteLease*:*StagingHandle*:*BoundedDrain*:*MemoryEvictionPressure*:*FitDistinguishes*:*DuplicateDoesNot*:*BucketLoads*:*BucketPublication*:*BucketPhysical*:*StoreRdmaDrain*' 2>&1 | tee "$report"
  grep -Eq 'PASSED  . [1-9][0-9]* test' "$report"
done
