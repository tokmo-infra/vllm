#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -eu
fail() { printf '%s\n' "$*" >&2; exit 2; }
case "${QWEN38_D_VARIANT:-dev06}" in
    dev06)
        [ -z "${R6_NATIVE_MODE:-}" ] || fail 'R6_NATIVE_MODE requires the CAP48 D variant'
        ;;
    cap48)
        [ "${VLLM_QWEN38_PD_ROLE:-}" = decode ] || fail 'CAP48 is decode-only'
        [ "${R6_NATIVE_MODE:-}" = perf ] || fail 'Set R6_NATIVE_MODE=perf for CAP48'
        : "${R6_NATIVE_RUN:?use a unique run label}"
        : "${R6_NATIVE_LAYERS:?set the measured scope explicitly}"
        export R6_NATIVE_BUCKETS="${R6_NATIVE_BUCKETS:-auto}"
        : "${R6_SHAREDPRECISION_MIN_KV_BLOCKS:?choose an explicit KV floor}"
        : "${R6_SHAREDPRECISION_MIN_FREE_MIB:?set an explicit post-capture free MiB floor}"
        uv run --no-project --no-managed-python --offline --python /usr/bin/python3.12 -- \
            python -B /usr/local/libexec/qwen38-cap48/build_native.py --verify \
            /r6-sharedprecision ||
            fail 'CAP48 build artifact checksum failed'
        dir=/r6-sharedprecision-control
        [ -d "$dir" ] && [ -w "$dir" ] && [ "$(stat -c %a "$dir")" = 700 ] ||
            fail 'Mount a private writable 0700 CAP48 control directory'
        [ -z "$(ls -A "$dir")" ] || fail 'CAP48 control directory must be fresh'
        export PYTHONPATH="/opt/qwen38-cap48${PYTHONPATH:+:$PYTHONPATH}"
        export PYTHONDONTWRITEBYTECODE=1
        ;;
    *) fail 'Expected QWEN38_D_VARIANT=dev06 or cap48' ;;
esac
exec /usr/local/bin/qwen38-serve "$@"
