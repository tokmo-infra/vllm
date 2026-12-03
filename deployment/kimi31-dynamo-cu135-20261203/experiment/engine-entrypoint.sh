#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Initialize the pinned cu135 image before Python or native gRPC starts.
set -euo pipefail
source /launch/engine-runtime-env.sh
command -v vllm-rs >/dev/null
uv venv --clear --system-site-packages /tmp/k31-dynamo-engine
export VLLM_RS_PYTHON=/tmp/k31-dynamo-engine/bin/python
"$VLLM_RS_PYTHON" /launch/patches/mooncake-handoff/install.py
exec vllm-rs "$@"
