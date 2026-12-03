#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Runs only inside a NEW experiment frontend/sidecar container.
# No vLLM extra, dependency resolution, source patch, or base-image rebuild.
set -euo pipefail
uv venv --clear --system-site-packages /tmp/dynamo-venv
# The base image's UV_OVERRIDE adds NCCL constraints without wheel hashes.
# This no-deps install contains only the two independently hashed Dynamo wheels.
env -u UV_OVERRIDE uv pip install --python /tmp/dynamo-venv/bin/python \
  --no-deps --no-index --require-hashes -r /launch/dynamo-requirements-offline.txt
exec /tmp/dynamo-venv/bin/python "$@"
