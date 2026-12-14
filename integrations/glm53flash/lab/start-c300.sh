#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Disposable Linux C300 P replica only. Do not install into site-packages.
set -euo pipefail
[[ ${GLM53_C300_ROLE:-} == p && ${1:-} == serve ]]
python3 -B /opt/glm53-c300/activate.py --verify-only
site=/usr/local/lib/python3.14/dist-packages/vllm
(
    cd "$site"
    sha256sum --check - <<'EOF'
19b3b9cc3e2fb61c6368e01589d9a71fdb4f1199bfd91ae9f7e32929f0818116  v1/engine/core.py
4342169e853611010bd05745acd1320844ec3fab09fabaa23919d5110113a0ea  v1/worker/startup_plan.py
EOF
)
view=$(mktemp -d /tmp/glm-lab.XXXXXXXX)
cp -as "$site" "$view/"
cp --remove-destination /opt/lab/core.py "$view/vllm/v1/engine/core.py"
cp --remove-destination /opt/lab/startup_plan.py "$view/vllm/v1/worker/startup_plan.py"
rm -f "$view"/vllm/v1/engine/__pycache__/core.*.pyc \
      "$view"/vllm/v1/worker/__pycache__/startup_plan.*.pyc
export PYTHONPATH="$view:${PYTHONPATH:?}:/opt/lab" PYTHONDONTWRITEBYTECODE=1
exec python3 -B -m glm_lab.resident "$@"
