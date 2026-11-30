#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
[[ $# == 3 ]] || { echo "usage: $0 pd-config|gpu p|d1 sha256:FULL_ID" >&2; exit 2; }
gate=$1 role=$2 image=$3
case "$gate" in pd-config|gpu) ;; *) exit 2 ;; esac
case "$role" in p|d1) ;; *) exit 2 ;; esac
[[ $image =~ ^sha256:[0-9a-f]{64}$ ]]
[[ $image == "$(cat "$here/final-image.id")" ]]
source "$here/launch.env"
[[ $(docker image inspect --format '{{.Id}}' "$IMAGE_TAG") == "$image" ]]
(cd "$here" && sha256sum --strict -c --quiet SHA256SUMS)
source /data/services/glm53flash-1p1d-8586/deploy.env
real_ip=$P_IP; net_if=$P_NET_IF
if [[ $role == d1 ]]; then real_ip=$D1_IP; net_if=$D1_NET_IF; fi
ip -o -4 addr show dev "$net_if" |
    awk -v ip="$real_ip" '{split($4,a,"/"); if (a[1]==ip) ok=1} END {exit !ok}'
if [[ $gate == gpu ]]; then
  gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  [[ -z $gpu_pids ]] || { echo "GPU busy; no GPU numerical test submitted" >&2; exit 3; }
fi
work=$(mktemp -d)
trap 'unlink "$work/argv"; rmdir "$work"' EXIT
NODE_ROLE="$role" ENGINE_IMAGE="$image" R6_DRY_ARGV=1 "$here/launch.sh" dry-run > "$work/argv"
flags=()
if [[ $role == d1 ]]; then flags+=(-e PYTHONPATH=/opt/glm-r6/d); fi
receipt="$here/../receipt/launch-$role-$gate"
contract=$(sha256sum "$here/SHA256SUMS" | cut -d' ' -f1)
log=$(mktemp "$receipt.XXXXXX.log")
{
  printf 'gate=%s role=%s image=%s contract=%s utc=%s\n' "$gate" "$role" "$image" "$contract" "$(date -u +%FT%TZ)"
  docker run --rm --pull=never --network=none --read-only --cap-drop=ALL \
    --security-opt=no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,exec,size=3g \
    --group-add "$(stat -c %g "$MODEL_DIR")" --group-add "$(stat -c %g "$DRAFT_DIR")" \
    --cpus=4 --memory=12g --gpus device=0 "${flags[@]}" -e HOME=/tmp -e TMPDIR=/tmp \
    -e XDG_CACHE_HOME=/tmp -e UV_CACHE_DIR=/tmp/uv-cache -e TRITON_CACHE_DIR=/tmp/triton \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 \
    --mount "type=bind,source=$here,target=/input,readonly" \
    --mount "type=bind,source=$work/argv,target=/input-argv,readonly" \
    --mount "type=bind,source=$MODEL_DIR,target=/model,readonly" \
    --mount "type=bind,source=$DRAFT_DIR,target=/draft,readonly" \
    --entrypoint /bin/bash "$image" -exuc '
      role=$1 gate=$2
      test -r /model/config.json; test -r /draft/config.json
      cd /usr/local/lib/python3.12/dist-packages
      if [[ $role == p ]]; then
        test -z "${PYTHONPATH:-}"
        sha256sum --strict -c --quiet /input/r6-p-source.sha256
      else
        test "$PYTHONPATH" = /opt/glm-r6/d
        cd /opt/glm-r6/d
        sha256sum --strict -c --quiet /input/r6-d-source.sha256
        sha256sum --strict -c --quiet /input/r6-d-inherited.sha256
      fi
      read -r shebang < /usr/local/bin/vllm
      interpreter=${shebang:2}
      uv venv --offline --system-site-packages --python "$interpreter" /tmp/.venv
      cd /tmp
      if [[ $gate == pd-config ]]; then
        exec /tmp/.venv/bin/python -B /input/config-smoke.py "$role"
      else
        exec /tmp/.venv/bin/python -B /input/gpu-smoke.py "$role"
      fi
    ' bash "$role" "$gate"
} 2>&1 | tee "$log"
case "$gate" in
  pd-config) [[ $(grep -c '^CONFIG_OK ' "$log") == "$([[ $role == p ]] && echo 2 || echo 1)" ]] ;;
  gpu) grep -q '^GPU_OK ' "$log" ;;
esac
ok=$(mktemp "$receipt.XXXXXX.ok-tmp")
printf 'PASS %s %s %s %s\n' "$image" "$role" "$gate" "$contract" > "$ok"
mv -f -- "$ok" "$receipt.ok"
printf 'Receipt: %s (.ok), log: %s\n' "$receipt" "$log"

