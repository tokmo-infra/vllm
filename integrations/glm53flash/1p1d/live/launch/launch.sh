#!/usr/bin/env bash
set -euo pipefail
umask 077
action=${1:-}
case "$action" in
  dry-run|models) [[ $# == 1 ]] ;;
  *) echo 'usage: NODE_ROLE=p|d1 ./launch.sh dry-run|models' >&2; exit 2 ;;
esac
here=$(cd -- "$(dirname -- "$0")" && pwd)
# Original R6 deployment topology. The dry fixtures can override only the
# file path; actual launches always use the existing deployment env in place.
R6_SERVICE_HOME=/data/services/glm53flash-1p1d-8586
if [[ $action == dry-run ]]; then
  source "${R6_DEPLOY_ENV:-$R6_SERVICE_HOME/deploy.env}"
else
  source "$R6_SERVICE_HOME/deploy.env"
fi
source "$here/launch.env"
SERVICE_PREFIX=$N
: "${NODE_ROLE:?NODE_ROLE=p or d1 required}"
case "$NODE_ROLE" in
  p) NODE_IP="$P_IP"; NET_IF="$P_NET_IF"; GID_INDEX="$P_GID_INDEX"; slots=(p0 p1) ;;
  d1) NODE_IP="$D1_IP"; NET_IF="$D1_NET_IF"; GID_INDEX="$D1_GID_INDEX"; NODE_HCAS="$D1_HCAS"; slots=(d0) ;;
  *) echo "unknown NODE_ROLE: $NODE_ROLE" >&2; exit 2 ;;
esac
[[ $CACHE_NAMESPACE =~ ^glm53flash-1p1d-8586-r6-[a-z0-9-]+$ ]]
[[ $R6_MAX_GPU_SAVE_BLOCKS =~ ^[1-9][0-9]{0,8}$ ]]
MASTER_RPC="$D1_IP:$MASTER_RPC_PORT"
MASTER_METADATA_URL="http://$D1_IP:$MASTER_METADATA_PORT/metadata"
BASE_WORK="$here/model-work"
NUMA_WRAPPER="$R6_SERVICE_HOME/peerfix-r6/numa_wrapper.sh"
MODEL_NAME=glm-5.3-flash

if [[ $action == dry-run ]]; then
  # No Docker/network probes, file creation, or access to engine.key.
  : "${ENGINE_IMAGE:=sha256:0000000000000000000000000000000000000000000000000000000000000000}"
  INTERNAL_API_KEY='<redacted-dry-run>'
else
  : "${ENGINE_IMAGE:?Pass the same recorded full final image ID to both hosts}"
  ip -o -4 addr show dev "$NET_IF" |
    awk -v ip="$NODE_IP" '{split($4,a,"/"); if (a[1]==ip) ok=1} END {exit !ok}'
  test -f "$INTERNAL_API_KEY_FILE"; test ! -L "$INTERNAL_API_KEY_FILE"
  test "$(stat -c '%u:%g:%a' "$INTERNAL_API_KEY_FILE")" = '0:0:600'
  grep -Eq '^[[:xdigit:]]{64}$' "$INTERNAL_API_KEY_FILE"
  INTERNAL_API_KEY=$(cat -- "$INTERNAL_API_KEY_FILE")
  test -f "$NUMA_WRAPPER"
  test -f "$MODEL_DIR/tokenizer.json"
  test ! -L "$TOKENIZER_DIR/epoch"; test -s "$TOKENIZER_DIR/epoch"
fi
[[ $ENGINE_IMAGE =~ ^sha256:[0-9a-f]{64}$ ]] || { echo 'pin final image by full ID' >&2; exit 2; }

run_model_argv() {
  if [[ $action == dry-run ]]; then
    if [[ ${R6_DRY_ARGV:-0} == 1 ]]; then
      printf '%s\0' docker "$@" ''
    else
      printf 'docker'; printf ' %q' "$@"; printf '\n'
    fi
  else
    docker "$@"
  fi
}

write_mc_config() {
  cat > "$1" <<EOF
{
  "mode": "standalone-store",
  "metadata_server": "$MASTER_METADATA_URL",
  "master_server_address": "$MASTER_RPC",
  "protocol": "rdma",
  "device_name": "$2",
  "global_segment_size": 0,
  "local_buffer_size": 2147483648,
  "enable_offload": true,
  "tenant_id": "default"
}
EOF
}

start_model() {
  local slot="$1" image gpu_request hcas port bootstrap rpc dp apis
  local seq batch shared_gib cache_gib pd_role store_role role_work engine_id kv ib_hca cache_dir
  local retire_checkpoints=false gpu_util=0.95 failure_policy=fail
  local store_extras='' numa_target
  local -a role_env=() graph_args=() checkpoint_flags=()
  numa_target=/usr/local/lib/python3.12/dist-packages/vllm/utils/numa_wrapper.sh
  case "$slot" in
    p0|p1)
      image="$ENGINE_IMAGE"
      failure_policy=recompute
      checkpoint_flags=(--enable-mamba-shared-prefix-checkpoint)
      printf -v store_extras ',"enable_lookup":true,"store_intermediate_checkpoints":true,"max_gpu_save_blocks":%s' \
        "$R6_MAX_GPU_SAVE_BLOCKS"
      dp=4; apis=3; seq=24; batch=2048; shared_gib=16; cache_gib=2
      gpu_util="${P_GPU_UTIL:-0.95}"; pd_role=kv_producer; store_role=kv_both; retire_checkpoints=true
      role_env=(-e VLLM_GLM53_P_MTP_CONTEXT_ONLY=0 -e VLLM_GLM53_P_READY_WAIT=1
                -e VLLM_GLM53_NVFP4_EXTENDED_PREFETCH=1
                -e VLLM_MOONCAKE_LOAD_RECV_THREADS=4
                -e VLLM_EXPERIMENTAL_HOT_TAIL_ADMISSION=1
                -e VLLM_HOT_TAIL_ADMISSION_DIAGNOSTICS=0)
      if [ "$slot" = p0 ]; then
        gpu_request='"device=0,1,2,3"'; hcas="$P0_HCAS"
        port="$P0_HTTP_PORT"; bootstrap="$P0_BOOTSTRAP_PORT"; rpc="$P0_DP_RPC_PORT"
      else
        gpu_request='"device=4,5,6,7"'; hcas="$P1_HCAS"
        port="$P1_HTTP_PORT"; bootstrap="$P1_BOOTSTRAP_PORT"; rpc="$P1_DP_RPC_PORT"
      fi
      ;;
    d0)
      image="$ENGINE_IMAGE"
      numa_target=/opt/glm-r6/d/vllm/utils/numa_wrapper.sh
      dp=8; apis=3; seq=32; batch=1024; shared_gib=16; cache_gib=16
      role_env=(-e VLLM_GLM53_P_MTP_CONTEXT_ONLY=0
                -e VLLM_GLM53_NVFP4_EXTENDED_PREFETCH=0
                -e PYTHONPATH=/opt/glm-r6/d)
      pd_role=kv_consumer; store_role=kv_consumer
      gpu_request='"device=0,1,2,3,4,5,6,7"'; hcas="$NODE_HCAS"
      case "$NODE_ROLE" in
        d1) port="$D1_HTTP_PORT"; bootstrap="$D1_BOOTSTRAP_PORT"; rpc="$D1_DP_RPC_PORT" ;;
        *) return 1 ;;
      esac
      graph_args=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}')
      ;;
    *) return 1 ;;
  esac
  ib_hca="=$(printf '%s' "$hcas" | sed 's/,/:1,/g'):1"
  role_work="$BASE_WORK/$slot"
  cache_dir="$COMPILE_CACHE_ROOT/peerfix-r6/compile/$slot"
  local -a capture_sizes=(1 2 4 6 8 12 16 24 32 40 48 56 64 72 80 88 96 104 112 120 128 136 144)
  [[ $slot != d0 ]] || capture_sizes+=(152 160 168 176 184 192)
  if [[ $action == models ]]; then
    test -d "$cache_dir/tilelang"
    install -d -m 0700 "$role_work"
    write_mc_config "$role_work/mooncake.json" "$hcas"
    engine_id="$SERVICE_PREFIX-$slot-$NODE_ROLE-$(cat /proc/sys/kernel/random/uuid)"
  else
    engine_id="$SERVICE_PREFIX-$slot-$NODE_ROLE-DRY-RUN"
  fi
  kv=$(cat <<EOF
{
  "kv_connector":"MultiConnector","kv_role":"kv_both","engine_id":"$engine_id",
  "kv_load_failure_policy":"$failure_policy",
  "kv_connector_extra_config":{"connectors":[
    {"kv_connector":"MooncakeConnector","kv_role":"$pd_role",
     "kv_connector_extra_config":{"mooncake_protocol":"rdma","device_name":"$hcas"}},
    {"kv_connector":"MooncakeStoreConnector","kv_role":"$store_role",
     "kv_load_failure_policy":"$failure_policy",
     "kv_connector_extra_config":{"cache_prefix":"$CACHE_NAMESPACE",
       "load_async":true,"lookup_async":true,"store_compact_group_payloads":true,
       "remove_superseded_checkpoints":$retire_checkpoints$store_extras}}
  ]}
}
EOF
)
  run_model_argv run -d --pull=never --restart unless-stopped --name "$SERVICE_PREFIX-$slot-$NODE_ROLE" \
    --label "org.glm53.sp-pd-8586=$SERVICE_PREFIX" \
    --init --network host --shm-size 64g --memory 64g --memory-swap 64g \
    --gpus "$gpu_request" --device /dev/infiniband \
    --cap-add IPC_LOCK --cap-add SYS_NICE --ulimit memlock=-1:-1 \
    --ulimit stack=67108864:67108864 \
    -v "$MODEL_DIR:/model:ro" -v "$role_work:/work" \
    -v "$DRAFT_DIR:/draft:ro" -v "$cache_dir/tilelang:/root/.tilelang" \
    -e VLLM_USE_RUST_FRONTEND=0 \
    -v "$cache_dir:/root/.cache" \
    -v "$NUMA_WRAPPER:$numa_target:ro" \
    -v "$TOKENIZER_DIR:/run/glm-tokenizer:rw" \
    -e VLLM_GLM53_TOKENIZER_SHARED_PATH=/run/glm-tokenizer/segments.db \
    -e VLLM_GLM53_TOKENIZER_SHARED_GIB="$shared_gib" \
    -e VLLM_GLM53_TOKENIZER_CACHE_GIB="$cache_gib" \
    -e VLLM_GLM53_TOKENIZER_LOCAL_L1_MIB=128 \
    -e VLLM_GLM53_TOKENIZER_CACHE_EPOCH_FILE=/run/glm-tokenizer/epoch \
    -e MC_TCP_BIND_ADDRESS="$NODE_IP" -e MOONCAKE_REQUESTER_LOCAL_HOSTNAME="$NODE_IP" \
    -e MC_ENABLE_DEST_DEVICE_AFFINITY=1 \
    -e WITH_NVIDIA_PEERMEM=0 \
    -e VLLM_HOST_IP="$NODE_IP" -e NCCL_SOCKET_IFNAME="$NET_IF" \
    -e GLOO_SOCKET_IFNAME="$NET_IF" -e NCCL_IB_HCA="$ib_hca" \
    -e NCCL_IB_GID_INDEX="$GID_INDEX" -e MC_GID_INDEX="$GID_INDEX" -e NCCL_DEBUG=INFO \
    -e MAX_JOBS=4 -e FLASHINFER_NVCC_THREADS=1 -e VLLM_ENGINE_READY_TIMEOUT_S=2400 \
    -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_DFLASH_COMPACT_DRAFT_KV=1 \
    -v "$INTERNAL_API_KEY_FILE:/run/bench84-reset-key:ro" \
    -e VLLM_GLM53_NVFP4_FUSED_MOE=1 \
    -e VLLM_GLM53_NVFP4_STAGE_FC2_INPUT=1 \
    -e VLLM_GLM53_NVFP4_VECTOR_WEIGHTS=1 \
    -e MOONCAKE_CONFIG_PATH=/work/mooncake.json \
    -e VLLM_MOONCAKE_BOOTSTRAP_PORT="$bootstrap" -e VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120 \
    ${role_env[@]+"${role_env[@]}"} \
    --entrypoint /usr/local/bin/vllm "$image" serve /model \
    --served-model-name "$MODEL_NAME" --host "$NODE_IP" --port "$port" \
    --api-key "$INTERNAL_API_KEY" --api-server-count "$apis" \
    --tensor-parallel-size 1 --data-parallel-size "$dp" --data-parallel-size-local "$dp" \
    --data-parallel-backend mp --data-parallel-rpc-port "$rpc" \
    --enable-expert-parallel --enable-ep-weight-filter \
    --max-model-len auto --max-num-seqs "$seq" --max-num-batched-tokens "$batch" \
    --gpu-memory-utilization "$gpu_util" --kv-cache-dtype nvfp4 \
    --block-size 64 --prefix-match-unit 256 --mamba-cache-mode align --mamba-backend triton --use-replayssm \
    --speculative-config '{"method":"dflash","num_speculative_tokens":5,"model":"/draft","kv_cache_dtype":"fp8","attention_backend":"TRITON_ATTN"}' \
    --max-cudagraph-capture-size "$((seq * 6))" --cudagraph-capture-sizes "${capture_sizes[@]}" --cudagraph-metrics \
    --kv-transfer-config "$kv" --scheduler-reserve-full-isl \
    --enable-prefix-caching --reasoning-parser glm47 \
    --enable-auto-tool-choice --tool-call-parser glm47 \
    --safetensors-load-strategy lazy --enable-cumem-allocator --seed 42 \
    --enable-prompt-tokens-details --enable-force-include-usage --numa-bind \
    ${graph_args[@]+"${graph_args[@]}"}     ${checkpoint_flags[@]+"${checkpoint_flags[@]}"}
}

if [[ $action == models ]]; then
  [[ $(docker image inspect --format '{{.Id}}' "$IMAGE_TAG") == "$ENGINE_IMAGE" ]] || {
    echo "final image tag/ID mismatch: $IMAGE_TAG" >&2; exit 2;
  }
  (cd "$here" && sha256sum --strict -c --quiet SHA256SUMS)
  contract=$(sha256sum "$here/SHA256SUMS" | cut -d' ' -f1)
  for gate in gpu pd-config; do
    receipt="$here/../receipt/launch-$NODE_ROLE-$gate.ok"
    [[ -s $receipt && ! -L $receipt && $(cat -- "$receipt") == "PASS $ENGINE_IMAGE $NODE_ROLE $gate $contract" ]] || {
      echo "Missing current exact-image $gate receipt: $receipt" >&2; exit 2;
    }
  done
  gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  [[ -z $gpu_pids ]] || {
    echo 'GPU already occupied; launcher never parks containers' >&2; exit 2;
  }
  ids=$(docker container ls -a --format '{{.Names}}')
  for slot in "${slots[@]}"; do
    if grep -Fxq "$SERVICE_PREFIX-$slot-$NODE_ROLE" <<< "$ids"; then
      echo "Existing container name $SERVICE_PREFIX-$slot-$NODE_ROLE" >&2; exit 2
    fi
    test -d "$COMPILE_CACHE_ROOT/peerfix-r6/compile/$slot/tilelang"
  done
fi
for slot in "${slots[@]}"; do start_model "$slot"; done
