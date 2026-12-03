#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Precondition: Store/Master ready; all P/D instances share CACHE_PREFIX and K.
set -euo pipefail
role=${1:?prefill or decode}; : "${IMAGE:?set common model image ID}" "${HOST_IP:?}" "${GPUS:?comma-separated visible IDs}" "${MODEL:?}" "${RUN_DIR:?}" "${CACHE_PREFIX:?}" "${INSTANCE:?unique instance name}" "${MOONCAKE_JSON:?}" "${PORT:?}" "${RPC_PORT:?}" "${BOOTSTRAP_PORT:?}"
METHOD=${METHOD:-dflash}; case "$METHOD" in dflash) : "${DRAFT:?}"; default_k=5;; mtp) default_k=3;; *) exit 2;; esac
short_l3=${QWEN38_SHORT_L3_OVERLAYS:-}
tokenizer_gib=0.125
shared_gib=20
store_extra=''
if [[ -n $short_l3 ]]; then
  [[ $METHOD == dflash ]]
  here=$(cd -- "$(dirname -- "$0")" && pwd)
  short_l3=$(cd -- "$short_l3" && pwd)
  (cd -- "$short_l3"; sha256sum -c "$here/short-l3/runtime.sha256")
  tokenizer_gib=2
  shared_gib=16
fi
K=${K:-$default_k}; SEQS=${SEQS:-32}; IFS=, read -ra cards <<< "$GPUS"; dp=${#cards[@]}; width=$((K+1)); (( K>=1 && SEQS>=1 && dp>=1 )); install -d "$RUN_DIR/$INSTANCE/jit"; spec=$(printf '{"method":"dflash","model":"/draft","num_speculative_tokens":%d,"kv_cache_dtype":"fp8_e4m3","attention_backend":"TRITON_ATTN"}' "$K")
common=(--gpus "\"device=$GPUS\"" --net host --ipc host --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 --security-opt label=disable
  -e VLLM_QWEN38_PD_ROLE="$role" -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_HOST_IP="$HOST_IP" -e MC_TCP_BIND_ADDRESS="$HOST_IP" -e MC_GID_INDEX="${MC_GID_INDEX:-3}" -e VLLM_MOONCAKE_BOOTSTRAP_PORT="$BOOTSTRAP_PORT"
  -e WITH_NVIDIA_PEERMEM=0 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_OFFLINE=1 -e NO_PROXY='*' -e MOONCAKE_CONFIG_PATH=/pd/mooncake.json -e FLASHINFER_WORKSPACE_BASE=/candidate-jit
  -e VLLM_QWEN38_TOKENIZER_LOCAL_L1_MIB=128 -e VLLM_QWEN38_TOKENIZER_CACHE_GIB="$tokenizer_gib" -e VLLM_ENGINE_READY_TIMEOUT_S=3600
  -v "$MODEL:/model:ro" -v "${YARN_CONFIG:?}:/model/config.json:ro" -v "${TOKENIZER_CONFIG:?}:/model/tokenizer_config.json:ro" -v "$MOONCAKE_JSON:/pd/mooncake.json:ro" -v "${FLASHINFER_CACHE:-$RUN_DIR/$INSTANCE/jit}:/candidate-jit")
case "$METHOD" in
  dflash)
    common+=(-v "$DRAFT:/draft:ro" -e QWEN38_DRAFT_SWA_EXACT_WIRE=1 -e QWEN38_DRAFT_SWA_SPLIT=1 -e QWEN38_DRAFT_SHORT_STORE=1 -e QWEN38_GDN_ROW_PACK=0)
    CACHE_PREFIX="qwen38-dflash2-kv-v1/draft-swa-split-v1/draft-short-page-v2/k$K/$CACHE_PREFIX";;
  mtp)
    spec=$(printf '{"method":"mtp","num_speculative_tokens":%d,"kv_cache_dtype":"fp8_e4m3"}' "$K")
    CACHE_PREFIX="qwen38-mtp-context-v1/k$K/$CACHE_PREFIX";;
esac
args=(/model --served-model-name qwen3.8-flash-nvfp4 --host "$HOST_IP" --port "$PORT" --data-parallel-size "$dp" --data-parallel-rpc-port "$RPC_PORT" --max-num-seqs "$SEQS" --enable-expert-parallel --speculative-config "$spec" --max-model-len 1048576 --kv-cache-dtype nvfp4 --block-size 3200 --prefix-match-unit 3200 --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3)
if [[ $role == prefill || -n $short_l3 ]]; then
  : "${TOKENIZER_SHARED:?set the node-local shared tokenizer directory}"
  test -f "$TOKENIZER_SHARED/epoch"
  common+=(-v "$TOKENIZER_SHARED:/tokenizer-shared" -e VLLM_QWEN38_TOKENIZER_SHARED_GIB="$shared_gib" -e VLLM_QWEN38_TOKENIZER_CACHE_EPOCH_FILE=/tokenizer-shared/epoch -e VLLM_QWEN38_TOKENIZER_SHARED_PATH=/tokenizer-shared/segments.sqlite)
fi
if [[ -n $short_l3 ]]; then
  common+=(-e QWEN38_DRAFT_SHORT_STORE_L3=1 -e QWEN38_KV_LAYOUT_AUDIT=1)
  args+=(--attention-config '{"indexer_kv_dtype":"fp8"}')
fi
case "$role" in
prefill)
  common+=(-e PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.99)
  engram='{"cpu_offload":true}'
  if [[ -n $short_l3 ]]; then
    engram='{"cpu_offload":true,"disk_offload":false,"embedding_across_dp":true,"dp_shared_memory":false}'
    common+=(-v "$short_l3/p-scheduler.py:/opt/qwen38-prefill/vllm/v1/core/sched/scheduler.py:ro"
      -v "$short_l3/p-worker.py:/opt/qwen38-prefill/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py:ro")
    args+=(--long-prefill-token-threshold "${P_LONG_PREFILL_TOKENS:-1600}")
    store_extra=',"lookup_async":false'
  fi
  args+=(--api-server-count 2 --gpu-memory-utilization "${UTIL:-.93}" --max-num-batched-tokens "${BATCH:-2048}" --engram-config "$engram" --compilation-config '{"cudagraph_mode":"PIECEWISE"}'); wire=kv_producer; store=kv_both; extra=',"kv_load_failure_policy":"recompute"';;
decode)
  (( SEQS*width <= ${BATCH:-1024} )) || { echo "Graph token budget exceeds D batch" >&2; exit 2; }
  sizes=$(seq "$width" "$width" "$((SEQS*width))" | paste -sd, -)
  graph=$(printf '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":%d,"cudagraph_capture_sizes":[%s]}' "$((SEQS*width))" "$sizes")
  if [[ ${NATIVE:-1} = 1 ]]; then
    mkdir -m 700 "$RUN_DIR/$INSTANCE/native-control"; common+=(-e QWEN38_D_VARIANT=cap48 -e R6_NATIVE_MODE=perf -e R6_NATIVE_RUN="$INSTANCE" -e R6_NATIVE_LAYERS=all -e R6_NATIVE_BUCKETS="${NATIVE_BUCKETS:-auto}" -e R6_SHAREDPRECISION_MIN_KV_BLOCKS="${KV_FLOOR:-1600}" -e R6_SHAREDPRECISION_MIN_FREE_MIB=1024 -v "$RUN_DIR/$INSTANCE/native-control:/r6-sharedprecision-control"); fi
  if [[ -n $short_l3 ]]; then
    [[ ${NATIVE:-1} = 1 ]]
    common+=(-v "$short_l3/d-worker.py:/opt/qwen38-cap48/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py:ro")
  fi
  args+=(--api-server-count 1 --gpu-memory-utilization "${UTIL:-.96}" --max-num-batched-tokens "${BATCH:-1024}" --engram-config '{"cpu_offload":false,"embedding_across_dp":true}' --cudagraph-metrics --compilation-config "$graph" --enable-force-include-usage); wire=kv_consumer; store=kv_consumer; extra='';;
*) exit 2;; esac
[[ $INSTANCE =~ ^[A-Za-z0-9._-]+$ && $CACHE_PREFIX =~ ^[A-Za-z0-9./_-]+$ ]] || exit 2
kv=$(printf '{"kv_connector":"MultiConnector","kv_role":"kv_both","engine_id":"%s"%s,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnector","kv_role":"%s","kv_connector_extra_config":{"mooncake_protocol":"rdma"}},{"kv_connector":"MooncakeStoreConnector","kv_role":"%s","kv_connector_extra_config":{"cache_prefix":"%s"%s}}]}}' "$INSTANCE" "$extra" "$wire" "$store" "$CACHE_PREFIX" "$store_extra")
exec docker run -d --name "$INSTANCE" "${common[@]}" "$IMAGE" "${args[@]}" --kv-transfer-config "$kv"
