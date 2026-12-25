#!/bin/bash
set -euo pipefail

h=$1
[[ $h = 81 || $h = 83 ]]
ip -o addr show enp243s0f0np0 | grep -F "11.3.0.$h/24"
img=d17:pd27b
case $2 in
probe|serve) img=${COUPLED_IMAGE:-tokmo/vllm:ds1214-ep16-coupled-1225};;
master|owner) [[ $(docker image inspect "$img" --format '{{.Id}}') = sha256:6e0e3e3ab905e523fcc4259a03551779a3966e071b338ba508cbdf7064484031 ]];;
*) exit 64;;
esac
if [[ $img != d17:pd27b ]]; then
 [[ $(docker image inspect "$img" --format '{{.Id}}') = "${COUPLED_ID:-sha256:9121ad2431ec21bb83dfe1f5c1447f05873fd572b67afc9119923f98240052a1}" ]]
fi
base=(--cap-add SYS_NICE --network host --ulimit memlock=-1:-1 --device=/dev/infiniband --log-opt max-size=100m --log-opt max-file=4)
case $2 in
master)
 [[ $h = 81 ]]
 docker run -d --name c25-master --network host --memory 12g --memory-swap 12g --log-opt max-size=100m --log-opt max-file=4 --entrypoint mooncake_master "$img" --rpc_address=11.3.0.81 --rpc_port=58617 --rpc_thread_num=12 --enable_http_metadata_server=true --http_metadata_server_host=11.3.0.81 --http_metadata_server_port=19717 --metrics_host=127.0.0.1 --metrics_port=20717 --enable_metric_reporting=true --enable_ha=false --default_kv_lease_ttl=60000 --enable_offload=false;;
owner)
 i=$3
 [[ $i =~ ^[0-3]$ ]]
 nic=mlx5_$((4+i))
 docker run -d --name c25-l2-$i --gpus all -e CUDA_VISIBLE_DEVICES= "${base[@]}" --memory 108g --memory-swap 108g -e MC_TE_FILTERS=$nic -e MC_MAX_MR_SIZE=4294967296 -e MC_GID_INDEX=3 -e MC_IB_TC=106 --entrypoint mooncake_client "$img" --host="11.$((i+1)).0.$h:$((64110+i))" --port=$((64210+i)) --master_server_address=11.3.0.81:58617 --metadata_server=P2PHANDSHAKE --protocol=rdma --device_names=$nic --global_segment_size=107374182400 --local_buffer_size=0 --enable_offload=false --start_offload_rpc_server=false --enable_http_server=false;;
probe|serve)
 [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
 uuids=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd ,)
 opts=("${base[@]}" --gpus all --shm-size 64g --memory 384g --memory-swap 384g -e HOST_UUIDS="$uuids")
 rank=0
 if [[ $h = 83 ]]; then
  rank=8
 fi
 if [[ $2 = probe ]]; then
  docker run -d --name c25-probe "${opts[@]}" -e VLLM_HOST_IP=11.3.0.$h --entrypoint python3 "$img" /cfg/probe.py "$rank"
 else
  docker run -d --name c25-ds1214 "${opts[@]}" --mount type=bind,src=/data/models/DeepSeek-V4.1-Flash-1214,dst=/model,readonly "$img" "$h"
 fi;;
esac
